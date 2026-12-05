from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from transcriptml.models.common import ChannelLayerNorm, dropout1d_or_identity, dropout_or_identity
from transcriptml.models.reproduce import SalukiExact, StochasticShift


class _ZeroMeanConv1d(nn.Module):
    """1D convolution whose nucleotide-channel weights are zero-centered per position.

    Zero-centering over the four nucleotide channels ensures that all-zero right-padding
    and uniform background base composition have zero expected pre-activation while
    remaining a pure linear operator with respect to the input sequence at inference
    and DeepSHAP attribution time.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        base_channels: int = 4,
        padding: int = 0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if in_channels < base_channels:
            raise ValueError(f"in_channels ({in_channels}) must be >= base_channels ({base_channels})")
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.base_channels = int(base_channels)
        self.padding = int(padding)
        self.weight = nn.Parameter(torch.empty(self.out_channels, self.in_channels, self.kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_channels))
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_normal_(self.weight, a=0.0, mode="fan_in", nonlinearity="relu")
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def effective_weight(self) -> torch.Tensor:
        if self.in_channels == self.base_channels:
            return self.weight - self.weight.mean(dim=1, keepdim=True)
        w_base = self.weight[:, : self.base_channels, :]
        w_base = w_base - w_base.mean(dim=1, keepdim=True)
        return torch.cat([w_base, self.weight[:, self.base_channels :, :]], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv1d(x, self.effective_weight(), self.bias, padding=self.padding)


class _ElementwiseProduct(nn.Module):
    """Hookable elementwise product replaced by exact ``BilinearOp`` during DeepSHAP."""

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return a * b


class _GlobalMaxPool1d(nn.Module):
    """Hookable global max pooling over the sequence axis ``(B, C, L) -> (B, C)``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.amax(dim=-1)


@dataclass
class SalukiDeNovoMotifConfig:
    """Configuration for ``SalukiDeNovoMotif`` (pure-PyTorch de novo motif + context-gated Saluki)."""

    # Trunk (Saluki_v2 defaults)
    seq_depth: int = 6
    filters: int = 64
    kernel_size: int = 5
    num_layers: int = 5
    pooling: str = "max"
    dropout: float = 0.15
    augment_shift: int = 3
    ln_epsilon: float = 0.007
    keras_bn_momentum: float = 0.90
    bn_eps: float = 1e-3
    head_layernorm: bool = True
    use_optimal_head: bool = True
    use_optimal_backbone: bool = False
    spatial_dropout: bool = False

    # High-resolution de novo motif stream
    scanner_type: str = "compositional_2layer"
    compartment_mode: str = "utr3"
    gate_mode: str = "cross_trunk"
    motif_channels: int = 128
    stem_kernels: tuple[int, ...] | list[int] = (5, 7, 9)
    compose_kernel_size: int = 5
    scanner_dropout: float = 0.10
    min_threshold: float = 0.70
    init_threshold: float = 1.20
    pool_scale: float = 4.0
    pool_mode: str = "sum_max"
    readout_mode: str = "linear_mlp"
    gate_hidden_dim: int = 32
    trunk_context_dim: int = 16
    trunk_upstream_bins: int = 9
    detach_trunk_gate: bool = False
    motif_hidden_dim: int = 16
    motif_head_dropout: float = 0.25
    motif_feat_dropout: float = 0.0

    # Optimization & anti-cannibalization regularization
    motif_lr_mult: float = 1.0
    motif_weight_decay: float = 1e-3
    trunk_aux_weight: float = 0.30
    decouple_trunk_grad: bool = False
    diversity_weight: float = 0.05
    feature_decorr_weight: float = 0.0
    l1_readout_weight: float = 1e-4
    l2_readout_weight: float = 0.0
    warmup_start_epoch: int = 0
    warmup_end_epoch: int = 0

    # Optional multi-task output support (1 = standard scalar TranscriptML model)
    num_tasks: int = 1

    def to_kwargs(self) -> dict[str, Any]:
        data = asdict(self)
        data["stem_kernels"] = list(data["stem_kernels"])
        return data


def _allocate_channel_splits(total_channels: int, n_groups: int) -> list[int]:
    base = total_channels // n_groups
    rem = total_channels % n_groups
    return [base + (1 if i < rem else 0) for i in range(n_groups)]


class DeNovoMotifScannerBranch(nn.Module):
    """Pure-PyTorch stride=1 de novo motif scanner with compartment & cross-stream context gating.

    Every kernel, threshold, gate, and readout parameter is learned end-to-end from
    sequence + SALUKI6 annotations with zero hardcoded motif sequences. All compartment
    masks and positional coordinates avoid step thresholds on nucleotide channels ``x[:, :4]``
    to guarantee exact DeepLIFT/SHAP conservation under both shuffle and zero baselines.
    """

    _STOP_DECAY_TAUS: tuple[float, ...] = (100.0, 400.0, 1600.0)
    _END_DECAY_TAUS: tuple[float, ...] = (35.0, 250.0, 1000.0)

    def __init__(
        self,
        *,
        scanner_type: str = "compositional_2layer",
        compartment_mode: str = "utr3",
        gate_mode: str = "cross_trunk",
        motif_channels: int = 128,
        stem_kernels: Sequence[int] = (5, 7, 9),
        compose_kernel_size: int = 5,
        scanner_dropout: float = 0.10,
        min_threshold: float = 0.70,
        init_threshold: float = 1.20,
        pool_scale: float = 4.0,
        pool_mode: str = "sum_max",
        readout_mode: str = "linear_mlp",
        gate_hidden_dim: int = 32,
        trunk_filters: int = 64,
        trunk_num_layers: int = 5,
        trunk_context_dim: int = 16,
        trunk_upstream_bins: int = 9,
        motif_hidden_dim: int = 16,
        motif_head_dropout: float = 0.25,
        motif_feat_dropout: float = 0.0,
        num_tasks: int = 1,
    ) -> None:
        super().__init__()
        scanner_kind = str(scanner_type).strip().lower()
        if scanner_kind not in {"compositional_2layer", "single_layer_pwm", "unconstrained_dense"}:
            raise ValueError(
                "scanner_type must be one of 'compositional_2layer', 'single_layer_pwm', "
                f"'unconstrained_dense'; got {scanner_type!r}"
            )
        comp_kind = str(compartment_mode).strip().lower()
        if comp_kind not in {"utr3", "all_conditioned"}:
            raise ValueError(
                f"compartment_mode must be 'utr3' or 'all_conditioned'; got {compartment_mode!r}"
            )
        gate_kind = str(gate_mode).strip().lower()
        if gate_kind not in {"none", "pos_local", "cross_trunk"}:
            raise ValueError(
                f"gate_mode must be 'none', 'pos_local', or 'cross_trunk'; got {gate_mode!r}"
            )
        kernels = tuple(int(k) for k in stem_kernels)
        if not kernels or any(k < 3 or k % 2 == 0 for k in kernels):
            raise ValueError(f"stem_kernels must be odd integers >= 3; got {stem_kernels!r}")
        if int(compose_kernel_size) < 1 or int(compose_kernel_size) % 2 == 0:
            raise ValueError(f"compose_kernel_size must be an odd positive integer; got {compose_kernel_size}")
        if int(motif_channels) < len(kernels):
            raise ValueError("motif_channels must be at least len(stem_kernels)")
        if float(pool_scale) <= 0.0:
            raise ValueError("pool_scale must be positive")
        pool_kind = str(pool_mode).strip().lower()
        if pool_kind not in {"sum_max", "sum"}:
            raise ValueError(f"pool_mode must be 'sum_max' or 'sum'; got {pool_mode!r}")
        readout_kind = str(readout_mode).strip().lower()
        if readout_kind not in {"linear_mlp", "linear"}:
            raise ValueError(f"readout_mode must be 'linear_mlp' or 'linear'; got {readout_mode!r}")
        if int(num_tasks) < 1:
            raise ValueError("num_tasks must be >= 1")

        self.scanner_type = scanner_kind
        self.compartment_mode = comp_kind
        self.gate_mode = gate_kind
        self.motif_channels = int(motif_channels)
        self.stem_kernels = kernels
        self.compose_kernel_size = int(compose_kernel_size)
        self.min_threshold = float(min_threshold)
        self.init_threshold = float(max(init_threshold, min_threshold + 0.05))
        self.pool_scale = float(pool_scale)
        self.pool_mode = pool_kind
        self.readout_mode = readout_kind
        self.trunk_filters = int(trunk_filters)
        self.trunk_num_layers = int(trunk_num_layers)
        self.trunk_context_dim = int(trunk_context_dim)
        self.trunk_upstream_bins = int(trunk_upstream_bins)
        self.motif_hidden_dim = int(motif_hidden_dim)
        self.num_tasks = int(num_tasks)

        stem_in_ch = 4 if self.compartment_mode == "utr3" else 7
        splits = _allocate_channel_splits(self.motif_channels, len(self.stem_kernels))

        if self.scanner_type == "compositional_2layer":
            self.stem_convs = nn.ModuleList(
                [
                    _ZeroMeanConv1d(
                        stem_in_ch,
                        out_c,
                        k,
                        base_channels=4,
                        padding=k // 2,
                        bias=False,
                    )
                    for k, out_c in zip(self.stem_kernels, splits)
                ]
            )
            self.stem_ln = ChannelLayerNorm(self.motif_channels)
            self.stem_act = nn.GELU()
            self.stem_drop = dropout1d_or_identity(float(scanner_dropout))
            self.compose_conv = nn.Conv1d(
                self.motif_channels,
                self.motif_channels,
                kernel_size=self.compose_kernel_size,
                padding=self.compose_kernel_size // 2,
                bias=False,
            )
            self.compose_ln = ChannelLayerNorm(self.motif_channels)
            delta = self.init_threshold - self.min_threshold
            init_raw = math.log(math.expm1(delta))
            self.threshold_raw = nn.Parameter(torch.full((self.motif_channels,), init_raw))
            self.pwm_weights = nn.ParameterList()
            self.pwm_biases = nn.ParameterList()
            self.pwm_log_gains = nn.ParameterList()
        elif self.scanner_type == "single_layer_pwm":
            self.stem_convs = nn.ModuleList()
            self.pwm_weights = nn.ParameterList()
            self.pwm_biases = nn.ParameterList()
            self.pwm_log_gains = nn.ParameterList()
            for k, out_c in zip(self.stem_kernels, splits):
                logits = torch.randn(out_c, 4, k) * 2.5
                probs = torch.softmax(logits, dim=1) - 0.25
                w_init = probs * 4.0
                if stem_in_ch > 4:
                    extra = torch.zeros(out_c, stem_in_ch - 4, k)
                    w_init = torch.cat([w_init, extra], dim=1)
                self.pwm_weights.append(nn.Parameter(w_init))
                self.pwm_biases.append(nn.Parameter(torch.full((out_c,), -1.10)))
                self.pwm_log_gains.append(nn.Parameter(torch.full((out_c,), math.log(3.5))))
            self.stem_ln = nn.Identity()
            self.stem_act = nn.Identity()
            self.stem_drop = dropout1d_or_identity(float(scanner_dropout))
            self.compose_conv = nn.Identity()
            self.compose_ln = nn.Identity()
            self.register_parameter("threshold_raw", None)
        else:  # unconstrained_dense
            self.stem_convs = nn.ModuleList(
                [
                    nn.Conv1d(stem_in_ch, out_c, kernel_size=k, padding=k // 2, bias=True)
                    for k, out_c in zip(self.stem_kernels, splits)
                ]
            )
            self.stem_ln = ChannelLayerNorm(self.motif_channels)
            self.stem_act = nn.GELU()
            self.stem_drop = dropout1d_or_identity(float(scanner_dropout))
            self.compose_conv = nn.Conv1d(
                self.motif_channels,
                self.motif_channels,
                kernel_size=self.compose_kernel_size,
                padding=self.compose_kernel_size // 2,
                bias=True,
            )
            self.compose_ln = ChannelLayerNorm(self.motif_channels)
            self.register_parameter("threshold_raw", None)
            self.pwm_weights = nn.ParameterList()
            self.pwm_biases = nn.ParameterList()
            self.pwm_log_gains = nn.ParameterList()

        self.sparse_relu = nn.ReLU()
        self.dense_act = nn.GELU()
        self.end_decay_tanh = nn.Tanh()
        self.pool_sum_tanh = nn.Tanh()
        self.u3_len_tanh = nn.Tanh()
        self.max_pool = _GlobalMaxPool1d()
        self.mask_product = _ElementwiseProduct()
        self.gate_mask_product = _ElementwiseProduct()
        self.gate_apply_product = _ElementwiseProduct()

        # Context gating modules
        if self.gate_mode != "none":
            self.local_pool_short = nn.AvgPool1d(kernel_size=33, stride=1, padding=16)
            self.local_pool_long = nn.AvgPool1d(kernel_size=97, stride=1, padding=48)
            # 9 positional/splice features + 8 local base-composition accessibility features
            ctx_channels = 9 + 8
            if self.gate_mode == "cross_trunk":
                self.trunk_upstream_conv = nn.Conv1d(
                    self.trunk_filters,
                    self.trunk_context_dim,
                    kernel_size=self.trunk_upstream_bins,
                    padding=0,
                )
                self.trunk_downstream_proj = nn.Conv1d(
                    self.trunk_filters,
                    self.trunk_context_dim,
                    kernel_size=1,
                )
                self.trunk_ctx_act = nn.GELU()
                ctx_channels += 2 * self.trunk_context_dim
            else:
                self.trunk_upstream_conv = None
                self.trunk_downstream_proj = None
                self.trunk_ctx_act = None

            self.gate_conv1 = nn.Conv1d(ctx_channels, int(gate_hidden_dim), kernel_size=1)
            self.gate_act = nn.GELU()
            self.gate_conv2 = nn.Conv1d(int(gate_hidden_dim), self.motif_channels, kernel_size=1)
            self.gate_sigmoid = nn.Sigmoid()
            nn.init.normal_(self.gate_conv2.weight, mean=0.0, std=1e-2)
            nn.init.zeros_(self.gate_conv2.bias)
        else:
            self.local_pool_short = None
            self.local_pool_long = None
            self.trunk_upstream_conv = None
            self.trunk_downstream_proj = None
            self.trunk_ctx_act = None
            self.gate_conv1 = None
            self.gate_act = None
            self.gate_conv2 = None
            self.gate_sigmoid = None

        in_features = (2 * self.motif_channels + 1) if self.pool_mode == "sum_max" else (self.motif_channels + 1)
        self.in_features = in_features
        self.feat_drop = dropout_or_identity(float(motif_feat_dropout))
        self.linear_skip = nn.Linear(in_features, self.num_tasks)
        self.mlp: nn.Module | None
        if self.readout_mode == "linear_mlp":
            self.mlp = nn.Sequential(
                nn.Linear(in_features, self.motif_hidden_dim),
                nn.LayerNorm(self.motif_hidden_dim),
                nn.GELU(),
                dropout_or_identity(float(motif_head_dropout)),
                nn.Linear(self.motif_hidden_dim, self.num_tasks),
            )
        else:
            self.mlp = None
        self._cached_pool_acts: torch.Tensor | None = None
        self.reset_head_parameters()

    def reset_head_parameters(self) -> None:
        init_std = 0.002 if self.readout_mode == "linear" else 0.01
        nn.init.normal_(self.linear_skip.weight, mean=0.0, std=init_std)
        nn.init.zeros_(self.linear_skip.bias)
        if self.mlp is not None:
            final_linear = self.mlp[-1]
            assert isinstance(final_linear, nn.Linear)
            nn.init.normal_(final_linear.weight, mean=0.0, std=0.005)
            nn.init.zeros_(final_linear.bias)

    def _normalized_pwm_weights(self) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for w in self.pwm_weights:
            w_base = w[:, :4, :] - w[:, :4, :].mean(dim=1, keepdim=True)
            norm = w_base.flatten(1).norm(dim=1).view(-1, 1, 1).clamp_min(1e-6)
            w_base_norm = w_base / norm
            if w.shape[1] > 4:
                out.append(torch.cat([w_base_norm, w[:, 4:, :]], dim=1))
            else:
                out.append(w_base_norm)
        return out

    def diversity_loss(self) -> torch.Tensor:
        """Shift-invariant cosine repulsion preventing stem filters from collapsing onto one motif."""

        device = self.linear_skip.weight.device
        total = torch.tensor(0.0, device=device)
        if self.scanner_type == "compositional_2layer":
            bank_weights = [conv.effective_weight()[:, :4, :] for conv in self.stem_convs]
        elif self.scanner_type == "single_layer_pwm":
            bank_weights = [w[:, :4, :] for w in self._normalized_pwm_weights()]
        else:
            return total

        padded_units: list[torch.Tensor] = []
        k_max = max(int(w.shape[-1]) for w in bank_weights)
        for w in bank_weights:
            norm = w.flatten(1).norm(dim=1).view(-1, 1, 1).clamp_min(1e-6)
            w_unit = w / norm
            pad_tot = k_max - int(w.shape[-1])
            pad_l = pad_tot // 2
            pad_r = pad_tot - pad_l
            padded_units.append(F.pad(w_unit, (pad_l, pad_r)) if pad_tot > 0 else w_unit)
        w_all = torch.cat(padded_units, dim=0)
        m_all = w_all.shape[0]
        if m_all <= 1:
            return total
        max_shift = min(2, k_max // 2)
        xcorr = F.conv1d(w_all, w_all, padding=max_shift)
        max_sim = xcorr.amax(dim=-1)
        eye = torch.eye(m_all, device=w_all.device, dtype=torch.bool)
        off_diag = max_sim.masked_fill(eye, 0.0)
        return F.relu(off_diag - 0.30).pow(2).mean()

    def decorrelation_loss(self) -> torch.Tensor:
        """Barlow-style batch cross-correlation penalty preventing composed channels from collapsing onto duplicate motifs."""

        acts = self._cached_pool_acts
        self._cached_pool_acts = None
        if acts is None or acts.shape[0] < 4 or acts.shape[1] <= 1:
            return torch.tensor(0.0, device=self.linear_skip.weight.device)
        centered = acts - acts.mean(dim=0, keepdim=True)
        std = centered.std(dim=0, unbiased=False, keepdim=True)
        active = std.squeeze(0) > 1e-4
        if int(active.sum().item()) <= 1:
            return acts.sum() * 0.0
        normed = centered[:, active] / std[:, active].clamp_min(1e-4)
        corr = (normed.transpose(0, 1) @ normed) / float(acts.shape[0])
        m_act = corr.shape[0]
        eye = torch.eye(m_act, device=acts.device, dtype=torch.bool)
        off_diag = corr.masked_fill(eye, 0.0)
        return F.relu(off_diag.abs() - 0.15).pow(2).mean()

    def l1_readout_loss(self) -> torch.Tensor:
        return self.linear_skip.weight.abs().mean()

    def _structural_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute annotation-only compartment masks and structural positional features.

        Depends strictly on ``x[:, 4:, :]`` (codon starts and splice junctions), never on
        attributed nucleotide channels ``x[:, :4, :]``.
        """

        B, C, L = x.shape
        pos = torch.arange(L, device=x.device).unsqueeze(0)  # (1, L)
        codon_ch = x[:, 4, :]
        has_cds = (codon_ch > 0.5).any(dim=-1, keepdim=True)  # (B, 1)
        cds_start = torch.where(codon_ch > 0.5, pos, L).amin(dim=-1, keepdim=True)
        cds_end = torch.where(codon_ch > 0.5, pos, -10).amax(dim=-1, keepdim=True) + 3

        utr5_struct = (has_cds & (pos < cds_start)).float()
        cds_struct = (has_cds & (pos >= cds_start) & (pos < cds_end)).float()
        utr3_struct = (has_cds & (pos >= cds_end)).float()

        d_stop = (pos - cds_end).clamp(min=0).float()
        ribosome_clear = utr3_struct * (1.0 - torch.exp(-d_stop / 15.0))
        stop_decays = [utr3_struct * torch.exp(-d_stop / tau) for tau in self._STOP_DECAY_TAUS]

        if C >= 6:
            splice_ch = x[:, 5, :]
            has_sj = (splice_ch > 0.5).any(dim=-1, keepdim=True)
            last_sj = torch.where(splice_ch > 0.5, pos, -10).amax(dim=-1, keepdim=True)
            after_last_sj = (has_sj & (pos >= last_sj)).float() * utr3_struct
            utr3_intron = (
                (has_cds & has_sj & (last_sj >= cds_end + 50)).float().expand(B, L) * utr3_struct
            )
        else:
            after_last_sj = torch.zeros_like(utr3_struct)
            utr3_intron = torch.zeros_like(utr3_struct)

        comp_channels = torch.stack([utr5_struct, cds_struct, utr3_struct], dim=1)  # (B, 3, L)
        struct_pos = torch.stack(
            [ribosome_clear, *stop_decays, after_last_sj, utr3_intron], dim=1
        )  # (B, 6, L)
        region_struct = utr3_struct if self.compartment_mode == "utr3" else torch.ones_like(utr3_struct)
        return region_struct, utr3_struct, comp_channels, struct_pos

    def _scan_raw_activations(
        self,
        bases_masked: torch.Tensor,
        comp_channels: torch.Tensor,
    ) -> torch.Tensor:
        if self.compartment_mode == "utr3":
            scanner_in = bases_masked
        else:
            scanner_in = torch.cat([bases_masked, comp_channels], dim=1)

        if self.scanner_type == "compositional_2layer":
            stem_parts = [conv(scanner_in) for conv in self.stem_convs]
            h = torch.cat(stem_parts, dim=1)
            h = self.stem_drop(self.stem_act(self.stem_ln(h)))
            z = self.compose_ln(self.compose_conv(h))
            assert self.threshold_raw is not None
            tau = (self.min_threshold + F.softplus(self.threshold_raw)).view(1, -1, 1)
            return self.sparse_relu(z - tau)

        if self.scanner_type == "single_layer_pwm":
            acts_parts: list[torch.Tensor] = []
            for k, w_hat, bias, log_g in zip(
                self.stem_kernels,
                self._normalized_pwm_weights(),
                self.pwm_biases,
                self.pwm_log_gains,
            ):
                z = F.conv1d(scanner_in, w_hat, padding=k // 2)
                neg_thresh = -(0.80 + F.softplus(-bias - 0.80)).view(1, -1, 1)
                gain = F.softplus(log_g).view(1, -1, 1)
                acts_parts.append(self.sparse_relu(gain * (z + neg_thresh)))
            return self.stem_drop(torch.cat(acts_parts, dim=1))

        # unconstrained_dense
        stem_parts = [conv(scanner_in) for conv in self.stem_convs]
        h = torch.cat(stem_parts, dim=1)
        h = self.stem_drop(self.stem_act(self.stem_ln(h)))
        z = self.compose_ln(self.compose_conv(h))
        return self.sparse_relu(z)

    def _upsample_trunk_context(
        self,
        z_pyr: torch.Tensor,
        gru_spatial: torch.Tensor,
        target_length: int,
    ) -> torch.Tensor:
        assert (
            self.trunk_upstream_conv is not None
            and self.trunk_downstream_proj is not None
            and self.trunk_ctx_act is not None
        )
        pad_left = self.trunk_upstream_bins - 1
        z_padded = F.pad(z_pyr, (pad_left, 0))
        up_ctx = self.trunk_upstream_conv(z_padded)  # 5' -> 3' causal upstream context (e.g. proximal APA)
        down_ctx = self.trunk_downstream_proj(gru_spatial)  # 3' -> 5' downstream recurrent context
        trunk_bins = self.trunk_ctx_act(torch.cat([up_ctx, down_ctx], dim=1))  # (B, 2*D, L_pyr)

        l_pyr = trunk_bins.shape[-1]
        stride = 2 ** self.trunk_num_layers
        offset = max(0, (target_length - l_pyr * stride) // 2)
        pos = torch.arange(target_length, device=trunk_bins.device)
        bin_idx = torch.div(pos - offset, stride, rounding_mode="floor").clamp(0, l_pyr - 1)
        return trunk_bins.index_select(dim=-1, index=bin_idx)

    def forward_features(
        self,
        x: torch.Tensor,
        *,
        z_pyr: torch.Tensor | None = None,
        gru_spatial: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] < 5:
            raise ValueError(
                f"DeNovoMotifScannerBranch expects (B, C>=5, L) SALUKI6 tensor, got {tuple(x.shape)}"
            )
        L = x.shape[-1]
        region_struct, utr3_struct, comp_channels, struct_pos = self._structural_features(x)

        bases = x[:, :4, :]
        bases_masked = bases * region_struct.unsqueeze(1)
        # Pure linear occupancy indicator: 1.0 on valid region nucleotides, 0.0 on right-padding
        region_occ = bases_masked.sum(dim=1, keepdim=True)  # (B, 1, L)
        utr3_occ = (bases * utr3_struct.unsqueeze(1)).sum(dim=1, keepdim=True)  # (B, 1, L)

        raw_acts = self._scan_raw_activations(bases_masked, comp_channels)  # (B, M, L)

        if self.gate_mode == "none":
            gated_acts = self.mask_product(raw_acts, region_occ)
        else:
            assert (
                self.local_pool_short is not None
                and self.local_pool_long is not None
                and self.gate_conv1 is not None
                and self.gate_act is not None
                and self.gate_conv2 is not None
                and self.gate_sigmoid is not None
            )
            # Exact linear reverse-cumsum nucleotide distance to 3' polyA end
            nt_to_3prime = torch.flip(
                torch.cumsum(torch.flip(utr3_occ, dims=[-1]), dim=-1),
                dims=[-1],
            )  # (B, 1, L)
            taus = nt_to_3prime.new_tensor(self._END_DECAY_TAUS).view(1, -1, 1)
            # Smooth [0, 1] 3'-end proximity using built-in hookable Tanh: 1 - tanh(d / tau)
            end_decays = (1.0 - self.end_decay_tanh(nt_to_3prime / taus)) * utr3_struct.unsqueeze(1)

            local_short = self.local_pool_short(bases_masked)
            local_long = self.local_pool_long(bases_masked)
            ctx_parts = [struct_pos, end_decays, local_short, local_long]

            if self.gate_mode == "cross_trunk":
                if z_pyr is None or gru_spatial is None:
                    raise ValueError("gate_mode='cross_trunk' requires z_pyr and gru_spatial")
                ctx_parts.append(self._upsample_trunk_context(z_pyr, gru_spatial, L))

            ctx = torch.cat(ctx_parts, dim=1)
            gate = 2.0 * self.gate_sigmoid(self.gate_conv2(self.gate_act(self.gate_conv1(ctx))))
            eff_gate = self.gate_mask_product(gate, region_occ)
            gated_acts = self.gate_apply_product(raw_acts, eff_gate)

        p_sum = self.pool_scale * self.pool_sum_tanh(gated_acts.sum(dim=-1) / self.pool_scale)
        u3_len_feat = self.u3_len_tanh(utr3_occ.sum(dim=-1) / 2000.0)
        if self.pool_mode == "sum":
            if self.training and torch.is_grad_enabled():
                self._cached_pool_acts = p_sum
            else:
                self._cached_pool_acts = None
            return torch.cat([p_sum, u3_len_feat], dim=-1)
        p_max = self.max_pool(gated_acts)
        if self.training and torch.is_grad_enabled():
            self._cached_pool_acts = p_max
        else:
            self._cached_pool_acts = None
        return torch.cat([p_sum, p_max, u3_len_feat], dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        *,
        z_pyr: torch.Tensor | None = None,
        gru_spatial: torch.Tensor | None = None,
    ) -> torch.Tensor:
        feats = self.feat_drop(self.forward_features(x, z_pyr=z_pyr, gru_spatial=gru_spatial))
        out = self.linear_skip(feats)
        if self.mlp is not None:
            out = out + self.mlp(feats)
        return out.squeeze(-1) if self.num_tasks == 1 else out


class SalukiDeNovoMotif(nn.Module):
    """Dual-stream mRNA stability model: ``SalukiExact`` trunk + context-gated de novo motif stream."""

    def __init__(
        self,
        seq_depth: int = 6,
        filters: int = 64,
        kernel_size: int = 5,
        num_layers: int = 5,
        pooling: str = "max",
        dropout: float = 0.15,
        augment_shift: int = 3,
        ln_epsilon: float = 0.007,
        keras_bn_momentum: float = 0.90,
        bn_eps: float = 1e-3,
        head_layernorm: bool = True,
        use_optimal_head: bool = True,
        use_optimal_backbone: bool = False,
        spatial_dropout: bool = False,
        scanner_type: str = "compositional_2layer",
        compartment_mode: str = "utr3",
        gate_mode: str = "cross_trunk",
        motif_channels: int = 128,
        stem_kernels: Sequence[int] = (5, 7, 9),
        compose_kernel_size: int = 5,
        scanner_dropout: float = 0.10,
        min_threshold: float = 0.70,
        init_threshold: float = 1.20,
        pool_scale: float = 4.0,
        pool_mode: str = "sum_max",
        readout_mode: str = "linear_mlp",
        gate_hidden_dim: int = 32,
        trunk_context_dim: int = 16,
        trunk_upstream_bins: int = 9,
        detach_trunk_gate: bool = False,
        motif_hidden_dim: int = 16,
        motif_head_dropout: float = 0.25,
        motif_feat_dropout: float = 0.0,
        motif_lr_mult: float = 1.0,
        motif_weight_decay: float = 1e-3,
        trunk_aux_weight: float = 0.30,
        decouple_trunk_grad: bool = False,
        diversity_weight: float = 0.05,
        feature_decorr_weight: float = 0.0,
        l1_readout_weight: float = 1e-4,
        l2_readout_weight: float = 0.0,
        warmup_start_epoch: int = 0,
        warmup_end_epoch: int = 0,
        num_tasks: int = 1,
    ) -> None:
        super().__init__()
        if int(seq_depth) < 5:
            raise ValueError(f"SalukiDeNovoMotif requires seq_depth >= 5, got {seq_depth}")
        if int(augment_shift) < 0:
            raise ValueError(f"augment_shift must be non-negative, got {augment_shift}")
        if float(motif_lr_mult) <= 0.0:
            raise ValueError(f"motif_lr_mult must be positive, got {motif_lr_mult}")
        if float(motif_weight_decay) < 0.0:
            raise ValueError(f"motif_weight_decay must be non-negative, got {motif_weight_decay}")
        if float(trunk_aux_weight) < 0.0 or float(diversity_weight) < 0.0 or float(l1_readout_weight) < 0.0:
            raise ValueError("Auxiliary loss weights must be non-negative")
        if int(warmup_start_epoch) < 0 or int(warmup_end_epoch) < 0:
            raise ValueError("Warmup epochs must be non-negative")
        if int(warmup_end_epoch) > 0 and int(warmup_end_epoch) < int(warmup_start_epoch):
            raise ValueError("warmup_end_epoch must be >= warmup_start_epoch")
        if int(num_tasks) < 1:
            raise ValueError("num_tasks must be >= 1")

        self.seq_depth = int(seq_depth)
        self.augment_shift = int(augment_shift)
        self.motif_lr_mult = float(motif_lr_mult)
        self.motif_weight_decay = float(motif_weight_decay)
        self.trunk_aux_weight = float(trunk_aux_weight)
        self.decouple_trunk_grad = bool(decouple_trunk_grad)
        self.diversity_weight = float(diversity_weight)
        self.feature_decorr_weight = float(feature_decorr_weight)
        self.l1_readout_weight = float(l1_readout_weight)
        self.l2_readout_weight = float(l2_readout_weight)
        self.warmup_start_epoch = int(warmup_start_epoch)
        self.warmup_end_epoch = int(warmup_end_epoch)
        self.detach_trunk_gate = bool(detach_trunk_gate)
        self.num_tasks = int(num_tasks)
        self.register_buffer("branch_scale", torch.tensor(1.0, dtype=torch.float32))

        self.shift = StochasticShift(self.augment_shift)
        self.trunk = SalukiExact(
            seq_depth=self.seq_depth,
            filters=filters,
            kernel_size=kernel_size,
            num_layers=num_layers,
            pooling=pooling,
            dropout=dropout,
            augment_shift=0,
            ln_epsilon=ln_epsilon,
            keras_bn_momentum=keras_bn_momentum,
            bn_eps=bn_eps,
            head_layernorm=head_layernorm,
            use_optimal_head=use_optimal_head,
            use_optimal_backbone=use_optimal_backbone,
            spatial_dropout=spatial_dropout,
        )
        if self.num_tasks > 1:
            self.trunk.fc2 = nn.Linear(int(filters), self.num_tasks)
            nn.init.normal_(self.trunk.fc2.weight, mean=0.0, std=math.sqrt(2.0 / int(filters)))
            nn.init.zeros_(self.trunk.fc2.bias)

        # Expose trunk head ReLUs as nn.Module instances (matching _SalukiExactAttributionModel).
        self.trunk_head_act1 = nn.ReLU()
        self.trunk_head_act2 = nn.ReLU()

        self.motif_branch = DeNovoMotifScannerBranch(
            scanner_type=scanner_type,
            compartment_mode=compartment_mode,
            gate_mode=gate_mode,
            motif_channels=motif_channels,
            stem_kernels=stem_kernels,
            compose_kernel_size=compose_kernel_size,
            scanner_dropout=scanner_dropout,
            min_threshold=min_threshold,
            init_threshold=init_threshold,
            pool_scale=pool_scale,
            pool_mode=pool_mode,
            readout_mode=readout_mode,
            gate_hidden_dim=gate_hidden_dim,
            trunk_filters=filters,
            trunk_num_layers=num_layers,
            trunk_context_dim=trunk_context_dim,
            trunk_upstream_bins=trunk_upstream_bins,
            motif_hidden_dim=motif_hidden_dim,
            motif_head_dropout=motif_head_dropout,
            motif_feat_dropout=motif_feat_dropout,
            num_tasks=self.num_tasks,
        )
        self._cached_y_trunk: torch.Tensor | None = None

    def _to_bcl(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected 3D input, got {tuple(x.shape)}")
        if x.shape[1] == self.seq_depth:
            return x.float()
        if x.shape[-1] == self.seq_depth:
            return x.transpose(1, 2).float()
        raise ValueError(f"Expected channel depth {self.seq_depth}, got shape {tuple(x.shape)}")

    def optimizer_parameter_groups(
        self,
        *,
        lr: float,
        weight_decay: float = 0.0,
    ) -> list[dict[str, Any]]:
        trunk_params = [p for p in self.trunk.parameters() if p.requires_grad]
        motif_params = [p for p in self.motif_branch.parameters() if p.requires_grad]
        return [
            {
                "params": trunk_params,
                "lr": float(lr),
                "weight_decay": float(weight_decay),
            },
            {
                "params": motif_params,
                "lr": float(lr) * self.motif_lr_mult,
                "weight_decay": self.motif_weight_decay,
            },
        ]

    def _forward_trunk_with_spatial(
        self, shifted: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        t = self.trunk
        z = t.conv0(shifted)
        if t.use_optimal_backbone:
            z = t.stem_act(t.stem_ln(z))
            for blk in t.blocks:
                z = blk["conv"](z)
                z = blk["pool"](z)
                z = blk["ln"](z)
                z = blk["act"](z)
                z = blk["drop"](z)
            z_pyr = z
        else:
            for blk in t.blocks:
                z = blk["ln"](z)
                z = blk["act"](z)
                z = blk["conv"](z)
                z = blk["drop"](z)
                z = blk["pool"](z)
            z_pyr = t.pre_rnn_act(t.pre_rnn_ln(z))

        gru_in = torch.flip(z_pyr.transpose(1, 2), dims=[1])
        gru_out, _ = t.gru(gru_in)  # (B, L_pyr, F) in 3' -> 5' order
        gru_last = gru_out[:, -1, :]
        gru_spatial = torch.flip(gru_out.transpose(1, 2), dims=[-1])  # (B, F, L_pyr) in 5' -> 3' order

        if t.use_optimal_head:
            h = t.drop1(t.bn2(self.trunk_head_act1(t.fc1(gru_last))))
            y_trunk = t.fc2(h)
        else:
            h = t.fc1(self.trunk_head_act1(t.bn1(gru_last)))
            h = t.drop1(h)
            y_trunk = t.fc2(self.trunk_head_act2(t.bn2(h)))

        if self.num_tasks == 1:
            y_trunk = y_trunk.squeeze(-1)
        return y_trunk, z_pyr, gru_spatial

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        scale_key = f"{prefix}branch_scale"
        if scale_key not in state_dict:
            state_dict[scale_key] = torch.tensor(1.0, dtype=torch.float32)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def set_training_epoch(self, epoch: int) -> None:
        """Update ``branch_scale`` smoothly for trunk-first curriculum warmup."""

        if self.warmup_end_epoch <= 0:
            self.branch_scale.fill_(1.0)
            return
        ep = int(epoch)
        if ep <= self.warmup_start_epoch:
            self.branch_scale.fill_(0.0)
            return
        if ep >= self.warmup_end_epoch:
            self.branch_scale.fill_(1.0)
            return
        span = max(1, self.warmup_end_epoch - self.warmup_start_epoch)
        progress = float(ep - self.warmup_start_epoch) / float(span)
        scale = 0.5 * (1.0 - math.cos(math.pi * progress))
        self.branch_scale.fill_(scale)

    def forward_branches(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        shifted = self.shift(self._to_bcl(x))
        y_trunk, z_pyr, gru_spatial = self._forward_trunk_with_spatial(shifted)
        scale = float(self.branch_scale.item())
        if scale == 0.0:
            return y_trunk, torch.zeros_like(y_trunk)
        z_pyr_in = z_pyr.detach() if (self.detach_trunk_gate and self.training) else z_pyr
        gru_in = gru_spatial.detach() if (self.detach_trunk_gate and self.training) else gru_spatial
        y_motif = self.motif_branch(shifted, z_pyr=z_pyr_in, gru_spatial=gru_in) * self.branch_scale
        return y_trunk, y_motif

    def regularization_loss(self) -> torch.Tensor:
        loss = torch.tensor(0.0, device=self.trunk.fc1.weight.device)
        if float(self.branch_scale.item()) == 0.0:
            return loss
        if self.diversity_weight > 0.0:
            loss = loss + self.diversity_weight * self.motif_branch.diversity_loss()
        if self.feature_decorr_weight > 0.0:
            loss = loss + self.feature_decorr_weight * self.motif_branch.decorrelation_loss()
        else:
            self.motif_branch._cached_pool_acts = None
        if self.l1_readout_weight > 0.0:
            loss = loss + self.l1_readout_weight * self.motif_branch.l1_readout_loss()
        if self.l2_readout_weight > 0.0:
            loss = loss + self.l2_readout_weight * self.motif_branch.linear_skip.weight.pow(2).sum(dim=-1).mean()
        return loss

    def training_auxiliary_loss(
        self,
        y_true: torch.Tensor,
        loss_fn: Any,
        aux: Any,
    ) -> torch.Tensor:
        """Compute Rao-Blackwellized trunk co-supervision + filter regularization during training."""

        aux_loss = self.regularization_loss()
        y_trunk = self._cached_y_trunk
        self._cached_y_trunk = None
        if y_trunk is not None and float(self.branch_scale.item()) > 0.0:
            if self.decouple_trunk_grad:
                trunk_loss = loss_fn(y_trunk, y_true, aux).loss
                aux_loss = aux_loss + trunk_loss
            elif self.trunk_aux_weight > 0.0:
                trunk_loss = loss_fn(y_trunk, y_true, aux).loss
                aux_loss = aux_loss + self.trunk_aux_weight * trunk_loss
        return aux_loss

    def clip_gradients(self, max_norm: float) -> None:
        if self.decouple_trunk_grad:
            torch.nn.utils.clip_grad_norm_(self.trunk.parameters(), max_norm=max_norm)
            torch.nn.utils.clip_grad_norm_(self.motif_branch.parameters(), max_norm=max_norm)
        else:
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=max_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_trunk, y_motif = self.forward_branches(x)
        if self.training and torch.is_grad_enabled():
            if float(self.branch_scale.item()) == 0.0:
                self._cached_y_trunk = None
                return y_trunk
            self._cached_y_trunk = y_trunk
            if self.decouple_trunk_grad:
                return y_trunk.detach() + y_motif
        else:
            self._cached_y_trunk = None
        return y_trunk + y_motif

    def export_single_task_state_dict(self, task_index: int) -> dict[str, torch.Tensor]:
        """Slice a multi-task ``SalukiDeNovoMotif`` into a standard ``num_tasks=1`` state_dict."""

        if not 0 <= int(task_index) < self.num_tasks:
            raise ValueError(f"task_index {task_index} out of range for num_tasks={self.num_tasks}")
        t_idx = int(task_index)
        state = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
        if self.num_tasks == 1:
            return state
        prefixes = ["trunk.fc2", "motif_branch.linear_skip"]
        if self.motif_branch.mlp is not None:
            prefixes.append("motif_branch.mlp.4")
        for prefix in prefixes:
            state[f"{prefix}.weight"] = state[f"{prefix}.weight"][t_idx : t_idx + 1].clone()
            state[f"{prefix}.bias"] = state[f"{prefix}.bias"][t_idx : t_idx + 1].clone()
        return state
