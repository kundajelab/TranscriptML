from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
from torch import nn
import torch.nn.functional as F

from transcriptml.models.common import (
    ChannelLayerNorm,
    dropout1d_or_identity,
    dropout_or_identity,
    squeeze_prediction,
)
from transcriptml.models.reproduce import SalukiExact, StochasticShift


def _allocate_channel_splits(total_channels: int, n_groups: int) -> list[int]:
    base = total_channels // n_groups
    rem = total_channels % n_groups
    return [base + (1 if i < rem else 0) for i in range(n_groups)]


def _inv_softplus(value: float) -> float:
    v = max(float(value), 1e-4)
    if v > 20.0:
        return v
    return math.log(math.expm1(v))


class _FusedZeroMeanConv1d(nn.Module):
    """Multi-width 1D nucleotide stem executed as a single fused ``F.conv1d`` call.

    Each sub-bank has its own width ``k`` (for proper fan-in initialization and exact
    support), is zero-centered across the four nucleotide channels so uniform background
    and zero padding produce zero pre-activation, and is zero-padded in weight space to
    ``max(kernel_sizes)`` so all banks run in one cuDNN convolution without allocating
    per-bank ``(B, C, L)`` intermediate tensors.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_sizes: Sequence[int],
        *,
        base_channels: int = 4,
    ) -> None:
        super().__init__()
        if in_channels < base_channels:
            raise ValueError(f"in_channels ({in_channels}) must be >= base_channels ({base_channels})")
        kernels = tuple(int(k) for k in kernel_sizes)
        if not kernels or any(k < 3 or k % 2 == 0 for k in kernels):
            raise ValueError(f"kernel_sizes must be odd integers >= 3; got {kernel_sizes!r}")
        if int(out_channels) < len(kernels):
            raise ValueError("out_channels must be at least len(kernel_sizes)")

        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.base_channels = int(base_channels)
        self.kernel_sizes = kernels
        self.k_max = max(kernels)
        self.splits = _allocate_channel_splits(self.out_channels, len(kernels))
        self.weights = nn.ParameterList(
            [
                nn.Parameter(torch.empty(out_c, self.in_channels, k))
                for k, out_c in zip(self.kernel_sizes, self.splits)
            ]
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for w in self.weights:
            nn.init.kaiming_normal_(w, a=0.0, mode="fan_in", nonlinearity="relu")

    def effective_bank_weights(self) -> list[torch.Tensor]:
        banks: list[torch.Tensor] = []
        for w in self.weights:
            if self.in_channels == self.base_channels:
                banks.append(w - w.mean(dim=1, keepdim=True))
            else:
                w_base = w[:, : self.base_channels, :]
                w_base = w_base - w_base.mean(dim=1, keepdim=True)
                banks.append(torch.cat([w_base, w[:, self.base_channels :, :]], dim=1))
        return banks

    def fused_weight(self) -> torch.Tensor:
        banks = self.effective_bank_weights()
        if len(banks) == 1:
            return banks[0]
        padded: list[torch.Tensor] = []
        for w in banks:
            pad_tot = self.k_max - int(w.shape[-1])
            if pad_tot > 0:
                pad_l = pad_tot // 2
                padded.append(F.pad(w, (pad_l, pad_tot - pad_l)))
            else:
                padded.append(w)
        return torch.cat(padded, dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv1d(x, self.fused_weight(), padding=self.k_max // 2)


class _BiasFreeChannelLayerNorm(nn.Module):
    """Affine-gain-only ``LayerNorm`` over channels for ``(B, C, L)`` tensors.

    Omitting an unconstrained additive bias immediately before ``ReLU(z - tau)``
    prevents LayerNorm from shifting ``z`` upward to bypass ``min_threshold``.
    """

    def __init__(self, channels: int, eps: float = 0.007) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps, elementwise_affine=True, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class _DilatedResidualBlock1d(nn.Module):
    """Zero-initialized depthwise-separable dilated residual block for local flanking syntax."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 5,
        dilation: int = 4,
        dropout: float = 0.0,
        ln_epsilon: float = 0.007,
    ) -> None:
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 == 0:
            raise ValueError(f"context_kernel_size must be an odd integer >= 3; got {kernel_size}")
        if dilation < 1:
            raise ValueError(f"context_dilation must be >= 1; got {dilation}")
        pad = int(dilation) * (int(kernel_size) // 2)
        self.radius = pad
        self.ln = ChannelLayerNorm(channels, eps=float(ln_epsilon))
        self.act = nn.GELU()
        self.dw_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=int(kernel_size),
            dilation=int(dilation),
            padding=pad,
            groups=channels,
            bias=False,
        )
        self.pw_conv = nn.Conv1d(channels, channels, kernel_size=1, bias=False)
        self.drop = dropout1d_or_identity(float(dropout))
        nn.init.zeros_(self.pw_conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.ln(x))
        h = self.pw_conv(self.dw_conv(h))
        return x + self.drop(h)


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
    """Configuration for single-task ``SalukiDeNovoMotif``."""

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

    # High-resolution cropped 3' UTR de novo motif stream (locked single-task default)
    gate_mode: str = "none"
    motif_channels: int = 64
    stem_kernels: tuple[int, ...] | list[int] = (5, 7, 9)
    compose_kernel_size: int = 3
    context_dilation: int = 0
    context_kernel_size: int = 5
    scanner_dropout: float = 0.15
    min_threshold: float = 0.85
    init_threshold: float = 1.40
    pool_scale: float = 10.0
    pool_mode: str = "sum_max"
    gate_hidden_dim: int = 24
    motif_feat_dropout: float = 0.25

    # Residual optimization & regularization
    motif_lr_mult: float = 1.5
    motif_weight_decay: float = 1e-3
    trunk_aux_weight: float = 1.0
    decouple_trunk_grad: bool = True
    diversity_weight: float = 0.05
    l1_readout_weight: float = 5e-5
    l2_readout_weight: float = 5e-3
    warmup_start_epoch: int = 10
    warmup_end_epoch: int = 28

    def to_kwargs(self) -> dict[str, Any]:
        data = asdict(self)
        data["stem_kernels"] = list(data["stem_kernels"])
        return data


class DeNovoMotifScannerBranch(nn.Module):
    """Cropped stride=1 3' UTR de novo motif scanner with exact DeepSHAP conservation.

    Internally aligns and crops each batch to its active 3' UTR span ``max_u3_len``
    plus the exact receptive-field halo so convs, LayerNorms, and gates never scan
    5' UTR, CDS, or trailing right-padding zeros. All structural coordinates derive
    strictly from ``x[:, 4:, :]`` and linear nucleotide occupancy so DeepLIFT/SHAP
    conservation holds to ``< 1e-6`` on both shuffle and all-zero baselines.
    """

    _POS_LOCAL_STOP_TAUS: tuple[float, ...] = (100.0, 400.0, 1600.0)
    _POS_LOCAL_END_TAUS: tuple[float, ...] = (35.0, 250.0, 1000.0)

    def __init__(
        self,
        *,
        gate_mode: str = "none",
        motif_channels: int = 64,
        stem_kernels: Sequence[int] = (5, 7, 9),
        compose_kernel_size: int = 3,
        context_dilation: int = 0,
        context_kernel_size: int = 5,
        scanner_dropout: float = 0.15,
        min_threshold: float = 0.85,
        init_threshold: float = 1.40,
        pool_scale: float = 10.0,
        pool_mode: str = "sum_max",
        gate_hidden_dim: int = 24,
        motif_feat_dropout: float = 0.25,
        ln_epsilon: float = 0.007,
    ) -> None:
        super().__init__()
        gate_kind = str(gate_mode).strip().lower()
        if gate_kind not in {"none", "minimal", "pos_local"}:
            raise ValueError(
                f"gate_mode must be 'none', 'minimal', or 'pos_local'; got {gate_mode!r}"
            )
        if int(compose_kernel_size) < 1 or int(compose_kernel_size) % 2 == 0:
            raise ValueError(f"compose_kernel_size must be an odd positive integer; got {compose_kernel_size}")
        if int(context_dilation) < 0:
            raise ValueError(f"context_dilation must be >= 0; got {context_dilation}")
        if float(pool_scale) <= 0.0:
            raise ValueError("pool_scale must be positive")
        pool_kind = str(pool_mode).strip().lower()
        if pool_kind not in {"sum_max", "sum"}:
            raise ValueError(f"pool_mode must be 'sum_max' or 'sum'; got {pool_mode!r}")

        self.gate_mode = gate_kind
        self.motif_channels = int(motif_channels)
        self.stem_kernels = tuple(int(k) for k in stem_kernels)
        self.compose_kernel_size = int(compose_kernel_size)
        self.context_dilation = int(context_dilation)
        self.context_kernel_size = int(context_kernel_size)
        self.min_threshold = float(min_threshold)
        self.init_threshold = float(max(init_threshold, min_threshold + 0.05))
        self.pool_scale = float(pool_scale)
        self.pool_mode = pool_kind

        self.stem_conv = _FusedZeroMeanConv1d(
            4,
            self.motif_channels,
            self.stem_kernels,
            base_channels=4,
        )
        self.stem_ln = ChannelLayerNorm(self.motif_channels, eps=float(ln_epsilon))
        self.stem_act = nn.GELU()
        self.stem_drop = dropout1d_or_identity(float(scanner_dropout))
        self.compose_conv = nn.Conv1d(
            self.motif_channels,
            self.motif_channels,
            kernel_size=self.compose_kernel_size,
            padding=self.compose_kernel_size // 2,
            bias=False,
        )
        self.context_block: _DilatedResidualBlock1d | None
        if self.context_dilation > 0:
            self.context_block = _DilatedResidualBlock1d(
                self.motif_channels,
                kernel_size=self.context_kernel_size,
                dilation=self.context_dilation,
                dropout=float(scanner_dropout),
                ln_epsilon=float(ln_epsilon),
            )
            ctx_radius = self.context_block.radius
        else:
            self.context_block = None
            ctx_radius = 0

        self.compose_ln = _BiasFreeChannelLayerNorm(self.motif_channels, eps=float(ln_epsilon))
        self.threshold_raw = nn.Parameter(
            torch.full((self.motif_channels,), _inv_softplus(self.init_threshold - self.min_threshold))
        )

        conv_radius = (self.stem_conv.k_max // 2) + (self.compose_kernel_size // 2) + ctx_radius
        self.rf_halo = conv_radius + (48 if self.gate_mode == "pos_local" else 0)

        self.sparse_relu = nn.ReLU()
        self.end_decay_tanh = nn.Tanh()
        self.u3_track_tanh = nn.Tanh()
        self.pool_sum_tanh = nn.Tanh()
        self.u3_len_tanh = nn.Tanh()
        self.max_pool = _GlobalMaxPool1d()
        self.mask_product = _ElementwiseProduct()
        self.gate_apply_product = _ElementwiseProduct()

        if self.gate_mode == "minimal":
            self.local_pool_short = None
            self.local_pool_long = None
            self.end_scale_raw = nn.Parameter(
                torch.tensor([_inv_softplus(100.0), _inv_softplus(1000.0)], dtype=torch.float32)
            )
            self.len_scale_raw = nn.Parameter(
                torch.tensor([_inv_softplus(1000.0)], dtype=torch.float32)
            )
            ctx_channels = 7  # log1p(d_stop), 2 learnable end_decays, learnable u3_len, 3 ch5 splice coords
            self.gate_conv1 = nn.Conv1d(ctx_channels, int(gate_hidden_dim), kernel_size=1)
            self.gate_act = nn.GELU()
            self.gate_conv2 = nn.Conv1d(int(gate_hidden_dim), self.motif_channels, kernel_size=1)
            self.gate_sigmoid = nn.Sigmoid()
            nn.init.normal_(self.gate_conv2.weight, mean=0.0, std=1e-2)
            nn.init.zeros_(self.gate_conv2.bias)
        elif self.gate_mode == "pos_local":
            self.local_pool_short = nn.AvgPool1d(kernel_size=33, stride=1, padding=16)
            self.local_pool_long = nn.AvgPool1d(kernel_size=97, stride=1, padding=48)
            self.register_parameter("end_scale_raw", None)
            self.register_parameter("len_scale_raw", None)
            ctx_channels = 9 + 8
            self.gate_conv1 = nn.Conv1d(ctx_channels, int(gate_hidden_dim), kernel_size=1)
            self.gate_act = nn.GELU()
            self.gate_conv2 = nn.Conv1d(int(gate_hidden_dim), self.motif_channels, kernel_size=1)
            self.gate_sigmoid = nn.Sigmoid()
            nn.init.normal_(self.gate_conv2.weight, mean=0.0, std=1e-2)
            nn.init.zeros_(self.gate_conv2.bias)
        else:
            self.local_pool_short = None
            self.local_pool_long = None
            self.register_parameter("end_scale_raw", None)
            self.register_parameter("len_scale_raw", None)
            self.gate_conv1 = None
            self.gate_act = None
            self.gate_conv2 = None
            self.gate_sigmoid = None

        self.in_features = (
            (2 * self.motif_channels + 1) if self.pool_mode == "sum_max" else (self.motif_channels + 1)
        )
        self.feat_drop = dropout_or_identity(float(motif_feat_dropout))
        self.linear_skip = nn.Linear(self.in_features, 1)
        self.reset_head_parameters()

    def reset_head_parameters(self) -> None:
        nn.init.normal_(self.linear_skip.weight, mean=0.0, std=0.002)
        nn.init.zeros_(self.linear_skip.bias)

    def diversity_loss(self) -> torch.Tensor:
        """Shift-invariant cosine repulsion preventing stem filters from collapsing onto one motif."""

        bank_weights = self.stem_conv.effective_bank_weights()
        k_max = self.stem_conv.k_max
        padded_units: list[torch.Tensor] = []
        for w in bank_weights:
            w_base = w[:, :4, :]
            norm = w_base.flatten(1).norm(dim=1).view(-1, 1, 1).clamp_min(1e-6)
            w_unit = w_base / norm
            pad_tot = k_max - int(w_base.shape[-1])
            if pad_tot > 0:
                pad_l = pad_tot // 2
                padded_units.append(F.pad(w_unit, (pad_l, pad_tot - pad_l)))
            else:
                padded_units.append(w_unit)
        w_all = torch.cat(padded_units, dim=0)
        m_all = w_all.shape[0]
        if m_all <= 1:
            return torch.tensor(0.0, device=w_all.device)
        max_shift = min(2, k_max // 2)
        xcorr = F.conv1d(w_all, w_all, padding=max_shift)
        max_sim = xcorr.amax(dim=-1)
        eye = torch.eye(m_all, device=w_all.device, dtype=torch.bool)
        off_diag = max_sim.masked_fill(eye, 0.0)
        return F.relu(off_diag - 0.30).pow(2).mean()

    def l1_readout_loss(self) -> torch.Tensor:
        return self.linear_skip.weight.abs().mean()

    def _extract_utr3_window(
        self, x: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Left-align and crop each batch item's active 3' UTR with exact ``rf_halo`` padding."""

        B, C, L = x.shape
        dtype = x.dtype
        device = x.device
        halo = self.rf_halo

        pos = torch.arange(L, device=device).unsqueeze(0)  # (1, L)
        codon_ch = x[:, 4, :]
        has_cds = (codon_ch > 0.5).any(dim=-1)  # (B,)
        cds_end_raw = torch.where(codon_ch > 0.5, pos, -10).amax(dim=-1) + 3
        # Sequences without any CDS mark (e.g. noncoding or 5'-truncated to pure 3' UTR) intentionally
        # leave the 3' UTR branch inactive because the trunk already sees the sequence without CDS/5'UTR noise.
        cds_end = torch.where(has_cds, cds_end_raw, torch.full_like(cds_end_raw, L))  # (B,)

        utr3_struct = (pos >= cds_end.unsqueeze(1)).to(dtype)  # (B, L)
        bases_utr3 = x[:, :4, :] * utr3_struct.unsqueeze(1)  # linear wrt x[:, :4, :]

        # Detached active span used purely to pick batch crop integer max_u3_len
        active_pos = bases_utr3.detach().ne(0).any(dim=1)  # (B, L)
        if bool(active_pos.any().item()):
            active_end = torch.where(active_pos, pos, 0).amax(dim=-1) + 1
            max_u3_len = int((active_end - cds_end).clamp(min=1).amax().item())
        else:
            max_u3_len = 1

        rel = torch.arange(-halo, max_u3_len + halo, device=device).unsqueeze(0)  # (1, L_crop)
        L_crop = int(rel.shape[-1])
        src_pos = cds_end.unsqueeze(1) + rel  # (B, L_crop)
        in_utr3_crop = (has_cds.unsqueeze(1) & (rel >= 0) & (src_pos >= 0) & (src_pos < L)).to(dtype)
        gather_idx = src_pos.clamp(0, L - 1)

        bases_crop = (
            torch.gather(
                bases_utr3,
                dim=-1,
                index=gather_idx.unsqueeze(1).expand(B, 4, L_crop),
            )
            * in_utr3_crop.unsqueeze(1)
        )
        d_stop = rel.clamp(min=0).to(dtype).unsqueeze(1)  # (1, 1, L_crop)

        if C >= 6 and self.gate_mode != "none":
            splice_ch = x[:, 5, :]
            has_sj = (splice_ch > 0.5).any(dim=-1, keepdim=True)  # (B, 1)
            last_sj = torch.where(splice_ch > 0.5, pos, -10).amax(dim=-1, keepdim=True)  # (B, 1)
            sj_crop = (
                torch.gather(splice_ch, dim=-1, index=gather_idx) * in_utr3_crop
            ).unsqueeze(1)
            after_last_sj_crop = ((has_sj & (src_pos >= last_sj)).to(dtype) * in_utr3_crop).unsqueeze(1)
            dist_to_last_sj_crop = (
                (last_sj - src_pos).clamp(min=0).to(dtype)
                * has_sj.to(dtype)
                * in_utr3_crop
            ).unsqueeze(1)
            utr3_intron_crop = (
                (has_cds.unsqueeze(1) & has_sj & (last_sj >= cds_end.unsqueeze(1) + 50)).to(dtype)
                * in_utr3_crop
            ).unsqueeze(1)
        else:
            z1 = bases_crop.new_zeros((B, 1, L_crop))
            sj_crop = z1
            after_last_sj_crop = z1
            dist_to_last_sj_crop = z1
            utr3_intron_crop = z1

        return (
            bases_crop,
            in_utr3_crop.unsqueeze(1),
            d_stop,
            sj_crop,
            after_last_sj_crop,
            dist_to_last_sj_crop,
            utr3_intron_crop,
        )

    def _scan_raw_activations(self, bases_crop: torch.Tensor) -> torch.Tensor:
        h = self.stem_drop(self.stem_act(self.stem_ln(self.stem_conv(bases_crop))))
        z = self.compose_conv(h)
        if self.context_block is not None:
            z = self.context_block(z)
        z_norm = self.compose_ln(z)
        tau = (self.min_threshold + F.softplus(self.threshold_raw)).view(1, -1, 1)
        return self.sparse_relu(z_norm - tau)

    def _forward_features_chunk(self, x: torch.Tensor) -> torch.Tensor:
        (
            bases_crop,
            in_utr3_crop,
            d_stop,
            sj_crop,
            after_last_sj_crop,
            dist_to_last_sj_crop,
            utr3_intron_crop,
        ) = self._extract_utr3_window(x)

        # Pure linear nucleotide occupancy on cropped 3' UTR: 1.0 on active 3' UTR bases, 0.0 on halos/padding
        utr3_occ = bases_crop.sum(dim=1, keepdim=True)  # (B, 1, L_crop)
        utr3_len = utr3_occ.sum(dim=-1)  # (B, 1)

        raw_acts = self._scan_raw_activations(bases_crop)  # (B, M, L_crop)
        masked_acts = self.mask_product(raw_acts, utr3_occ)

        if self.gate_mode == "none":
            gated_acts = masked_acts
        elif self.gate_mode == "minimal":
            assert (
                self.end_scale_raw is not None
                and self.len_scale_raw is not None
                and self.gate_conv1 is not None
                and self.gate_act is not None
                and self.gate_conv2 is not None
                and self.gate_sigmoid is not None
            )
            B, _, L_crop = utr3_occ.shape
            nt_to_3prime = torch.flip(
                torch.cumsum(torch.flip(utr3_occ, dims=[-1]), dim=-1),
                dims=[-1],
            )
            end_scales = F.softplus(self.end_scale_raw).clamp_min(10.0).view(1, -1, 1)
            end_prox = (1.0 - self.end_decay_tanh(nt_to_3prime / end_scales)) * in_utr3_crop

            len_scale = F.softplus(self.len_scale_raw).clamp_min(50.0).view(1, 1, 1)
            len_track = (
                self.u3_track_tanh(utr3_len.unsqueeze(-1) / len_scale).expand(B, 1, L_crop)
                * in_utr3_crop
            )
            log_d_stop = (torch.log1p(d_stop) / 8.0).expand(B, 1, L_crop) * in_utr3_crop
            log_d_sj = (torch.log1p(dist_to_last_sj_crop) / 8.0) * in_utr3_crop

            ctx = torch.cat(
                [
                    log_d_stop,
                    end_prox,
                    len_track,
                    sj_crop,
                    after_last_sj_crop,
                    log_d_sj,
                ],
                dim=1,
            )  # (B, 7, L_crop)
            gate = 2.0 * self.gate_sigmoid(self.gate_conv2(self.gate_act(self.gate_conv1(ctx))))
            gated_acts = self.gate_apply_product(masked_acts, gate)
        else:  # pos_local (17-track hand-crafted reference from C15)
            assert (
                self.local_pool_short is not None
                and self.local_pool_long is not None
                and self.gate_conv1 is not None
                and self.gate_act is not None
                and self.gate_conv2 is not None
                and self.gate_sigmoid is not None
            )
            B, _, L_crop = utr3_occ.shape
            nt_to_3prime = torch.flip(
                torch.cumsum(torch.flip(utr3_occ, dims=[-1]), dim=-1),
                dims=[-1],
            )
            taus = nt_to_3prime.new_tensor(self._POS_LOCAL_END_TAUS).view(1, -1, 1)
            end_decays = (1.0 - self.end_decay_tanh(nt_to_3prime / taus)) * in_utr3_crop

            ribosome_clear = ((1.0 - torch.exp(-d_stop / 15.0)).expand(B, 1, L_crop)) * in_utr3_crop
            stop_decays = [
                (torch.exp(-d_stop / tau).expand(B, 1, L_crop)) * in_utr3_crop
                for tau in self._POS_LOCAL_STOP_TAUS
            ]
            # Normalize AvgPool1d at BOTH the stop-codon and 3' poly(A) boundaries using detached occupied bases
            occ_detached = utr3_occ.detach()
            short_cov = self.local_pool_short(occ_detached).clamp_min(1.0 / 33.0)
            long_cov = self.local_pool_long(occ_detached).clamp_min(1.0 / 97.0)
            local_short = (self.local_pool_short(bases_crop) / short_cov) * in_utr3_crop
            local_long = (self.local_pool_long(bases_crop) / long_cov) * in_utr3_crop

            ctx = torch.cat(
                [
                    ribosome_clear,
                    *stop_decays,
                    after_last_sj_crop,
                    utr3_intron_crop,
                    end_decays,
                    local_short,
                    local_long,
                ],
                dim=1,
            )  # (B, 17, L_crop)
            gate = 2.0 * self.gate_sigmoid(self.gate_conv2(self.gate_act(self.gate_conv1(ctx))))
            gated_acts = self.gate_apply_product(masked_acts, gate)

        p_sum = self.pool_scale * self.pool_sum_tanh(gated_acts.sum(dim=-1) / self.pool_scale)
        u3_len_feat = self.u3_len_tanh(utr3_len / 2000.0)
        if self.pool_mode == "sum":
            return torch.cat([p_sum, u3_len_feat], dim=-1)
        p_max = self.max_pool(gated_acts)
        return torch.cat([p_sum, p_max, u3_len_feat], dim=-1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3 or x.shape[1] < 5:
            raise ValueError(
                f"DeNovoMotifScannerBranch expects (B, C>=5, L) SALUKI6 tensor, got {tuple(x.shape)}"
            )
        B, _, L = x.shape
        hooks_active = any(
            bool(m._forward_hooks)
            or bool(m._forward_pre_hooks)
            or bool(m._backward_hooks)
            or bool(getattr(m, "_backward_pre_hooks", None))
            for m in self.modules()
        )
        if B <= 16 or L <= 512 or hooks_active:
            return self._forward_features_chunk(x)

        # Length-sorted micro-bucketing prevents a single 10-kb 3' UTR from padding all 64 batch items.
        with torch.no_grad():
            pos = torch.arange(L, device=x.device).unsqueeze(0)
            codon_ch = x[:, 4, :] > 0.5
            has_cds = codon_ch.any(dim=-1)
            cds_end = torch.where(has_cds, torch.where(codon_ch, pos, -10).amax(dim=-1) + 3, L)
            active = x[:, :4, :].ne(0).any(dim=1)
            act_end = torch.where(active, pos, 0).amax(dim=-1) + 1
            u3_span = (act_end - cds_end).clamp(min=0)
            perm = torch.argsort(u3_span)
            inv_perm = torch.argsort(perm)

        x_sorted = x.index_select(0, perm)
        chunks = [self._forward_features_chunk(chunk) for chunk in x_sorted.split(16, dim=0)]
        return torch.cat(chunks, dim=0).index_select(0, inv_perm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.feat_drop(self.forward_features(x))
        return self.linear_skip(feats).squeeze(-1)


class SalukiDeNovoMotif(nn.Module):
    """Single-task dual-stream mRNA stability model: ``SalukiExact`` trunk + cropped 3' UTR scanner."""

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
        gate_mode: str = "none",
        motif_channels: int = 64,
        stem_kernels: Sequence[int] = (5, 7, 9),
        compose_kernel_size: int = 3,
        context_dilation: int = 0,
        context_kernel_size: int = 5,
        scanner_dropout: float = 0.15,
        min_threshold: float = 0.85,
        init_threshold: float = 1.40,
        pool_scale: float = 10.0,
        pool_mode: str = "sum_max",
        gate_hidden_dim: int = 24,
        motif_feat_dropout: float = 0.25,
        motif_lr_mult: float = 1.5,
        motif_weight_decay: float = 1e-3,
        trunk_aux_weight: float = 1.0,
        decouple_trunk_grad: bool = True,
        diversity_weight: float = 0.05,
        l1_readout_weight: float = 5e-5,
        l2_readout_weight: float = 5e-3,
        warmup_start_epoch: int = 10,
        warmup_end_epoch: int = 28,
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
        if (
            float(trunk_aux_weight) < 0.0
            or float(diversity_weight) < 0.0
            or float(l1_readout_weight) < 0.0
            or float(l2_readout_weight) < 0.0
        ):
            raise ValueError("Auxiliary/regularization loss weights must be non-negative")
        if int(warmup_start_epoch) < 0 or int(warmup_end_epoch) < 0:
            raise ValueError("Warmup epochs must be non-negative")
        if int(warmup_end_epoch) > 0 and int(warmup_end_epoch) < int(warmup_start_epoch):
            raise ValueError("warmup_end_epoch must be >= warmup_start_epoch")

        self.seq_depth = int(seq_depth)
        self.augment_shift = int(augment_shift)
        self.motif_lr_mult = float(motif_lr_mult)
        self.motif_weight_decay = float(motif_weight_decay)
        self.trunk_aux_weight = float(trunk_aux_weight)
        self.decouple_trunk_grad = bool(decouple_trunk_grad)
        self.diversity_weight = float(diversity_weight)
        self.l1_readout_weight = float(l1_readout_weight)
        self.l2_readout_weight = float(l2_readout_weight)
        self.warmup_start_epoch = int(warmup_start_epoch)
        self.warmup_end_epoch = int(warmup_end_epoch)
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
        self.motif_branch = DeNovoMotifScannerBranch(
            gate_mode=gate_mode,
            motif_channels=motif_channels,
            stem_kernels=stem_kernels,
            compose_kernel_size=compose_kernel_size,
            context_dilation=context_dilation,
            context_kernel_size=context_kernel_size,
            scanner_dropout=scanner_dropout,
            min_threshold=min_threshold,
            init_threshold=init_threshold,
            pool_scale=pool_scale,
            pool_mode=pool_mode,
            gate_hidden_dim=gate_hidden_dim,
            motif_feat_dropout=motif_feat_dropout,
            ln_epsilon=ln_epsilon,
        )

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
                "lr_mult": 1.0,
            },
            {
                "params": motif_params,
                "lr": float(lr) * self.motif_lr_mult,
                "weight_decay": self.motif_weight_decay,
                "lr_mult": self.motif_lr_mult,
            },
        ]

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
        y_trunk = squeeze_prediction(self.trunk(shifted)).reshape(-1)
        if float(self.branch_scale.item()) == 0.0:
            return y_trunk, torch.zeros_like(y_trunk)
        y_motif = self.motif_branch(shifted) * self.branch_scale
        return y_trunk, y_motif

    def regularization_loss(self) -> torch.Tensor:
        loss = torch.tensor(0.0, device=self.trunk.fc1.weight.device)
        if float(self.branch_scale.item()) == 0.0:
            return loss
        if self.diversity_weight > 0.0:
            loss = loss + self.diversity_weight * self.motif_branch.diversity_loss()
        if self.l1_readout_weight > 0.0:
            loss = loss + self.l1_readout_weight * self.motif_branch.l1_readout_loss()
        if self.l2_readout_weight > 0.0:
            loss = loss + self.l2_readout_weight * self.motif_branch.linear_skip.weight.pow(2).sum()
        return loss

    def compute_training_loss(
        self,
        x: torch.Tensor,
        y_true: torch.Tensor,
        loss_fn: Any,
        aux: Any,
    ) -> tuple[torch.Tensor, Any, torch.Tensor]:
        """Stateless training step returning ``(yhat, primary_loss_output, total_loss)``."""

        y_trunk, y_motif = self.forward_branches(x)
        branch_active = float(self.branch_scale.item()) > 0.0
        if branch_active and self.decouple_trunk_grad:
            yhat = y_trunk.detach() + y_motif
            loss_output = loss_fn(yhat, y_true, aux)
            total_loss = loss_output.loss + self.regularization_loss()
            if self.trunk_aux_weight > 0.0:
                trunk_loss = loss_fn(y_trunk, y_true, aux).loss
                total_loss = total_loss + self.trunk_aux_weight * trunk_loss
        else:
            yhat = y_trunk + y_motif
            loss_output = loss_fn(yhat, y_true, aux)
            total_loss = loss_output.loss + self.regularization_loss()
            if branch_active and self.trunk_aux_weight > 0.0:
                total_loss = total_loss + self.trunk_aux_weight * loss_fn(y_trunk, y_true, aux).loss
        return yhat, loss_output, total_loss

    def clip_gradients(self, max_norm: float) -> None:
        if self.decouple_trunk_grad:
            torch.nn.utils.clip_grad_norm_(self.trunk.parameters(), max_norm=max_norm)
            torch.nn.utils.clip_grad_norm_(self.motif_branch.parameters(), max_norm=max_norm)
        else:
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=max_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_trunk, y_motif = self.forward_branches(x)
        return y_trunk + y_motif
