from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import torch
from torch import nn

from transcriptml.models.reproduce import SalukiExact, StochasticShift


IUPAC_TO_BASES: dict[str, tuple[int, ...]] = {
    "A": (0,),
    "C": (1,),
    "G": (2,),
    "U": (3,),
    "T": (3,),
    "R": (0, 2),
    "Y": (1, 3),
    "S": (1, 2),
    "W": (0, 3),
    "K": (2, 3),
    "M": (0, 1),
    "B": (1, 2, 3),
    "D": (0, 2, 3),
    "H": (0, 1, 3),
    "V": (0, 1, 2),
    "N": (0, 1, 2, 3),
}

# Fixed, unbiased 36-motif panel: 28 broadly conserved TargetScan human miRNA
# 7mer-m8 seeds + 8 canonical 3' UTR RBP / polyA motifs.
DEFAULT_CONSERVED_3UTR_MOTIFS: tuple[str, ...] = (
    # 28 broadly conserved TargetScan human miRNA 7mer-m8 seeds
    "CUACCUC",  # let-7
    "UGCUGCU",  # miR-15/16
    "GCACUUU",  # miR-17/20/106
    "UUUGCAC",  # miR-19ab
    "GUGCAAU",  # miR-25/92a
    "UGGUGCU",  # miR-29abc
    "UUGCACU",  # miR-130/301
    "UGAAUGU",  # miR-181
    "AUAAGCU",  # miR-21
    "AAUGUGA",  # miR-23
    "CUGAGCC",  # miR-24
    "UACUUGA",  # miR-26
    "ACUGUGA",  # miR-27
    "GUUUACA",  # miR-30
    "CACUGCC",  # miR-34/449
    "AGCACUU",  # miR-93
    "GUACUGU",  # miR-101
    "AUGCUGC",  # miR-103/107
    "UGCCUUU",  # miR-124
    "CUCAGGG",  # miR-125
    "CACCAGC",  # miR-138
    "AACCACU",  # miR-140
    "GCACUGA",  # miR-148/152
    "AGCAUUA",  # miR-155
    "ACACUGG",  # miR-199
    "CAGUAUU",  # miR-200bc
    "AUGUAGC",  # miR-221/222
    "GAACAAA",  # miR-375
    # 8 canonical 3' UTR RBP / polyA motifs
    "UUAUUUAUU",  # ARE_9
    "UAUUUAU",  # ARE_7
    "AUUUA",  # ARE_5
    "UGUAHAUA",  # PRE (IUPAC H = A/C/U)
    "UGUUUGUUUGU",  # GRE
    "CCCUCCC",  # PCBP_polyC_7
    "CCCUCC",  # polyC_6
    "AAUAAA",  # PAS
)


def parse_iupac_motif(motif: str) -> list[tuple[int, ...]]:
    """Parse an IUPAC (or bracketed) RNA/DNA motif into allowed base-channel tuples."""

    text = str(motif).strip().upper()
    if not text:
        raise ValueError("Motif string must be non-empty")
    positions: list[tuple[int, ...]] = []
    idx = 0
    while idx < len(text):
        ch = text[idx]
        if ch == "[":
            end = text.find("]", idx + 1)
            if end == -1:
                raise ValueError(f"Unmatched '[' in motif: {motif!r}")
            tokens = [tok.strip() for tok in text[idx + 1 : end].split("|") if tok.strip()]
            if not tokens:
                raise ValueError(f"Empty bracket group in motif: {motif!r}")
            allowed: set[int] = set()
            for tok in tokens:
                if len(tok) != 1 or tok not in IUPAC_TO_BASES:
                    raise ValueError(f"Invalid IUPAC symbol {tok!r} in motif {motif!r}")
                allowed.update(IUPAC_TO_BASES[tok])
            positions.append(tuple(sorted(allowed)))
            idx = end + 1
        elif ch == "]":
            raise ValueError(f"Unmatched ']' in motif: {motif!r}")
        else:
            if ch not in IUPAC_TO_BASES:
                raise ValueError(f"Unknown IUPAC symbol {ch!r} in motif {motif!r}")
            positions.append(IUPAC_TO_BASES[ch])
            idx += 1
    return positions


@dataclass
class SalukiUTR3MotifConfig:
    """Configuration for ``SalukiUTR3Motif`` matching ``Saluki_v2`` trunk defaults."""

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
    motifs: tuple[str, ...] | list[str] | None = None
    motif_hidden_dim: int = 16
    motif_dropout: float = 0.2
    motif_end_decay_nt: float = 500.0
    motif_lr: float = 5e-4
    motif_weight_decay: float = 1e-2

    def to_kwargs(self) -> dict[str, Any]:
        """Return constructor keyword arguments for ``SalukiUTR3Motif``."""

        data = asdict(self)
        if data["motifs"] is not None:
            data["motifs"] = list(data["motifs"])
        return data


class FixedMotifUTR3Branch(nn.Module):
    """Frozen 1-motif-per-filter 3'-UTR-masked convolutional scanner + small readout head."""

    def __init__(
        self,
        motifs: Sequence[str] | None = None,
        *,
        hidden_dim: int = 16,
        dropout: float = 0.2,
        end_decay_nt: float = 500.0,
    ) -> None:
        super().__init__()
        motif_tuple = tuple(DEFAULT_CONSERVED_3UTR_MOTIFS if motifs is None else motifs)
        if not motif_tuple:
            raise ValueError("motifs must contain at least one motif")
        if int(hidden_dim) < 1:
            raise ValueError("hidden_dim must be positive")
        if not 0.0 <= float(dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if float(end_decay_nt) <= 0.0:
            raise ValueError("end_decay_nt must be positive")

        parsed = [parse_iupac_motif(m) for m in motif_tuple]
        motif_lengths = [len(p) for p in parsed]
        max_k = max(motif_lengths)
        num_motifs = len(motif_tuple)

        self.motifs = motif_tuple
        self.num_motifs = num_motifs
        self.kernel_size = max_k
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.end_decay_nt = float(end_decay_nt)

        self.conv = nn.Conv1d(4, num_motifs, kernel_size=max_k, padding=0, bias=True)
        with torch.no_grad():
            self.conv.weight.zero_()
            self.conv.bias.zero_()
            for i, pos_list in enumerate(parsed):
                length_i = len(pos_list)
                for j, allowed_bases in enumerate(pos_list):
                    for base_idx in allowed_bases:
                        self.conv.weight[i, base_idx, j] = 1.0
                self.conv.bias[i] = -(float(length_i) - 1.0)
        self.conv.requires_grad_(False)
        # Expose ReLU as an nn.Module so Tangermeme DeepSHAP attaches its exact rescale rule.
        self.relu = nn.ReLU()

        in_features = 2 * num_motifs + 1
        self.in_features = in_features
        self.linear_skip = nn.Linear(in_features, 1)
        self.mlp = nn.Sequential(
            nn.Linear(in_features, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, 1),
        )
        self.reset_head_parameters()

    def reset_head_parameters(self) -> None:
        """Zero-init linear skip and tiny-normal-init MLP output so step-0 output is ~0."""

        nn.init.zeros_(self.linear_skip.weight)
        nn.init.zeros_(self.linear_skip.bias)
        final_linear = self.mlp[-1]
        assert isinstance(final_linear, nn.Linear)
        nn.init.normal_(final_linear.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(final_linear.bias)

    def scan_features(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute ``(counts_raw, counts_end, log_u3_len)`` from ``(B, >=5, L)`` SALUKI6 input."""

        if x.ndim != 3 or x.shape[1] < 5:
            raise ValueError(
                f"FixedMotifUTR3Branch expects (B, C>=5, L) SALUKI6 tensor, got {tuple(x.shape)}"
            )
        L = x.shape[-1]
        if L < self.kernel_size:
            raise ValueError(
                f"Sequence length {L} is shorter than motif scanner kernel_size {self.kernel_size}"
            )

        pos = torch.arange(L, device=x.device).unsqueeze(0)  # (1, L)
        valid_end = (
            torch.where(x[:, :4, :].sum(dim=1) > 0.5, pos, -1).amax(dim=-1, keepdim=True) + 1
        )
        has_cds = (x[:, 4, :] > 0.5).any(dim=-1, keepdim=True)  # (B, 1)
        cds_end = (
            torch.where(x[:, 4, :] > 0.5, pos, -10).amax(dim=-1, keepdim=True) + 3
        )
        utr3_mask = (has_cds & (pos >= cds_end) & (pos < valid_end)).float()  # (B, L)
        bases_utr3 = x[:, :4, :] * utr3_mask.unsqueeze(1)
        hits = self.relu(self.conv(bases_utr3))  # (B, M, L - K + 1)
        pos_out = pos[:, : hits.shape[-1]]
        valid_hit = (has_cds & (pos_out >= cds_end) & (pos_out < valid_end)).float()
        hits = hits * valid_hit.unsqueeze(1)

        counts_raw = hits.sum(dim=-1)
        dist_to_ends = torch.minimum(
            (pos_out - cds_end).clamp(min=0).float(),
            (valid_end - pos_out).clamp(min=0).float(),
        )
        end_w = (0.15 + 0.85 * torch.exp(-dist_to_ends / self.end_decay_nt)) * valid_hit
        counts_end = (hits * end_w.unsqueeze(1)).sum(dim=-1)
        log_u3_len = torch.log1p(utr3_mask.sum(dim=-1, keepdim=True)) / 8.0
        return counts_raw, counts_end, log_u3_len

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return pooled 3' UTR motif features of shape ``(B, 2M + 1)``."""

        counts_raw, counts_end, log_u3_len = self.scan_features(x)
        return torch.cat([counts_raw, counts_end, log_u3_len], dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return scalar 3' UTR motif branch prediction ``y_motif`` of shape ``(B,)``."""

        feats = self.forward_features(x)
        return (self.linear_skip(feats) + self.mlp(feats)).squeeze(-1)


class SalukiUTR3Motif(nn.Module):
    """Parallel ``SalukiExact`` trunk + frozen 1-motif-per-filter 3'-UTR scanner branch."""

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
        motifs: Sequence[str] | None = None,
        motif_hidden_dim: int = 16,
        motif_dropout: float = 0.2,
        motif_end_decay_nt: float = 500.0,
        motif_lr: float = 5e-4,
        motif_weight_decay: float = 1e-2,
    ) -> None:
        super().__init__()
        if int(seq_depth) < 5:
            raise ValueError(
                f"SalukiUTR3Motif requires SALUKI6-compatible seq_depth >= 5, got {seq_depth}"
            )
        if int(augment_shift) < 0:
            raise ValueError(f"augment_shift must be non-negative, got {augment_shift}")
        if float(motif_lr) <= 0.0:
            raise ValueError(f"motif_lr must be positive, got {motif_lr}")
        if float(motif_weight_decay) < 0.0:
            raise ValueError(f"motif_weight_decay must be non-negative, got {motif_weight_decay}")

        self.seq_depth = int(seq_depth)
        self.augment_shift = int(augment_shift)
        self.motif_lr = float(motif_lr)
        self.motif_weight_decay = float(motif_weight_decay)

        # Shared stochastic right-shift so nucleotides (ch 0..3) and CDS marks (ch 4) shift together.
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
        self.motif_branch = FixedMotifUTR3Branch(
            motifs=motifs,
            hidden_dim=motif_hidden_dim,
            dropout=motif_dropout,
            end_decay_nt=motif_end_decay_nt,
        )

    def _to_bcl(self, x: torch.Tensor) -> torch.Tensor:
        """Convert ``(B, C, L)`` or ``(B, L, C)`` inputs into ``(B, C, L)`` float tensors."""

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
        """Return separate optimizer parameter groups for trunk and motif readout head."""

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
                "lr": float(self.motif_lr),
                "weight_decay": float(self.motif_weight_decay),
            },
        ]

    def forward_branches(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(y_trunk, y_motif)`` on the identically shifted input tensor."""

        shifted = self.shift(self._to_bcl(x))
        return self.trunk(shifted), self.motif_branch(shifted)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return fused scalar predictions ``y_trunk + y_motif`` of shape ``(B,)``."""

        y_trunk, y_motif = self.forward_branches(x)
        return y_trunk + y_motif
