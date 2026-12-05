"""Reference-aware DeepLIFT/SHAP attribution for RNA sequence models.

The workflow in this module deliberately separates reference construction,
reference evaluation, and attribution.  References are deterministic functions
of the original sequence index, which lets the evaluation and attribution
stages regenerate identical tensors without retaining a potentially enormous
``N x R x C x L`` array in memory.
"""

from __future__ import annotations

import contextlib
import copy
import csv
import json
import math
import os
import re
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np
import torch
from tangermeme import __version__ as tangermeme_version
from tangermeme.deep_lift_shap import BilinearOp, deep_lift_shap, integrated_gradients_op
from tangermeme.ersatz import dinucleotide_shuffle, shuffle
from tangermeme.predict import predict as tangermeme_predict

from transcriptml.data.bundle import load_bundle
from transcriptml.data.region_edits import (
    base_channel_indices,
    base_symbols,
    region_bounds,
    resolve_cds_channel,
    valid_length_from_bases,
    write_base_symbols,
)
from transcriptml.data.schemas import SequenceSchema, get_schema
from transcriptml.interpret.backends import (
    TangermemeInput,
    _AnnotatedSequenceModel,
    _EnsembleModule,
    _predictor_module,
)
from transcriptml.interpret.codon_ism import (
    AA_TO_CODONS,
    CODON_TO_AA,
    SENSE_CODONS,
    STOP_CODONS,
    find_cds_codon_starts,
    resolve_analysis_indices,
)
from transcriptml.interpret.predictor import EnsemblePredictor, Predictor
from transcriptml.models.cnn import SmallCNN
from transcriptml.models.legnet import EffBlock, LegNet, ResidualConcat, SELayer
from transcriptml.models.reproduce import SalukiExact
from transcriptml.models.saluki import SalukiLike
from transcriptml.models.saluki_cnn import (
    SalukiCNNHybrid,
    _SalukiFeatureEncoder,
    _SmallCNNFeatureEncoder,
)
from transcriptml.models.saluki_denovo_motif import SalukiDeNovoMotif
from transcriptml.models.universe import ConvolutionUniverse
from transcriptml.progress import ProgressReporter, log_progress


ReferenceStrategy = Literal[
    "full-mono",
    "full-dinuc",
    "5utr-mono",
    "5utr-dinuc",
    "3utr-mono",
    "3utr-dinuc",
    "cds-codon-shuffle",
    "cds-synonymous",
    "cds-unrestricted",
]

REFERENCE_STRATEGIES: tuple[ReferenceStrategy, ...] = (
    "full-mono",
    "full-dinuc",
    "5utr-mono",
    "5utr-dinuc",
    "3utr-mono",
    "3utr-dinuc",
    "cds-codon-shuffle",
    "cds-synonymous",
    "cds-unrestricted",
)
_STRATEGY_CODES = {name: index + 1 for index, name in enumerate(REFERENCE_STRATEGIES)}


@dataclass(frozen=True)
class ReferenceConfig:
    """Configuration for one biologically defined reference distribution."""

    strategy: ReferenceStrategy = "full-mono"
    n_references: int = 20
    seed: int = 123
    preserve_initiation_codon: bool = True
    preserve_terminal_stop_codon: bool = True
    include_stop_codons: bool = False
    cds_channel: str | int | None = None

    def normalized(self) -> "ReferenceConfig":
        strategy = str(self.strategy).strip().lower().replace("_", "-")
        if strategy not in REFERENCE_STRATEGIES:
            raise ValueError(
                f"strategy must be one of {', '.join(REFERENCE_STRATEGIES)}; got {self.strategy!r}"
            )
        if int(self.n_references) <= 0:
            raise ValueError("n_references must be positive")
        if int(self.seed) < 0:
            raise ValueError("seed must be non-negative")
        return ReferenceConfig(
            strategy=strategy,  # type: ignore[arg-type]
            n_references=int(self.n_references),
            seed=int(self.seed),
            preserve_initiation_codon=bool(self.preserve_initiation_codon),
            preserve_terminal_stop_codon=bool(self.preserve_terminal_stop_codon),
            include_stop_codons=bool(self.include_stop_codons),
            cds_channel=self.cds_channel,
        )

    def to_dict(self) -> dict[str, object]:
        return asdict(self.normalized())


@dataclass(frozen=True)
class GeneratedReferences:
    """References and eligibility information for one input sequence."""

    references: np.ndarray | None
    eligible: bool
    reason: str | None
    valid_length: int
    mutable_start: int | None = None
    mutable_end: int | None = None


def _decode_codon(
    x: np.ndarray,
    start: int,
    *,
    base_channels: np.ndarray,
    base_letters: Sequence[str],
) -> str | None:
    symbols = base_symbols(x, int(start), int(start) + 3, base_channels)
    if symbols.shape != (3,) or np.any(symbols < 0):
        return None
    return "".join(base_letters[int(offset)] for offset in symbols)


def _write_codon(
    x: np.ndarray,
    start: int,
    codon: str,
    *,
    base_channels: np.ndarray,
    base_letters: Sequence[str],
) -> None:
    offsets = {base: index for index, base in enumerate(base_letters)}
    try:
        symbols = np.asarray([offsets[base] for base in codon], dtype=np.int16)
    except KeyError as exc:  # pragma: no cover - constants are validated by construction.
        raise ValueError(f"Invalid codon {codon!r}") from exc
    write_base_symbols(x, int(start), int(start) + 3, symbols, base_channels)


class ReferenceGenerator:
    """Generate deterministic full-shape references one sequence at a time."""

    def __init__(
        self,
        config: ReferenceConfig | None = None,
        *,
        schema: str | SequenceSchema = "saluki6",
    ) -> None:
        self.config = (config or ReferenceConfig()).normalized()
        self.schema = get_schema(schema)
        self.base_channels = base_channel_indices(self.schema)
        self.base_letters = tuple(
            name.upper().replace("T", "U") for name in self.schema.base_channels
        )
        if tuple(self.base_channels.tolist()) != (0, 1, 2, 3):
            raise ValueError("DeepSHAP currently requires A/C/G/U to be the first four channels")
        if self.config.strategy not in {"full-mono", "full-dinuc"}:
            try:
                resolve_cds_channel(self.schema, self.config.cds_channel)
            except ValueError as exc:
                raise ValueError(
                    f"Reference strategy {self.config.strategy!r} requires a CDS annotation channel"
                ) from exc

    def _seed(self, sequence_index: int, reference_index: int) -> int:
        state = np.random.SeedSequence(
            [
                int(self.config.seed),
                int(sequence_index),
                int(_STRATEGY_CODES[self.config.strategy]),
                int(reference_index),
            ]
        ).generate_state(1, dtype=np.uint32)
        return int(state[0])

    def _cds(self, x: np.ndarray, valid_length: int):
        return find_cds_codon_starts(
            x,
            self.schema,
            valid_length=valid_length,
            cds_channel=self.config.cds_channel,
        )

    def _mutable_codon_starts(self, x: np.ndarray, cds) -> tuple[np.ndarray, set[int]]:
        starts = np.asarray(cds.starts, dtype=np.int64)
        starts = starts[(starts >= int(cds.cds_start)) & (starts + 2 <= int(cds.cds_end))]
        protected: set[int] = set()
        if starts.size and self.config.preserve_initiation_codon:
            protected.add(int(starts[0]))
        if starts.size and self.config.preserve_terminal_stop_codon:
            terminal = int(starts[-1])
            codon = _decode_codon(
                x,
                terminal,
                base_channels=self.base_channels,
                base_letters=self.base_letters,
            )
            if codon in STOP_CODONS:
                protected.add(terminal)
        return starts, protected

    def _shuffle_reference(
        self,
        x: np.ndarray,
        *,
        start: int,
        end: int,
        sequence_index: int,
        reference_index: int,
        dinucleotide: bool,
    ) -> np.ndarray:
        bases = torch.as_tensor(np.array(x[:4], copy=True)).unsqueeze(0)
        seed = self._seed(sequence_index, reference_index)
        if dinucleotide:
            shuffled = dinucleotide_shuffle(
                bases,
                start=int(start),
                end=int(end),
                n=1,
                random_state=seed,
                allow_N=True,
            )
        else:
            shuffled = shuffle(
                bases,
                start=int(start),
                end=int(end),
                n=1,
                random_state=seed,
            )
        out = np.array(x, copy=True)
        out[:4] = shuffled[0, 0].detach().cpu().numpy()
        return out

    def _codon_reference(
        self,
        x: np.ndarray,
        *,
        cds,
        sequence_index: int,
        reference_index: int,
    ) -> np.ndarray:
        out = np.array(x, copy=True)
        starts, protected = self._mutable_codon_starts(x, cds)
        editable = np.asarray([start for start in starts.tolist() if int(start) not in protected])
        rng = np.random.default_rng(self._seed(sequence_index, reference_index))
        strategy = self.config.strategy

        if strategy == "cds-codon-shuffle":
            codons = [
                np.array(base_symbols(x, int(start), int(start) + 3, self.base_channels), copy=True)
                for start in editable.tolist()
            ]
            if len(codons) > 1:
                codons = [codons[index] for index in rng.permutation(len(codons)).tolist()]
            for start, symbols in zip(editable.tolist(), codons, strict=True):
                write_base_symbols(out, int(start), int(start) + 3, symbols, self.base_channels)
            return out

        for start in editable.tolist():
            reference = _decode_codon(
                x,
                int(start),
                base_channels=self.base_channels,
                base_letters=self.base_letters,
            )
            if reference is None:
                continue
            if strategy == "cds-synonymous":
                amino_acid = CODON_TO_AA.get(reference)
                if amino_acid is None or (
                    amino_acid == "Stop" and not self.config.include_stop_codons
                ):
                    continue
                candidates = tuple(
                    codon for codon in AA_TO_CODONS[amino_acid] if codon != reference
                )
            else:
                pool = tuple(CODON_TO_AA) if self.config.include_stop_codons else SENSE_CODONS
                candidates = tuple(codon for codon in pool if codon != reference)
            if not candidates:
                continue
            alternate = candidates[int(rng.integers(0, len(candidates)))]
            _write_codon(
                out,
                int(start),
                alternate,
                base_channels=self.base_channels,
                base_letters=self.base_letters,
            )
        return out

    def generate(self, x: np.ndarray | torch.Tensor, *, sequence_index: int) -> GeneratedReferences:
        """Generate all configured references for one original input."""

        seq = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        if seq.ndim != 2 or seq.shape[0] != self.schema.n_channels:
            raise ValueError(
                f"Expected one sequence with shape ({self.schema.n_channels}, L), got {seq.shape}"
            )
        valid_length = valid_length_from_bases(seq, self.base_channels)
        if valid_length <= 0:
            return GeneratedReferences(None, False, "empty_sequence", valid_length)

        strategy = self.config.strategy
        start, end = 0, valid_length
        cds = None
        if (
            strategy.startswith("5utr-")
            or strategy.startswith("3utr-")
            or strategy.startswith("cds-")
        ):
            cds = self._cds(seq, valid_length)
            if int(cds.cds_length) < 3 or np.asarray(cds.starts).size == 0:
                return GeneratedReferences(None, False, "missing_cds", valid_length)
        if strategy.startswith("5utr-"):
            bounds = region_bounds("5utr", valid_length=valid_length, cds=cds)
            assert bounds is not None
            start, end = bounds
        elif strategy.startswith("3utr-"):
            bounds = region_bounds("3utr", valid_length=valid_length, cds=cds)
            assert bounds is not None
            start, end = bounds
        elif strategy.startswith("cds-"):
            bounds = region_bounds("cds", valid_length=valid_length, cds=cds)
            assert bounds is not None
            start, end = bounds
        if end <= start:
            reason = "empty_5utr" if strategy.startswith("5utr-") else "empty_3utr"
            return GeneratedReferences(None, False, reason, valid_length, start, end)

        refs: list[np.ndarray] = []
        for reference_index in range(self.config.n_references):
            if strategy.endswith("-mono") or strategy.endswith("-dinuc"):
                refs.append(
                    self._shuffle_reference(
                        seq,
                        start=start,
                        end=end,
                        sequence_index=sequence_index,
                        reference_index=reference_index,
                        dinucleotide=strategy.endswith("-dinuc"),
                    )
                )
            else:
                assert cds is not None
                refs.append(
                    self._codon_reference(
                        seq,
                        cds=cds,
                        sequence_index=sequence_index,
                        reference_index=reference_index,
                    )
                )
        return GeneratedReferences(
            np.stack(refs, axis=0),
            True,
            None,
            valid_length,
            int(start),
            int(end),
        )


@dataclass
class ReferenceDiagnostic:
    """Sequence-level reference prediction and attribution diagnostics."""

    sequence_index: int
    sequence_id: str
    strategy: str
    eligible: bool
    eligibility_reason: str | None
    n_references: int
    original_prediction: float
    reference_prediction_mean: float | None = None
    reference_prediction_sd: float | None = None
    reference_prediction_min: float | None = None
    reference_prediction_max: float | None = None
    mean_reference_minus_original: float | None = None
    mean_absolute_prediction_difference: float | None = None
    fraction_above: float | None = None
    fraction_below: float | None = None
    fraction_near_zero: float | None = None
    maximum_directional_consistency: float | None = None
    effect_size_pass: bool | None = None
    confidence_classification: str = "ineligible"
    valid_length: int = 0
    attribution_sum: float | None = None
    expected_prediction_delta: float | None = None
    convergence_absolute_error: float | None = None
    convergence_relative_error: float | None = None
    convergence_pass: bool | None = None
    convergence_pairwise_warning: bool | None = None
    convergence_warning_count: int | None = None
    convergence_warnings: str | None = None
    ig_points_used: int | None = None


@dataclass
class ReferenceEvaluation:
    """Output of the reference-evaluation stage."""

    sequence_indices: np.ndarray
    diagnostics: list[ReferenceDiagnostic]
    original_predictions: np.ndarray
    high_confidence_indices: np.ndarray
    low_confidence_indices: np.ndarray
    ineligible_indices: np.ndarray
    confidence_threshold: float
    minimum_effect_size: float | None
    zero_atol: float

    @property
    def diagnostic_by_index(self) -> dict[int, ReferenceDiagnostic]:
        return {row.sequence_index: row for row in self.diagnostics}


@contextlib.contextmanager
def _ieee_fp32_precision():
    """Temporarily disable CUDA TensorFloat-32 so linear layers satisfy DeepLIFT conservation."""

    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32


def _predict_values(
    predictor: Predictor | EnsemblePredictor | Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    *,
    batch_size: int | None,
) -> np.ndarray:
    with _ieee_fp32_precision():
        if hasattr(predictor, "predict"):
            try:
                values = predictor.predict(X, batch_size=batch_size)  # type: ignore[attr-defined]
            except TypeError:
                values = predictor.predict(X)  # type: ignore[attr-defined]
        else:
            values = predictor(X)
    return np.asarray(values, dtype=np.float32).reshape(-1)


def _predict_selected(
    predictor: Predictor | EnsemblePredictor | Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    indices: np.ndarray,
    *,
    batch_size: int | None,
) -> np.ndarray:
    """Predict selected rows without materializing a large fancy-indexed copy."""

    if len(indices) == 0:
        return np.empty(0, dtype=np.float32)
    chunk_size = int(batch_size or 128)
    if chunk_size <= 0:
        raise ValueError("batch_size must be positive")
    outputs: list[np.ndarray] = []
    for start in range(0, len(indices), chunk_size):
        chunk = indices[start : start + chunk_size]
        values = _predict_values(predictor, X[chunk], batch_size=batch_size)
        if len(values) != len(chunk):
            raise ValueError(
                "Predictor returned a different number of predictions than input sequences"
            )
        outputs.append(values)
    return np.concatenate(outputs).astype(np.float32, copy=False)


class _ReferencePredictionWriter:
    _FIELDS = (
        "sequence_index",
        "sequence_id",
        "strategy",
        "reference_index",
        "prediction",
        "difference_from_original",
        "direction",
    )

    def __init__(self, path: str | Path | None, fmt: str) -> None:
        self.path = None if path is None else Path(path)
        self.format = str(fmt).lower()
        self.handle = None
        self.writer = None
        self.parquet_writer = None
        self.pa = None
        self.parquet_schema = None
        if self.format == "none":
            return
        if self.path is None:
            raise ValueError(
                "reference prediction output path is required when format is not 'none'"
            )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.format == "csv":
            self.handle = self.path.open("w", newline="", encoding="utf-8")
            self.writer = csv.DictWriter(self.handle, fieldnames=self._FIELDS)
            self.writer.writeheader()
        elif self.format == "parquet":
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq
            except ImportError as exc:
                raise ImportError(
                    "Parquet reference predictions require: pip install 'TranscriptML[arrow]'"
                ) from exc
            self.pa = pa
            schema = pa.schema(
                [
                    ("sequence_index", pa.int64()),
                    ("sequence_id", pa.string()),
                    ("strategy", pa.string()),
                    ("reference_index", pa.int64()),
                    ("prediction", pa.float32()),
                    ("difference_from_original", pa.float32()),
                    ("direction", pa.string()),
                ]
            )
            self.parquet_schema = schema
            self.parquet_writer = pq.ParquetWriter(self.path, schema)
        else:
            raise ValueError("reference_predictions_format must be one of: none, csv, parquet")

    def write(self, rows: list[dict[str, object]]) -> None:
        if not rows or self.format == "none":
            return
        if self.writer is not None:
            self.writer.writerows(rows)
        else:
            assert (
                self.pa is not None
                and self.parquet_writer is not None
                and self.parquet_schema is not None
            )
            self.parquet_writer.write_table(
                self.pa.Table.from_pylist(rows, schema=self.parquet_schema)
            )

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()
        if self.parquet_writer is not None:
            self.parquet_writer.close()


def evaluate_references(
    X: np.ndarray | torch.Tensor,
    predictor: Predictor | EnsemblePredictor | Callable[[np.ndarray], np.ndarray],
    reference_generator: ReferenceGenerator,
    *,
    sequence_ids: Sequence[str] | None = None,
    sequence_indices: Sequence[int] | None = None,
    batch_size: int | None = None,
    confidence_threshold: float = 0.95,
    minimum_effect_size: float | None = None,
    zero_atol: float = 1e-6,
    reference_predictions_path: str | Path | None = None,
    reference_predictions_format: Literal["none", "csv", "parquet"] = "none",
    progress: bool = True,
) -> ReferenceEvaluation:
    """Predict all references and classify each eligible original sequence.

    Args:
        progress: Whether to emit throttled progress messages to stderr.
    """

    arr = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
    if arr.ndim != 3:
        raise ValueError(f"Expected X with shape (N, C, L), got {arr.shape}")
    if not 0.0 <= float(confidence_threshold) <= 1.0:
        raise ValueError("confidence_threshold must be in [0, 1]")
    if minimum_effect_size is not None and (
        not math.isfinite(float(minimum_effect_size)) or float(minimum_effect_size) < 0
    ):
        raise ValueError("minimum_effect_size must be finite and non-negative")
    if not math.isfinite(float(zero_atol)) or float(zero_atol) < 0:
        raise ValueError("zero_atol must be finite and non-negative")
    indices = (
        np.arange(arr.shape[0], dtype=np.int64)
        if sequence_indices is None
        else np.asarray(sequence_indices, dtype=np.int64)
    )
    if np.any(indices < 0) or np.any(indices >= arr.shape[0]):
        raise ValueError("sequence_indices contains indices outside X")
    ids = [str(i) for i in range(arr.shape[0])] if sequence_ids is None else list(sequence_ids)
    if len(ids) != arr.shape[0]:
        raise ValueError("sequence_ids length must match X.shape[0]")

    log_progress(
        f"deep-shap: predicting original outputs for {len(indices)} sequences",
        enabled=progress,
    )
    originals = _predict_selected(
        predictor,
        arr,
        indices,
        batch_size=batch_size,
    )
    writer = _ReferencePredictionWriter(reference_predictions_path, reference_predictions_format)
    diagnostics: list[ReferenceDiagnostic] = []
    high: list[int] = []
    low: list[int] = []
    ineligible: list[int] = []
    reporter = ProgressReporter(
        "deep-shap: reference evaluation",
        total=len(indices),
        unit="sequences",
        enabled=progress,
    )
    try:
        for local_index, sequence_index_value in enumerate(indices.tolist()):
            sequence_index = int(sequence_index_value)
            original = float(originals[local_index])
            generated = reference_generator.generate(
                arr[sequence_index], sequence_index=sequence_index
            )
            row = ReferenceDiagnostic(
                sequence_index=sequence_index,
                sequence_id=ids[sequence_index],
                strategy=reference_generator.config.strategy,
                eligible=generated.eligible,
                eligibility_reason=generated.reason,
                n_references=(
                    reference_generator.config.n_references if generated.eligible else 0
                ),
                original_prediction=original,
                valid_length=generated.valid_length,
            )
            if not generated.eligible:
                diagnostics.append(row)
                ineligible.append(sequence_index)
                reporter.update(
                    extra=f"high={len(high)}, low={len(low)}, ineligible={len(ineligible)}"
                )
                continue

            assert generated.references is not None
            ref_predictions = _predict_values(
                predictor,
                generated.references,
                batch_size=batch_size,
            ).astype(np.float64)
            if len(ref_predictions) != reference_generator.config.n_references:
                raise ValueError(
                    "Predictor returned a different number of predictions than references"
                )
            differences = ref_predictions - original
            above = differences > float(zero_atol)
            below = differences < -float(zero_atol)
            near = ~(above | below)
            fraction_above = float(np.mean(above))
            fraction_below = float(np.mean(below))
            consistency = max(fraction_above, fraction_below)
            mean_absolute = float(np.mean(np.abs(differences)))
            effect_pass = (
                minimum_effect_size is None or mean_absolute >= float(minimum_effect_size)
            )
            classification = (
                "high_confidence"
                if consistency >= float(confidence_threshold) and effect_pass
                else "low_confidence"
            )
            row.reference_prediction_mean = float(np.mean(ref_predictions))
            row.reference_prediction_sd = float(np.std(ref_predictions, ddof=0))
            row.reference_prediction_min = float(np.min(ref_predictions))
            row.reference_prediction_max = float(np.max(ref_predictions))
            row.mean_reference_minus_original = float(np.mean(differences))
            row.mean_absolute_prediction_difference = mean_absolute
            row.fraction_above = fraction_above
            row.fraction_below = fraction_below
            row.fraction_near_zero = float(np.mean(near))
            row.maximum_directional_consistency = consistency
            row.effect_size_pass = effect_pass
            row.confidence_classification = classification
            diagnostics.append(row)
            (high if classification == "high_confidence" else low).append(sequence_index)

            prediction_rows = []
            for reference_index, (prediction, difference) in enumerate(
                zip(ref_predictions.tolist(), differences.tolist(), strict=True)
            ):
                direction = (
                    "above"
                    if difference > float(zero_atol)
                    else "below" if difference < -float(zero_atol) else "near_zero"
                )
                prediction_rows.append(
                    {
                        "sequence_index": sequence_index,
                        "sequence_id": ids[sequence_index],
                        "strategy": reference_generator.config.strategy,
                        "reference_index": reference_index,
                        "prediction": np.float32(prediction),
                        "difference_from_original": np.float32(difference),
                        "direction": direction,
                    }
                )
            writer.write(prediction_rows)
            reporter.update(
                extra=f"high={len(high)}, low={len(low)}, ineligible={len(ineligible)}"
            )
    finally:
        writer.close()

    reporter.close(
        extra=f"high={len(high)}, low={len(low)}, ineligible={len(ineligible)}"
    )

    return ReferenceEvaluation(
        sequence_indices=indices,
        diagnostics=diagnostics,
        original_predictions=originals.astype(np.float32, copy=False),
        high_confidence_indices=np.asarray(high, dtype=np.int64),
        low_confidence_indices=np.asarray(low, dtype=np.int64),
        ineligible_indices=np.asarray(ineligible, dtype=np.int64),
        confidence_threshold=float(confidence_threshold),
        minimum_effect_size=(None if minimum_effect_size is None else float(minimum_effect_size)),
        zero_atol=float(zero_atol),
    )


class _Output2D(torch.nn.Module):
    """Normalize a tensor model output to Tangermeme's two-dimensional form."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        output = self.model(X)
        if isinstance(output, (tuple, list)):
            output = output[0]
        if not isinstance(output, torch.Tensor):
            raise TypeError("DeepSHAP requires a tensor model output")
        if output.ndim == 1:
            return output.unsqueeze(1)
        if output.ndim == 2:
            return output
        trailing = int(np.prod(output.shape[2:]))
        if trailing == 1:
            return output.reshape(output.shape[0], output.shape[1])
        raise ValueError(
            "DeepSHAP requires one scalar per target and example; "
            f"model returned {tuple(output.shape)}"
        )


class _RecurrentSummary(torch.nn.Module):
    """Expose a recurrent layer plus its model-specific summary as one tensor op."""

    def __init__(
        self,
        recurrent: torch.nn.Module,
        *,
        summary: str,
        layers: int = 1,
        bidirectional: bool = False,
        recurrent_type: str = "gru",
    ) -> None:
        super().__init__()
        self.recurrent = recurrent
        self.summary = summary
        self.layers = int(layers)
        self.bidirectional = bool(bidirectional)
        self.recurrent_type = recurrent_type

    def _forward_recurrent(
        self, X: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | tuple[torch.Tensor, torch.Tensor]]:
        """Run an eval-mode recurrent layer with a CUDA-backward-safe forward.

        cuDNN only creates the reserve space needed by RNN backward when its
        forward receives ``training=True``. Tangermeme intentionally puts the
        complete attribution model in evaluation mode, so an otherwise valid
        Saluki GRU backward fails on CUDA. A training-mode forward is
        numerically equivalent when recurrent dropout is inactive. For a
        multi-layer recurrent module with non-zero dropout, use PyTorch's
        deterministic non-cuDNN implementation instead of activating dropout.
        """

        needs_cudnn_reserve = (
            X.is_cuda
            and torch.is_grad_enabled()
            and X.requires_grad
            and torch.backends.cudnn.enabled
            and not self.recurrent.training
        )
        if not needs_cudnn_reserve:
            return self.recurrent(X)

        recurrent_dropout = float(getattr(self.recurrent, "dropout", 0.0))
        recurrent_layers = int(getattr(self.recurrent, "num_layers", 1))
        if recurrent_layers > 1 and recurrent_dropout > 0.0:
            with torch.backends.cudnn.flags(enabled=False):
                return self.recurrent(X)

        was_training = self.recurrent.training
        self.recurrent.train(True)
        try:
            return self.recurrent(X)
        finally:
            self.recurrent.training = was_training

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        output, state = self._forward_recurrent(X)
        if self.summary == "sequence":
            return output.transpose(1, 2)
        if self.summary == "output-last":
            return output[:, -1, :]
        if self.summary == "mean":
            return output.mean(dim=1)
        if self.summary == "max":
            return output.amax(dim=1)
        hidden = state[0] if self.recurrent_type == "lstm" else state
        directions = 2 if self.bidirectional else 1
        hidden = hidden.view(self.layers, directions, hidden.shape[1], hidden.shape[2])
        final = hidden[-1]
        return final[0] if directions == 1 else torch.cat((final[0], final[1]), dim=1)


class _AdaptiveMaxPool1d(torch.nn.Module):
    """Hookable adaptive max pooling with a matching exact DeepLIFT rule."""

    def __init__(self, output_size: int) -> None:
        super().__init__()
        self.output_size = int(output_size)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.adaptive_max_pool1d(X.contiguous(), self.output_size)


def _adaptive_max_pool_rescale(
    module: _AdaptiveMaxPool1d,
    grad_input: tuple[torch.Tensor, ...],
    grad_output: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor]:
    """Apply the DeepLIFT rescale rule to adaptive one-dimensional max pooling.

    Tangermeme supplies the observed and reference activations concatenated on
    the batch axis. Each pooled output change is routed through its winning
    input position. ``scatter_add_`` is required because adaptive windows can
    overlap, allowing one input position to win more than one output window.
    """

    with torch.no_grad():
        inputs = module.input
        outputs = module.output
        delta_input = torch.sub(*inputs.chunk(2))
        output, output_reference = outputs.chunk(2)
        joint_maximum = torch.maximum(output, output_reference)
        delta_output = torch.cat(
            (joint_maximum - output_reference, output - joint_maximum), dim=0
        )
        _, indices = torch.nn.functional.adaptive_max_pool1d(
            inputs, module.output_size, return_indices=True
        )
        routed = torch.zeros_like(inputs)
        routed.scatter_add_(-1, indices, grad_output[0] * delta_output)
        routed_input, routed_reference = routed.chunk(2)
        routed_delta = routed_input + routed_reference

    zero_delta = delta_input == 0
    denominator = delta_input.masked_fill(zero_delta, 1)
    ordinary_gradient = grad_input[0].chunk(2)[0]
    multiplier = torch.where(
        zero_delta,
        ordinary_gradient,
        routed_delta / denominator,
    )
    return (torch.cat((multiplier, multiplier), dim=0),)


# Tangermeme defaults custom rules to reading both tensors. Keep this explicit
# because the rescale rule depends on both cached values.
_adaptive_max_pool_rescale._reads = ("input", "output")  # type: ignore[attr-defined]


class _AdaptiveGlobalPool(torch.nn.Module):
    """Prediction-equivalent adaptive average/max feature pooling."""

    def __init__(self, mode: str, output_size: int) -> None:
        super().__init__()
        if mode not in {"avg", "max", "avgmax", "maxavg"}:
            raise ValueError(f"Unsupported adaptive global pooling mode {mode!r}")
        if int(output_size) < 1:
            raise ValueError("output_size must be at least 1")
        self.mode = mode
        self.output_size = int(output_size)
        self.max_pool = (
            _AdaptiveMaxPool1d(self.output_size)
            if mode in {"max", "avgmax", "maxavg"}
            else None
        )

    @staticmethod
    def _avg_pool(X: torch.Tensor, output_size: int) -> torch.Tensor:
        if output_size == 1:
            return X.mean(dim=-1, keepdim=True)
        length = X.shape[-1]
        if length % output_size == 0:
            return X.unflatten(-1, (output_size, length // output_size)).mean(dim=-1)
        return torch.nn.functional.adaptive_avg_pool1d(X.contiguous(), output_size)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = X.contiguous()
        features: list[torch.Tensor] = []
        if self.mode == "maxavg":
            assert self.max_pool is not None
            return torch.cat(
                (
                    self.max_pool(X).flatten(1),
                    self._avg_pool(X, self.output_size).flatten(1),
                ),
                dim=1,
            )
        if self.mode in {"avg", "avgmax"}:
            features.append(self._avg_pool(X, self.output_size).flatten(1))
        if self.max_pool is not None:
            features.append(self.max_pool(X).flatten(1))
        return torch.cat(features, dim=1)


class _SmallCNNAttributionModel(torch.nn.Module):
    """Checkpoint-preserving SmallCNN with hookable global pooling."""

    def __init__(self, source: SmallCNN) -> None:
        super().__init__()
        self.encoder = source.encoder
        self.pool = _AdaptiveGlobalPool("maxavg", 1)
        self.head = source.head

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.encoder(X.float()))).squeeze(-1)


class _SalukiLikeAttributionModel(torch.nn.Module):
    def __init__(self, source: SalukiLike) -> None:
        super().__init__()
        self.encoder = source.encoder
        self.recurrent = _RecurrentSummary(
            source.gru,
            summary="state-last",
            layers=source.gru.num_layers,
            bidirectional=source.gru.bidirectional,
        )
        self.head = source.head

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(X.float()).transpose(1, 2)
        return self.head(self.recurrent(hidden)).squeeze(-1)


class _SalukiExactAttributionModel(torch.nn.Module):
    def __init__(self, source: SalukiExact) -> None:
        super().__init__()
        self.source = source
        self.recurrent = _RecurrentSummary(source.gru, summary="output-last")
        # SalukiExact uses functional torch.relu calls in its prediction head.
        # Expose equivalent modules so Tangermeme can attach its DeepLIFT
        # rescale rule instead of silently treating those nonlinearities as
        # linear operations.
        self.head_act1 = torch.nn.ReLU()
        self.head_act2 = torch.nn.ReLU()

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        source = self.source
        z = source.shift(source._to_bcl(X))
        z = source.conv0(z)
        if getattr(source, "use_optimal_backbone", False):
            z = source.stem_act(source.stem_ln(z))
            for block in source.blocks:
                z = block["conv"](z)
                z = block["pool"](z)
                z = block["ln"](z)
                z = block["act"](z)
                z = block["drop"](z)
            z = z.transpose(1, 2)
        else:
            for block in source.blocks:
                z = block["ln"](z)
                z = block["act"](z)
                z = block["conv"](z)
                z = block["drop"](z)
                z = block["pool"](z)
            z = source.pre_rnn_act(source.pre_rnn_ln(z)).transpose(1, 2)
        z = self.recurrent(torch.flip(z, dims=[1]))
        if getattr(source, "use_optimal_head", False):
            z = source.drop1(source.bn2(self.head_act1(source.fc1(z))))
            return source.fc2(z).squeeze(-1)
        z = source.fc1(self.head_act1(source.bn1(z)))
        z = source.drop1(z)
        return source.fc2(self.head_act2(source.bn2(z))).squeeze(-1)


class _SalukiFeatureAttributionModel(torch.nn.Module):
    def __init__(self, source: _SalukiFeatureEncoder) -> None:
        super().__init__()
        self.source = source
        self.recurrent = _RecurrentSummary(source.gru, summary="output-last")

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        source = self.source
        z = source.conv0(X)
        for block in source.blocks:
            z = block["ln"](z)
            z = block["act"](z)
            z = block["conv"](z)
            z = block["drop"](z)
            z = block["pool"](z)
        z = source.pre_rnn_act(source.pre_rnn_ln(z)).transpose(1, 2)
        return self.recurrent(torch.flip(z, dims=[1]))


class _SmallCNNFeatureAttributionModel(torch.nn.Module):
    def __init__(self, source: _SmallCNNFeatureEncoder) -> None:
        super().__init__()
        self.encoder = source.encoder
        self.pool = _AdaptiveGlobalPool("maxavg", 1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.pool(self.encoder(X.float()))


class _SalukiCNNHybridAttributionModel(torch.nn.Module):
    def __init__(self, source: SalukiCNNHybrid) -> None:
        super().__init__()
        self.source = source
        self.saluki_encoder = _SalukiFeatureAttributionModel(source.saluki_encoder)
        self.cnn_encoder = _SmallCNNFeatureAttributionModel(source.cnn_encoder)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        source = self.source
        shared = source.shift(source._to_bcl(X))
        saluki = source.saluki_projection(self.saluki_encoder(shared))
        cnn = source.cnn_projection(self.cnn_encoder(shared))
        prediction = source.head(torch.cat((saluki, cnn), dim=1))
        return prediction[:, 0] if source.output_dim == 1 else prediction


class _SELayerAttribution(torch.nn.Module):
    """Checkpoint-preserving squeeze-excitation block using an exact bilinear product rule."""

    def __init__(self, source: SELayer) -> None:
        super().__init__()
        self.fc = source.fc
        self.multiply = BilinearOp("...,...->...")

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        batch, channels, _ = X.size()
        weights = self.fc(X.mean(dim=2)).view(batch, channels, 1)
        return self.multiply(X, weights)


def _replace_se_layers(module: torch.nn.Module) -> torch.nn.Module:
    if isinstance(module, SELayer):
        return _SELayerAttribution(module)
    if isinstance(module, ResidualConcat):
        return ResidualConcat(_replace_se_layers(module.fn))
    if isinstance(module, EffBlock):
        adapted = copy.copy(module)
        adapted._modules = module._modules.copy()
        adapted.block = torch.nn.Sequential(
            *(_replace_se_layers(child) for child in module.block)
        )
        return adapted
    if isinstance(module, torch.nn.Sequential):
        return torch.nn.Sequential(*(_replace_se_layers(child) for child in module))
    return module


class _LegNetAttributionModel(torch.nn.Module):
    """Checkpoint-preserving LegNet with exact bilinear squeeze-excitation attribution."""

    def __init__(self, source: LegNet) -> None:
        super().__init__()
        self.stem = source.stem
        self.main = _replace_se_layers(source.main)
        self.mapper = source.mapper
        self.head = source.head

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        z = self.stem(X.float())
        z = self.main(z)
        z = self.mapper(z)
        z = torch.nn.functional.adaptive_avg_pool1d(z, 1).squeeze(-1)
        return self.head(z).squeeze(-1)


class _ConvolutionUniverseAttributionModel(torch.nn.Module):
    def __init__(self, source: ConvolutionUniverse) -> None:
        super().__init__()
        self.source = source
        self.pool = (
            _AdaptiveGlobalPool(source.global_pool, source.global_pool_size)
            if source.rnn is None
            else None
        )
        recurrent_summary = (
            "sequence" if source.rnn_summary == "max" else source.rnn_summary
        )
        self.recurrent = (
            _RecurrentSummary(
                source.rnn,
                summary=recurrent_summary,
                layers=source.rnn_layers,
                bidirectional=source.rnn_bidirectional,
                recurrent_type=source.rnn_type,
            )
            if source.rnn is not None
            else None
        )
        self.recurrent_pool = (
            _AdaptiveMaxPool1d(1)
            if source.rnn is not None and source.rnn_summary == "max"
            else None
        )

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        source = self.source
        z = source.shift(source._to_bcl(X))
        source.output_length(z.shape[-1])
        z = source.tower(z)
        z = source.pre_rnn_activation(source.pre_rnn_norm(z))
        if self.recurrent is None:
            assert self.pool is not None
            prediction = source.head(self.pool(z))
            return prediction[:, 0] if source.output_dim == 1 else prediction
        z = z.transpose(1, 2)
        if source.rnn_reverse:
            z = torch.flip(z, dims=[1])
        summary = self.recurrent(z)
        if self.recurrent_pool is not None:
            summary = self.recurrent_pool(summary).squeeze(-1)
        prediction = source.head(summary)
        return prediction[:, 0] if source.output_dim == 1 else prediction


class _SqueezedAdaptiveMaxPool1d(torch.nn.Module):
    """Prediction-preserving global max pool backed by ``_AdaptiveMaxPool1d(1)``."""

    def __init__(self) -> None:
        super().__init__()
        self.pool = _AdaptiveMaxPool1d(1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.pool(X).squeeze(-1)


class _SalukiDeNovoMotifAttributionModel(torch.nn.Module):
    """Checkpoint-preserving DeepSHAP adapter for ``SalukiDeNovoMotif``."""

    def __init__(self, source: SalukiDeNovoMotif) -> None:
        super().__init__()
        self.source = source
        self.needs_spatial = source.motif_branch.gate_mode == "cross_trunk"
        self.recurrent = _RecurrentSummary(
            source.trunk.gru,
            summary="sequence" if self.needs_spatial else "output-last",
        )
        self.head_act1 = torch.nn.ReLU()
        self.head_act2 = torch.nn.ReLU()

        branch = copy.copy(source.motif_branch)
        branch._modules = source.motif_branch._modules.copy()
        branch.max_pool = _SqueezedAdaptiveMaxPool1d()
        branch.mask_product = BilinearOp("...,...->...")
        branch.gate_mask_product = BilinearOp("...,...->...")
        branch.gate_apply_product = BilinearOp("...,...->...")
        self.motif_branch = branch

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        source = self.source
        shifted = source.shift(source._to_bcl(X))
        t = source.trunk
        z = t.conv0(shifted)
        if getattr(t, "use_optimal_backbone", False):
            z = t.stem_act(t.stem_ln(z))
            for block in t.blocks:
                z = block["conv"](z)
                z = block["pool"](z)
                z = block["ln"](z)
                z = block["act"](z)
                z = block["drop"](z)
            z_pyr = z
        else:
            for block in t.blocks:
                z = block["ln"](z)
                z = block["act"](z)
                z = block["conv"](z)
                z = block["drop"](z)
                z = block["pool"](z)
            z_pyr = t.pre_rnn_act(t.pre_rnn_ln(z))

        gru_in = torch.flip(z_pyr.transpose(1, 2), dims=[1])
        if self.needs_spatial:
            gru_seq = self.recurrent(gru_in)  # (B, F, L_pyr) in 3' -> 5' order
            gru_last = gru_seq[:, :, -1]
            gru_spatial = torch.flip(gru_seq, dims=[-1])
        else:
            gru_last = self.recurrent(gru_in)
            gru_spatial = None

        if getattr(t, "use_optimal_head", False):
            h = t.drop1(t.bn2(self.head_act1(t.fc1(gru_last))))
            y_trunk = t.fc2(h)
        else:
            h = t.fc1(self.head_act1(t.bn1(gru_last)))
            h = t.drop1(h)
            y_trunk = t.fc2(self.head_act2(t.bn2(h)))
        if source.num_tasks == 1:
            y_trunk = y_trunk.squeeze(-1)

        scale = float(source.branch_scale.item())
        if scale == 0.0:
            return y_trunk
        y_motif = self.motif_branch(
            shifted,
            z_pyr=z_pyr if self.needs_spatial else None,
            gru_spatial=gru_spatial,
        )
        return y_trunk + y_motif * source.branch_scale


def _adapt_attribution_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return a checkpoint-preserving model with hookable coupled operations."""

    if isinstance(model, LegNet):
        return _LegNetAttributionModel(model)
    if isinstance(model, SalukiLike):
        return _SalukiLikeAttributionModel(model)
    if isinstance(model, SalukiExact):
        return _SalukiExactAttributionModel(model)
    if isinstance(model, SalukiCNNHybrid):
        return _SalukiCNNHybridAttributionModel(model)
    if isinstance(model, SalukiDeNovoMotif):
        return _SalukiDeNovoMotifAttributionModel(model)
    if isinstance(model, SmallCNN):
        return _SmallCNNAttributionModel(model)
    if isinstance(model, ConvolutionUniverse):
        return _ConvolutionUniverseAttributionModel(model)
    return model


def _prepare_attribution_input(
    predictor: Predictor | EnsemblePredictor,
    X: np.ndarray | torch.Tensor,
    *,
    batch_size: int | None = None,
) -> TangermemeInput:
    module, device, default_batch_size, differentiable = _predictor_module(predictor)
    if not differentiable:
        raise TypeError("DeepSHAP requires differentiable PyTorch model predictors")
    if isinstance(module, _EnsembleModule):
        if module.reduction != "mean":
            raise ValueError("DeepSHAP supports mean ensembles but not median ensembles")
        module = _EnsembleModule(
            [_adapt_attribution_model(member) for member in module.models],
            "mean",
        )
    else:
        module = _adapt_attribution_model(module)
    module = _Output2D(module).eval()

    values = (
        X.detach().cpu()
        if isinstance(X, torch.Tensor)
        else torch.as_tensor(np.array(np.asarray(X), copy=True))
    )
    if values.ndim != 3 or values.shape[1] < 4:
        raise ValueError(f"Expected X with shape (N, C>=4, L), got {tuple(values.shape)}")
    args: tuple[torch.Tensor, ...] | None = None
    if values.shape[1] > 4:
        args = (values[:, 4:].contiguous(),)
        module = _AnnotatedSequenceModel(module)
    sequences = values[:, :4].contiguous()
    valid_values = torch.logical_or(sequences == 0, sequences == 1)
    column_sums = sequences.sum(dim=1)
    valid_columns = torch.logical_or(column_sums == 0, column_sums == 1)
    if not bool(torch.all(valid_values)) or not bool(torch.all(valid_columns)):
        raise ValueError(
            "DeepSHAP nucleotide channels must be one-hot encoded, with all-zero "
            "columns permitted for padding or unknown bases"
        )
    resolved_batch_size = int(default_batch_size if batch_size is None else batch_size)
    if resolved_batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return TangermemeInput(
        model=module,
        sequences=sequences,
        args=args,
        device=device,
        batch_size=resolved_batch_size,
        differentiable=True,
    )


class _TargetPredictor:
    """Prediction facade using the exact adapted model later attributed."""

    def __init__(
        self,
        predictor: Predictor | EnsemblePredictor,
        *,
        target: int,
        batch_size: int | None,
    ) -> None:
        module, device, default_batch_size, differentiable = _predictor_module(predictor)
        if not differentiable:
            raise TypeError("DeepSHAP requires differentiable PyTorch model predictors")
        if isinstance(module, _EnsembleModule):
            if module.reduction != "mean":
                raise ValueError("DeepSHAP supports mean ensembles but not median ensembles")
            module = _EnsembleModule(
                [_adapt_attribution_model(member) for member in module.models], "mean"
            )
        else:
            module = _adapt_attribution_model(module)
        self.model = _Output2D(module).eval()
        self.device = device
        self.batch_size = int(default_batch_size if batch_size is None else batch_size)
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.target = int(target)

    def predict(self, X: np.ndarray | torch.Tensor, *, batch_size: int | None = None) -> np.ndarray:
        values = (
            X.detach().cpu()
            if isinstance(X, torch.Tensor)
            else torch.as_tensor(np.array(np.asarray(X), copy=True))
        )

        def select_target(output: torch.Tensor) -> torch.Tensor:
            if self.target < 0 or self.target >= output.shape[1]:
                raise ValueError(
                    f"target {self.target} is outside model output with {output.shape[1]} targets"
                )
            return output[:, self.target]

        resolved_batch_size = self.batch_size if batch_size is None else int(batch_size)
        if resolved_batch_size <= 0:
            raise ValueError("batch_size must be positive")
        with _ieee_fp32_precision():
            output = tangermeme_predict(
                self.model,
                values,
                func=select_target,
                batch_size=resolved_batch_size,
                dtype=torch.float32,
                device=self.device,
                verbose=False,
            )
        assert isinstance(output, torch.Tensor)
        return output.numpy().astype(np.float32, copy=False)


@dataclass
class DeepSHAPAttributionResult:
    """Partitioned nucleotide attribution tensors and their evaluation metadata."""

    high_confidence_hypothetical_attributions: np.ndarray
    high_confidence_actual_attributions: np.ndarray
    low_confidence_hypothetical_attributions: np.ndarray
    low_confidence_actual_attributions: np.ndarray
    evaluation: ReferenceEvaluation
    target: int
    ig_points: int
    max_ig_points: int
    convergence_atol: float
    convergence_rtol: float
    unresolved_convergence_indices: np.ndarray = field(
        default_factory=lambda: np.empty(0, dtype=np.int64)
    )


def _allocate_attributions(
    storage_dir: Path | None,
    name: str,
    shape: tuple[int, int, int],
) -> np.ndarray:
    if storage_dir is None or shape[0] == 0:
        return np.empty(shape, dtype=np.float32)
    storage_dir.mkdir(parents=True, exist_ok=True)
    return np.lib.format.open_memmap(
        storage_dir / f".{name}.partial.npy",
        mode="w+",
        dtype=np.float32,
        shape=shape,
    )


_LOCAL_IG_MODULE_TYPES = (_RecurrentSummary, SELayer)


def _uses_local_ig(model: torch.nn.Module) -> bool:
    """Return whether ``model`` contains any submodule attributed via local IG."""

    return any(isinstance(module, _LOCAL_IG_MODULE_TYPES) for module in model.modules())


def _local_ig_operations(model: torch.nn.Module, points: int) -> dict[type, Callable]:
    operations: dict[type, Callable] = {}
    module_types = {type(module) for module in model.modules()}
    if _RecurrentSummary in module_types:
        operations[_RecurrentSummary] = integrated_gradients_op(K=points, name="recurrent")
    if SELayer in module_types:
        operations[SELayer] = integrated_gradients_op(K=points, name="squeeze_excitation")
    if _AdaptiveMaxPool1d in module_types:
        operations[_AdaptiveMaxPool1d] = _adaptive_max_pool_rescale
    return operations


_RELATIVE_CONVERGENCE_WARNING_RE = re.compile(
    r"Convergence deltas are\s+([0-9]+(?:\.[0-9]+)?)%\s+of the output differences"
)


def _is_convergence_warning(message: Warning) -> bool:
    text = str(message)
    return "Convergence deltas" in text or "of the output differences" in text


def _is_actionable_convergence_warning(
    message: Warning,
    *,
    atol: float,
    rtol: float,
    scale: float,
) -> bool:
    text = str(message)
    if not _is_convergence_warning(message):
        return False
    if "of the output differences" in text:
        match = _RELATIVE_CONVERGENCE_WARNING_RE.search(text)
        if match is not None:
            reported_relative = float(match.group(1)) / 100.0
            allowed_relative = float(rtol) + float(atol) / max(float(scale), 1e-12)
            return reported_relative > allowed_relative
    return True


def _is_padding_warning(message: Warning) -> bool:
    text = str(message)
    return "X must be one-hot encoded" in text and "unknown characters" in text


def compute_deep_shap_attributions(
    X: np.ndarray | torch.Tensor,
    predictor: Predictor | EnsemblePredictor,
    reference_generator: ReferenceGenerator,
    evaluation: ReferenceEvaluation,
    *,
    target: int = 0,
    attribution_batch_size: int = 1,
    ig_points: int = 8,
    max_ig_points: int = 32,
    convergence_atol: float = 1e-3,
    convergence_rtol: float = 0.01,
    storage_dir: str | Path | None = None,
    progress: bool = True,
) -> DeepSHAPAttributionResult:
    """Calculate and partition DeepLIFT/SHAP attributions for eligible inputs.

    Args:
        progress: Whether to emit throttled progress messages to stderr.
    """

    arr = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
    if arr.ndim != 3 or arr.shape[1] < 4:
        raise ValueError(f"Expected X with shape (N, C>=4, L), got {arr.shape}")
    if int(ig_points) <= 0 or int(max_ig_points) < int(ig_points):
        raise ValueError("ig_points must be positive and max_ig_points must be >= ig_points")
    if int(attribution_batch_size) <= 0:
        raise ValueError("attribution_batch_size must be positive")
    if float(convergence_atol) < 0 or float(convergence_rtol) < 0:
        raise ValueError("convergence tolerances must be non-negative")

    root = None if storage_dir is None else Path(storage_dir)
    shape_tail = (4, int(arr.shape[-1]))
    high_hyp = _allocate_attributions(
        root,
        "high_confidence_hypothetical_attributions",
        (len(evaluation.high_confidence_indices), *shape_tail),
    )
    high_actual = _allocate_attributions(
        root,
        "high_confidence_actual_attributions",
        (len(evaluation.high_confidence_indices), *shape_tail),
    )
    low_hyp = _allocate_attributions(
        root,
        "low_confidence_hypothetical_attributions",
        (len(evaluation.low_confidence_indices), *shape_tail),
    )
    low_actual = _allocate_attributions(
        root,
        "low_confidence_actual_attributions",
        (len(evaluation.low_confidence_indices), *shape_tail),
    )
    high_positions = {
        int(index): position for position, index in enumerate(evaluation.high_confidence_indices)
    }
    low_positions = {
        int(index): position for position, index in enumerate(evaluation.low_confidence_indices)
    }
    diagnostic_by_index = evaluation.diagnostic_by_index
    unresolved: list[int] = []
    eligible_indices = np.concatenate(
        (evaluation.high_confidence_indices, evaluation.low_confidence_indices)
    )
    reporter = ProgressReporter(
        "deep-shap: attribution",
        total=len(eligible_indices),
        unit="sequences",
        enabled=progress,
    )
    progress_started = time.monotonic()
    processed_high = 0
    processed_low = 0
    retry_count = 0

    for sequence_index_value in eligible_indices:
        sequence_index = int(sequence_index_value)
        generated = reference_generator.generate(arr[sequence_index], sequence_index=sequence_index)
        if not generated.eligible or generated.references is None:
            raise RuntimeError(
                f"Sequence {sequence_index} changed eligibility between evaluation and attribution"
            )
        prepared = _prepare_attribution_input(
            predictor,
            arr[sequence_index : sequence_index + 1],
            batch_size=attribution_batch_size,
        )
        references = torch.as_tensor(np.asarray(generated.references[:, :4])).unsqueeze(0)
        diagnostic = diagnostic_by_index[sequence_index]
        expected_delta = float(
            diagnostic.original_prediction - float(diagnostic.reference_prediction_mean)
        )
        tolerance = float(convergence_atol) + float(convergence_rtol) * abs(expected_delta)
        pairwise_scale = max(
            abs(expected_delta),
            float(diagnostic.mean_absolute_prediction_difference or 0.0),
        )
        pairwise_threshold = (
            float(convergence_atol) + float(convergence_rtol) * pairwise_scale
        )
        has_local_ig = _uses_local_ig(prepared.model)
        points = int(ig_points)
        final_hyp: np.ndarray | None = None
        final_actual: np.ndarray | None = None
        pairwise_warning = False
        pairwise_messages: list[str] = []
        all_pairwise_messages: list[str] = []
        sequence_attempts = 0
        convergence_pass = False
        absolute_error = math.inf
        relative_error = math.inf
        attribution_sum = math.nan
        while True:
            sequence_attempts += 1
            operations = _local_ig_operations(prepared.model, points)
            contains_padding = bool(torch.any(prepared.sequences.sum(dim=1) == 0))
            training_modes = [
                (module, module.training) for module in prepared.model.modules()
            ]
            try:
                with _ieee_fp32_precision(), warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    attributed = deep_lift_shap(
                        prepared.model,
                        prepared.sequences,
                        args=prepared.args,
                        target=int(target),
                        batch_size=int(attribution_batch_size),
                        references=references,
                        hypothetical=True,
                        warning_threshold=pairwise_threshold,
                        additional_nonlinear_ops=operations or None,
                        only_warn=contains_padding,
                        dtype=torch.float32,
                        device=prepared.device,
                        verbose=False,
                    )
            finally:
                # Tangermeme restores the root module's mode. The recurrent
                # adapter temporarily changes only the shared GRU/LSTM, so
                # restore each submodule explicitly as well.
                for module, training in training_modes:
                    module.training = training
            pairwise_messages = [
                str(item.message)
                for item in caught
                if _is_actionable_convergence_warning(
                    item.message,
                    atol=float(convergence_atol),
                    rtol=float(convergence_rtol),
                    scale=pairwise_scale,
                )
            ]
            all_pairwise_messages.extend(
                f"K={points}: {message}" for message in pairwise_messages
            )
            pairwise_warning = bool(pairwise_messages)
            for item in caught:
                if not _is_convergence_warning(item.message) and not _is_padding_warning(
                    item.message
                ):
                    warnings.warn(str(item.message), item.category, stacklevel=2)
            hyp = attributed.detach().cpu().numpy()[0].astype(np.float32, copy=False)
            hyp = np.array(hyp, copy=True)
            hyp[:, generated.valid_length :] = 0
            actual = hyp * np.asarray(arr[sequence_index, :4], dtype=np.float32)
            attribution_sum = float(np.sum(actual, dtype=np.float64))
            absolute_error = abs(attribution_sum - expected_delta)
            relative_error = absolute_error / max(
                abs(expected_delta), float(convergence_atol), 1e-12
            )
            convergence_pass = absolute_error <= tolerance and not pairwise_warning
            final_hyp, final_actual = hyp, actual
            if convergence_pass or points >= int(max_ig_points) or not has_local_ig:
                break
            points = min(points * 2, int(max_ig_points))

        assert final_hyp is not None and final_actual is not None
        diagnostic.attribution_sum = attribution_sum
        diagnostic.expected_prediction_delta = expected_delta
        diagnostic.convergence_absolute_error = absolute_error
        diagnostic.convergence_relative_error = relative_error
        diagnostic.convergence_pass = convergence_pass
        diagnostic.convergence_pairwise_warning = pairwise_warning
        diagnostic.convergence_warning_count = len(all_pairwise_messages)
        diagnostic.convergence_warnings = " | ".join(all_pairwise_messages) or None
        diagnostic.ig_points_used = points
        if not convergence_pass:
            unresolved.append(sequence_index)
        if sequence_index in high_positions:
            position = high_positions[sequence_index]
            high_hyp[position] = final_hyp
            high_actual[position] = final_actual
            processed_high += 1
        else:
            position = low_positions[sequence_index]
            low_hyp[position] = final_hyp
            low_actual[position] = final_actual
            processed_low += 1
        retry_count += sequence_attempts - 1
        completed = processed_high + processed_low
        elapsed = max(0.0, time.monotonic() - progress_started)
        eta_seconds = (
            elapsed * (len(eligible_indices) - completed) / completed if completed else 0.0
        )
        reporter.update(
            extra=(
                f"high={processed_high}, low={processed_low}, retries={retry_count}, "
                f"convergence_failures={len(unresolved)}, last_K={points}, "
                f"elapsed={elapsed / 60.0:.1f}m, eta={eta_seconds / 60.0:.1f}m"
            )
        )

    reporter.close(
        extra=(
            f"high={processed_high}, low={processed_low}, retries={retry_count}, "
            f"convergence_failures={len(unresolved)}, "
            f"elapsed={(time.monotonic() - progress_started) / 60.0:.1f}m"
        )
    )

    for array in (high_hyp, high_actual, low_hyp, low_actual):
        if isinstance(array, np.memmap):
            array.flush()
    if unresolved:
        warnings.warn(
            f"DeepSHAP convergence remained outside tolerance for {len(unresolved)} "
            f"sequence(s) after up to {max_ig_points} local-IG points; see diagnostics",
            RuntimeWarning,
            stacklevel=2,
        )
    return DeepSHAPAttributionResult(
        high_confidence_hypothetical_attributions=high_hyp,
        high_confidence_actual_attributions=high_actual,
        low_confidence_hypothetical_attributions=low_hyp,
        low_confidence_actual_attributions=low_actual,
        evaluation=evaluation,
        target=int(target),
        ig_points=int(ig_points),
        max_ig_points=int(max_ig_points),
        convergence_atol=float(convergence_atol),
        convergence_rtol=float(convergence_rtol),
        unresolved_convergence_indices=np.asarray(unresolved, dtype=np.int64),
    )


def _save_array(path: Path, array: np.ndarray) -> np.ndarray:
    """Atomically publish an array, moving completed memory maps when possible."""

    filename = getattr(array, "filename", None)
    if filename is not None:
        source = Path(filename)
        if isinstance(array, np.memmap):
            array.flush()
        if source.resolve() == path.resolve():
            return array
        mmap = getattr(array, "_mmap", None)
        if mmap is not None:
            mmap.close()
        os.replace(source, path)
        return np.load(path, mmap_mode="r+")

    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".tmp.npy",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    try:
        np.save(temporary, np.asarray(array))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return array


def _atomic_write_text(path: Path, content: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        prefix=f".{path.stem}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        handle.write(content)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_deep_shap_result(
    result: DeepSHAPAttributionResult,
    out_dir: str | Path,
    *,
    reference_config: ReferenceConfig,
    sequence_ids: Sequence[str],
    checkpoint: str | Path | None = None,
    dataset: str | Path | None = None,
    reference_predictions_format: str = "none",
) -> None:
    """Persist partitioned attribution tensors and their complete provenance."""

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    evaluation = result.evaluation
    result.high_confidence_hypothetical_attributions = _save_array(
        out / "high_confidence_hypothetical_attributions.npy",
        result.high_confidence_hypothetical_attributions,
    )
    result.high_confidence_actual_attributions = _save_array(
        out / "high_confidence_actual_attributions.npy",
        result.high_confidence_actual_attributions,
    )
    result.low_confidence_hypothetical_attributions = _save_array(
        out / "low_confidence_hypothetical_attributions.npy",
        result.low_confidence_hypothetical_attributions,
    )
    result.low_confidence_actual_attributions = _save_array(
        out / "low_confidence_actual_attributions.npy",
        result.low_confidence_actual_attributions,
    )
    arrays = {
        "high_confidence_hypothetical_attributions": (
            result.high_confidence_hypothetical_attributions
        ),
        "high_confidence_actual_attributions": result.high_confidence_actual_attributions,
        "low_confidence_hypothetical_attributions": (
            result.low_confidence_hypothetical_attributions
        ),
        "low_confidence_actual_attributions": result.low_confidence_actual_attributions,
        "high_confidence_indices": evaluation.high_confidence_indices,
        "low_confidence_indices": evaluation.low_confidence_indices,
        "ineligible_indices": evaluation.ineligible_indices,
    }
    for name, array in arrays.items():
        arrays[name] = _save_array(out / f"{name}.npy", array)

    ids = list(sequence_ids)
    for label, indices in (
        ("high_confidence", evaluation.high_confidence_indices),
        ("low_confidence", evaluation.low_confidence_indices),
        ("ineligible", evaluation.ineligible_indices),
    ):
        selected = [ids[int(index)] for index in indices]
        _atomic_write_text(
            out / f"{label}_ids.txt",
            "".join(f"{identifier}\n" for identifier in selected),
        )

    diagnostic_path = out / "reference_diagnostics.csv"
    fields = tuple(ReferenceDiagnostic.__dataclass_fields__)
    with tempfile.NamedTemporaryFile(
        mode="w",
        newline="",
        encoding="utf-8",
        dir=out,
        prefix=".reference_diagnostics.",
        suffix=".tmp.csv",
        delete=False,
    ) as handle:
        temporary_diagnostics = Path(handle.name)
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(asdict(row) for row in evaluation.diagnostics)
    try:
        os.replace(temporary_diagnostics, diagnostic_path)
    finally:
        temporary_diagnostics.unlink(missing_ok=True)

    summary = {
        "analysis": "deep_shap",
        "attribution_method": "tangermeme.deep_lift_shap",
        "tangermeme_version": tangermeme_version,
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "dataset": None if dataset is None else str(dataset),
        "model_target": result.target,
        "reference_config": reference_config.to_dict(),
        "confidence": {
            "threshold": evaluation.confidence_threshold,
            "minimum_mean_absolute_prediction_difference": evaluation.minimum_effect_size,
            "zero_atol": evaluation.zero_atol,
            "interpretation": (
                "directional consistency within the configured reference distribution; "
                "not statistically calibrated confidence"
            ),
        },
        "convergence": {
            "initial_local_ig_points": result.ig_points,
            "maximum_local_ig_points": result.max_ig_points,
            "atol": result.convergence_atol,
            "rtol": result.convergence_rtol,
            "unresolved_sequence_indices": result.unresolved_convergence_indices.tolist(),
        },
        "counts": {
            "selected": int(len(evaluation.sequence_indices)),
            "high_confidence": int(len(evaluation.high_confidence_indices)),
            "low_confidence": int(len(evaluation.low_confidence_indices)),
            "ineligible": int(len(evaluation.ineligible_indices)),
        },
        "reference_predictions_format": reference_predictions_format,
        "ordering": (
            "Attribution rows follow selected input order within each confidence "
            "partition and map to the corresponding *_indices.npy and *_ids.txt files."
        ),
        "outputs": {
            name: {"shape": list(np.asarray(array).shape), "dtype": str(np.asarray(array).dtype)}
            for name, array in arrays.items()
        },
    }
    _atomic_write_text(out / "summary.json", json.dumps(summary, indent=2) + "\n")


def _contains_model(module: torch.nn.Module, model_type: type[torch.nn.Module]) -> bool:
    return any(isinstance(item, model_type) for item in module.modules())


def run_deep_shap(
    X: np.ndarray | torch.Tensor,
    predictor: Predictor | EnsemblePredictor,
    out_dir: str | Path,
    *,
    schema: str | SequenceSchema = "saluki6",
    sequence_ids: Sequence[str] | None = None,
    reference_config: ReferenceConfig | None = None,
    target: int = 0,
    prediction_batch_size: int | None = None,
    attribution_batch_size: int = 1,
    confidence_threshold: float = 0.95,
    minimum_effect_size: float | None = None,
    zero_atol: float = 1e-6,
    ig_points: int = 8,
    max_ig_points: int = 32,
    convergence_atol: float = 1e-3,
    convergence_rtol: float = 0.01,
    sequence_indices: Sequence[int] | None = None,
    sequence_start: int | None = None,
    sequence_end: int | None = None,
    sequence_shard_index: int | None = None,
    sequence_shards: int | None = None,
    reference_predictions_format: Literal["none", "csv", "parquet"] = "none",
    checkpoint: str | Path | None = None,
    dataset: str | Path | None = None,
    progress: bool = True,
) -> DeepSHAPAttributionResult:
    """Run reference generation, evaluation, attribution, and persistence.

    Args:
        progress: Whether to emit progress messages to stderr.
    """

    arr = X.detach().cpu().numpy() if isinstance(X, torch.Tensor) else np.asarray(X)
    if arr.ndim != 3:
        raise ValueError(f"Expected X with shape (N, C, L), got {arr.shape}")
    ids = [str(i) for i in range(arr.shape[0])] if sequence_ids is None else list(sequence_ids)
    if len(ids) != arr.shape[0]:
        raise ValueError("sequence_ids length must match X.shape[0]")
    indices = resolve_analysis_indices(
        arr.shape[0],
        sequence_indices=sequence_indices,
        sequence_start=sequence_start,
        sequence_end=sequence_end,
        sequence_shard_index=sequence_shard_index,
        sequence_shards=sequence_shards,
    )
    config = (reference_config or ReferenceConfig()).normalized()
    generator = ReferenceGenerator(config, schema=schema)
    module, _, _, differentiable = _predictor_module(predictor)
    if not differentiable:
        raise TypeError("DeepSHAP requires differentiable PyTorch model predictors")
    if _contains_model(module, LegNet) and config.strategy not in {"full-mono", "full-dinuc"}:
        raise ValueError("MPRA-LegNet DeepSHAP supports only full-mono and full-dinuc references")
    target_predictor = _TargetPredictor(
        predictor,
        target=int(target),
        batch_size=prediction_batch_size,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prediction_path = None
    prediction_final_path = None
    if reference_predictions_format != "none":
        prediction_final_path = out / f"reference_predictions.{reference_predictions_format}"
        prediction_path = out / (
            f".reference_predictions.partial.{reference_predictions_format}"
        )
    evaluation = evaluate_references(
        arr,
        target_predictor,
        generator,
        sequence_ids=ids,
        sequence_indices=indices,
        batch_size=prediction_batch_size,
        confidence_threshold=confidence_threshold,
        minimum_effect_size=minimum_effect_size,
        zero_atol=zero_atol,
        reference_predictions_path=prediction_path,
        reference_predictions_format=reference_predictions_format,
        progress=progress,
    )
    result = compute_deep_shap_attributions(
        arr,
        predictor,
        generator,
        evaluation,
        target=int(target),
        attribution_batch_size=attribution_batch_size,
        ig_points=ig_points,
        max_ig_points=max_ig_points,
        convergence_atol=convergence_atol,
        convergence_rtol=convergence_rtol,
        storage_dir=out,
        progress=progress,
    )
    if prediction_path is not None and prediction_final_path is not None:
        os.replace(prediction_path, prediction_final_path)
    log_progress(f"deep-shap: saving outputs to {out}", enabled=progress)
    save_deep_shap_result(
        result,
        out,
        reference_config=config,
        sequence_ids=ids,
        checkpoint=checkpoint,
        dataset=dataset,
        reference_predictions_format=reference_predictions_format,
    )
    log_progress(
        "deep-shap: completed; "
        f"high={len(evaluation.high_confidence_indices)}, "
        f"low={len(evaluation.low_confidence_indices)}, "
        f"ineligible={len(evaluation.ineligible_indices)}, "
        f"convergence_failures={len(result.unresolved_convergence_indices)}",
        enabled=progress,
    )
    return result


def slice_attribution_inputs(
    dataset: str | Path,
    attribution_dir: str | Path,
    out_dir: str | Path,
    *,
    confidence: Literal["high", "low"] = "high",
    all_channels: bool = True,
) -> Path:
    """Write input sequences aligned to one saved confidence partition."""

    label = str(confidence).strip().lower()
    if label not in {"high", "low"}:
        raise ValueError("confidence must be 'high' or 'low'")
    partition = f"{label}_confidence"
    attribution_root = Path(attribution_dir)
    indices = np.load(attribution_root / f"{partition}_indices.npy")
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError(f"{partition}_indices.npy must be a one-dimensional integer array")
    bundle = load_bundle(dataset, mmap_mode="r")
    if np.any(indices < 0) or np.any(indices >= bundle.X.shape[0]):
        raise ValueError("Attribution indices fall outside the dataset")
    expected_ids = (attribution_root / f"{partition}_ids.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    selected_ids = [str(bundle.ids[int(index)]) for index in indices]
    if selected_ids != expected_ids:
        raise ValueError("Attribution IDs do not match the dataset at the saved indices")
    expected_rows = np.load(
        attribution_root / f"{partition}_hypothetical_attributions.npy", mmap_mode="r"
    ).shape[0]
    if expected_rows != len(indices):
        raise ValueError("Attribution tensor and saved indices have different row counts")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    channels = bundle.X.shape[1] if all_channels else 4
    np.save(out / "sequences.npy", np.asarray(bundle.X[indices, :channels]))
    np.save(out / "sequence_indices.npy", indices.astype(np.int64, copy=False))
    (out / "ids.txt").write_text(
        "".join(f"{identifier}\n" for identifier in selected_ids), encoding="utf-8"
    )
    if bundle.metadata is not None:
        selected_metadata = [bundle.metadata[int(index)] for index in indices]
        (out / "metadata.json").write_text(
            json.dumps(selected_metadata, indent=2) + "\n", encoding="utf-8"
        )
    summary = {
        "analysis": "slice_attribution_inputs",
        "dataset": str(dataset),
        "attribution_dir": str(attribution_dir),
        "confidence": label,
        "all_channels": bool(all_channels),
        "shape": [int(len(indices)), int(channels), int(bundle.X.shape[-1])],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out
