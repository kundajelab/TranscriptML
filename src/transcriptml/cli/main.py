from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

DEFAULT_SALUKI_LENGTH = 12288
_REGION_ABLATION_FAMILIES = (
    "5utr_shuffle",
    "5utr_random",
    "cds_nt_shuffle",
    "cds_codon_shuffle",
    "cds_synonymous",
    "cds_random",
    "3utr_shuffle",
    "3utr_random",
    "junction_scatter",
    "junction_density",
)
_DEEP_SHAP_REFERENCE_STRATEGIES = (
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


def _csv_list(value: str | None) -> list[str] | None:
    """Parse a comma-separated CLI value into a list of strings.

    Args:
        value: Optional raw CLI string containing comma-separated values. ``None``
            is returned unchanged.
    """

    if value is None:
        return None
    return [x.strip() for x in value.split(",") if x.strip()]


def _maybe_int(value: str | None) -> str | int | None:
    """Return an integer for digit-only CLI values, otherwise the original value."""

    if value is None:
        return None
    return int(value) if value.isdigit() else value


def _positive_int_csv(value: str) -> tuple[int, ...]:
    """Parse a non-empty comma-separated list of unique positive integers."""

    try:
        values = tuple(int(token.strip()) for token in value.split(",") if token.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values:
        raise argparse.ArgumentTypeError("expected at least one integer")
    if any(item <= 0 for item in values):
        raise argparse.ArgumentTypeError("all values must be positive")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("values must be unique")
    return values


def _region_families(value: str) -> tuple[str, ...] | None:
    if value == "all":
        return None
    values = tuple(v.strip() for v in value.split(","))
    if not values or len(set(values)) != len(values) or any(v not in _REGION_ABLATION_FAMILIES for v in values):
        raise argparse.ArgumentTypeError("expected all or unique comma-separated region-ablation families")
    return values


def _density_values(value: str) -> tuple[float, ...]:
    try:
        values = tuple(float(v) for v in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated numeric targets") from exc
    if not values or any(not math.isfinite(v) or v < 0 for v in values):
        raise argparse.ArgumentTypeError("targets must be finite and non-negative")
    return values


def _density_quantiles(value: str) -> tuple[float, ...]:
    values = _density_values(value)
    if any(v > 1 for v in values):
        raise argparse.ArgumentTypeError("quantiles must be between zero and one")
    return values


def _region_ablation_override(value: str) -> tuple[str, int]:
    """Parse one ``FAMILY=COUNT`` region-ablation replicate override."""

    if "=" not in value:
        raise argparse.ArgumentTypeError("expected FAMILY=COUNT")
    family, raw_count = value.split("=", 1)
    family = family.strip()
    if family not in _REGION_ABLATION_FAMILIES:
        raise argparse.ArgumentTypeError(
            f"unknown family {family!r}; expected one of {', '.join(_REGION_ABLATION_FAMILIES)}"
        )
    try:
        count = int(raw_count)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("COUNT must be an integer") from exc
    if count < 0:
        raise argparse.ArgumentTypeError("COUNT must be non-negative")
    return family, count


def _resolve_region_ablation_overrides(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> dict[str, int]:
    """Combine replicate overrides and explicit region-ablation disable flags."""

    overrides: dict[str, int] = {}
    for family, count in args.n_ablations_for:
        if family in overrides:
            parser.error(f"region-ablation got duplicate --n-ablations-for family {family!r}")
        overrides[family] = count

    for family in _REGION_ABLATION_FAMILIES:
        if not getattr(args, f"disable_{family}", False):
            continue
        if overrides.get(family, 0) > 0:
            flag = f"--disable-{family.replace('_', '-')}"
            parser.error(
                f"region-ablation cannot combine {flag} with a positive "
                f"--n-ablations-for {family}=COUNT"
            )
        overrides[family] = 0
    families = _REGION_ABLATION_FAMILIES if args.families is None else args.families
    for family, count in overrides.items():
        if count > 0 and family not in families:
            parser.error(f"Positive replicate override for excluded family {family!r}")
    if not any(overrides.get(family, args.n_ablations) > 0 for family in families):
        parser.error("At least one ablation family must be enabled")
    return overrides


def _analysis_install_message() -> str:
    return "This command requires the analysis extra: pip install 'TranscriptML[analysis]'"


def _resolve_named_or_positional_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    *,
    command: str,
    specs: list[tuple[str, str, str, str]],
) -> dict[str, str]:
    """Resolve values from named flags or legacy positional arguments."""

    resolved: dict[str, str] = {}
    for dest, flag_dest, flag, metavar in specs:
        flagged = getattr(args, flag_dest)
        positional = getattr(args, dest)
        if flagged is not None and positional is not None and str(flagged) != str(positional):
            parser.error(f"{command} got both {flag} and positional {metavar}; use only one")
        value = flagged if flagged is not None else positional
        if value is None:
            parser.error(f"{command} requires {flag} or legacy positional {metavar}")
        resolved[dest] = value
    return resolved


def _resolve_evaluate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, str]:
    """Resolve evaluate paths from named flags or legacy positional arguments."""

    resolved = _resolve_named_or_positional_args(
        args,
        parser,
        command="evaluate",
        specs=[
            ("checkpoint", "checkpoint_flag", "--checkpoint", "CHECKPOINT"),
            ("dataset", "dataset_flag", "--dataset", "DATASET"),
        ],
    )
    positional_csv = getattr(args, "out_csv", None)
    flagged_csv = getattr(args, "out_csv_flag", None)
    out_dir = getattr(args, "out_dir_flag", None)
    if positional_csv is not None and flagged_csv is not None and str(positional_csv) != str(flagged_csv):
        parser.error("evaluate got both --out-csv and positional OUT_CSV; use only one")
    out_csv = flagged_csv if flagged_csv is not None else positional_csv
    if out_csv is not None and out_dir is not None:
        parser.error("evaluate accepts either --out-csv or --out-dir, not both")
    if out_csv is None and out_dir is None:
        parser.error("evaluate requires --out-dir, --out-csv, or legacy positional OUT_CSV")
    if out_dir is not None:
        resolved["out_dir"] = out_dir
    else:
        resolved["out_csv"] = out_csv
    return resolved


def _resolve_interpret_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, str]:
    """Resolve interpretation paths from named flags or legacy positional arguments."""

    return _resolve_named_or_positional_args(
        args,
        parser,
        command=str(args.command),
        specs=[
            ("checkpoint", "checkpoint_flag", "--checkpoint", "CHECKPOINT"),
            ("dataset", "dataset_flag", "--dataset", "DATASET"),
            ("out_dir", "out_dir_flag", "--out-dir", "OUT_DIR"),
        ],
    )


def _parse_scalar_param_value(text: str) -> object:
    """Parse one scalar CLI hyperparameter value."""

    stripped = text.strip()
    if stripped == "":
        return ""
    lower = stripped.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower == "null" or stripped == "None":
        return None
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        return stripped


def _parse_param_value(text: str) -> object:
    """Parse a CLI hyperparameter value (JSON literal, comma-separated list, or scalar)."""

    stripped = text.strip()
    if stripped == "":
        return ""
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    if "," in stripped and not (
        (stripped.startswith("[") and stripped.endswith("]"))
        or (stripped.startswith("{") and stripped.endswith("}"))
    ):
        return [_parse_scalar_param_value(part) for part in stripped.split(",")]
    return _parse_scalar_param_value(stripped)


def _param_override(value: str) -> tuple[str, object]:
    """Parse one ``KEY=VALUE`` model hyperparameter override."""

    if "=" not in value:
        raise argparse.ArgumentTypeError("expected KEY=VALUE")
    raw_key, raw_value = value.split("=", 1)
    key = raw_key.strip()
    if key.startswith("model.params."):
        key = key[len("model.params.") :]
    elif key.startswith("params."):
        key = key[len("params.") :]
    parts = [part.strip() for part in key.split(".")]
    if not key or any(not part for part in parts):
        raise argparse.ArgumentTypeError("expected KEY=VALUE")
    return ".".join(parts), _parse_param_value(raw_value)


def _set_nested_param(params: dict[str, object], key: str, value: object) -> None:
    """Set a flat or dot-separated key inside a hyperparameter mapping."""

    parts = key.split(".")
    current: dict[str, object] = params
    for part in parts[:-1]:
        existing = current.get(part)
        if not isinstance(existing, dict):
            existing = {}
            current[part] = existing
        current = existing
    leaf = parts[-1]
    existing_leaf = current.get(leaf)
    if isinstance(value, dict) and isinstance(existing_leaf, dict):
        merged = dict(existing_leaf)
        for sub_key, sub_value in value.items():
            _set_nested_param(merged, str(sub_key), sub_value)
        current[leaf] = merged
    else:
        current[leaf] = value


def _resolve_param_count_model_config(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> dict[str, object]:
    """Resolve model name and hyperparameter overrides for ``param-count``."""

    from transcriptml.models.registry import normalize_model_config
    from transcriptml.training.trainer import _load_config

    if args.config is None and not args.model:
        parser.error("param-count requires --model or --config")

    model_name: str | None = None
    params: dict[str, object] = {}

    if args.config is not None:
        try:
            raw_cfg = _load_config(args.config)
        except Exception as exc:
            parser.error(f"param-count could not load --config {args.config}: {exc}")
        if not isinstance(raw_cfg, dict):
            parser.error("param-count --config must contain a JSON/TOML object")
        try:
            if "model" in raw_cfg and isinstance(raw_cfg["model"], (dict, str)) and "name" not in raw_cfg:
                base_cfg = normalize_model_config(raw_cfg["model"])
            else:
                base_cfg = normalize_model_config(raw_cfg)
        except Exception as exc:
            parser.error(f"param-count invalid model configuration in {args.config}: {exc}")
        model_name = base_cfg.name
        for key, value in (base_cfg.params or {}).items():
            _set_nested_param(params, str(key), value)

    if args.model:
        model_name = str(args.model).strip()

    if not model_name:
        parser.error("param-count requires --model or a --config containing a model name")

    for key, value in args.param:
        _set_nested_param(params, key, value)

    return {"name": model_name, "params": params}


def build_parser() -> argparse.ArgumentParser:
    """Construct the TranscriptML command-line argument parser."""

    parser = argparse.ArgumentParser(prog="transcriptml")
    sub = parser.add_subparsers(dest="command", required=True)

    from transcriptml.rbpnet.cli import add_rbpnet_parser

    add_rbpnet_parser(sub)

    p = sub.add_parser("init-run", help="Write starter run configuration files")
    p.add_argument("--workflow", required=True, choices=["saluki", "legnet", "rbpnet"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("models", help="Inspect registered model defaults")
    model_sub = p.add_subparsers(dest="models_command", required=True)
    p_list = model_sub.add_parser("list", help="List registered models")
    p_list.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    p_show = model_sub.add_parser("show", help="Show default parameters for a model")
    p_show.add_argument("model")
    p_show.add_argument("--json", action="store_true", help="Print JSON instead of a table")

    p = sub.add_parser(
        "param-count",
        help="Count parameters for a model class and hyperparameter combination",
    )
    p.add_argument("--model", help="Registered model name or model class name")
    p.add_argument(
        "--param",
        type=_param_override,
        nargs="+",
        action="extend",
        default=[],
        metavar="KEY=VALUE",
        help="Model hyperparameter override (repeatable; supports JSON literals and dotted keys)",
    )
    p.add_argument("--config", type=Path, help="Training or model configuration JSON/TOML file")
    p.add_argument("--json", action="store_true", help="Print JSON instead of a summary line")

    p = sub.add_parser("cv", help="Cross-validation workflow helpers")
    cv_sub = p.add_subparsers(dest="cv_command", required=True)
    p_fold = cv_sub.add_parser("prepare-fold", help="Write one fold dataset bundle and train config")
    p_fold.add_argument("--dataset", required=True, help="Original TranscriptML dataset bundle")
    p_fold.add_argument("--base-config", required=True, help="Base TranscriptML train config JSON")
    p_fold.add_argument("--cv-root", required=True, help="Directory containing fold*/ outputs")
    p_fold.add_argument("--fold", type=int, required=True, help="Zero-based fold index")
    p_fold.add_argument("--model", required=True, help="Registered model name for this fold config")
    p_fold.add_argument("--n-folds", type=int, default=10)
    p_fold.add_argument("--seed", type=int, default=42)
    p_fold.add_argument("--val-offset", type=int, default=1)
    p_plan = cv_sub.add_parser(
        "create-chromosome-plan",
        help="Balance complete chromosomes into an immutable N-fold CV plan",
    )
    p_plan.add_argument("--dataset", required=True, help="DatasetBundle directory")
    p_plan.add_argument("--output", required=True, help="Output chromosome-plan JSON")
    p_plan.add_argument("--n-folds", type=int, required=True)
    p_plan.add_argument("--group-col", default="group_chromosome")
    p_resolve = cv_sub.add_parser(
        "resolve-plan", help="Resolve one saved chromosome CV run to split indices"
    )
    p_resolve.add_argument("--dataset", required=True, help="DatasetBundle directory")
    p_resolve.add_argument("--cv-plan", required=True, help="Saved chromosome-plan JSON")
    p_resolve.add_argument("--fold", type=int, required=True)
    p_resolve.add_argument("--output", help="Optional output splits JSON")
    p_ensemble = cv_sub.add_parser(
        "ensemble-predict",
        help="Average predictions from fold checkpoints on one shared dataset",
    )
    p_ensemble.add_argument("--cv-root", required=True, help="Directory containing fold*/model checkpoints")
    p_ensemble.add_argument("--dataset", required=True, help="Shared dataset bundle scored by every fold")
    p_ensemble.add_argument("--out-csv", required=True, help="Averaged prediction CSV output path")
    p_ensemble.add_argument(
        "--checkpoint-name",
        default="best.pt",
        help="Checkpoint filename under each fold's model directory",
    )
    p_ensemble.add_argument("--batch-size", type=int, default=128)
    p_ensemble.add_argument("--device", default="cpu")
    p_ensemble.add_argument(
        "--test-only",
        action="store_true",
        help="Use only each checkpoint's fold test split for an out-of-fold report",
    )

    p = sub.add_parser("build-mpra", help="Build an RNA4 MPRA dataset bundle")
    p.add_argument("table")
    p.add_argument("out_dir")
    p.add_argument("--sequence-col", required=True)
    p.add_argument("--target-col")
    p.add_argument("--id-col")
    p.add_argument("--length", type=int)
    p.add_argument("--metadata-cols")
    p.add_argument("--split-col")
    p.add_argument("--delimiter")

    p = sub.add_parser("build-saluki", help="Build a Saluki-style transcript dataset bundle")
    p.add_argument("--table", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sequence-col", required=True)
    p.add_argument("--id-col", required=True)
    p.add_argument("--target-col")
    p.add_argument("--cds-positions-col")
    p.add_argument("--splice-positions-col")
    p.add_argument("--length", type=int, default=DEFAULT_SALUKI_LENGTH)
    p.add_argument("--truncate-from", choices=["5prime", "3prime"], default="5prime")
    p.add_argument("--metadata-cols")
    p.add_argument("--split-col")
    p.add_argument("--delimiter")

    p = sub.add_parser("build-saluki-gtf", help="Build a Saluki dataset from GTF + genome FASTA")
    p.add_argument("--gtf", required=True)
    p.add_argument("--fasta", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--targets")
    p.add_argument("--target-col")
    p.add_argument("--target-id-col", default="transcript_id")
    p.add_argument("--length", type=int, default=DEFAULT_SALUKI_LENGTH)
    p.add_argument("--truncate-from", choices=["5prime", "3prime"], default="5prime")
    p.add_argument(
        "--mrna-only",
        action="store_true",
        help="Restrict to transcripts with annotated coding sequences (CDS)",
    )
    p.add_argument(
        "--include-stop-codon-in-cds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Merge GTF stop_codon features into the annotated CDS channel (default: enabled)",
    )
    p.add_argument("--metadata-cols")
    p.add_argument("--split-col")
    p.add_argument("--delimiter")

    p = sub.add_parser("train", help="Train from a JSON/TOML config")
    p.add_argument("config")
    p.add_argument("--cv-plan", help="Immutable chromosome CV plan JSON")
    p.add_argument("--fold", type=int, help="Zero-based CV test fold")
    p.add_argument("--dataset", help="Override config dataset path")
    p.add_argument("--output-dir", help="Override config output_dir (useful for job arrays)")

    p = sub.add_parser("evaluate", help="Evaluate a checkpoint on a dataset bundle")
    p.add_argument("checkpoint", nargs="?", metavar="CHECKPOINT", help="Checkpoint path; prefer --checkpoint")
    p.add_argument("dataset", nargs="?", metavar="DATASET", help="Dataset bundle; prefer --dataset")
    p.add_argument("out_csv", nargs="?", metavar="OUT_CSV", help="Prediction CSV path; prefer --out-csv")
    p.add_argument("--checkpoint", dest="checkpoint_flag", help="Checkpoint path")
    p.add_argument("--dataset", dest="dataset_flag", help="Dataset bundle directory")
    p.add_argument("--out-csv", dest="out_csv_flag", help="Prediction CSV output path")
    p.add_argument(
        "--out-dir",
        dest="out_dir_flag",
        help="Structured RBPNet evaluation report directory",
    )
    p.add_argument(
        "--split",
        help=(
            "Split to evaluate; RBPNet accepts train/val/test/all and defaults "
            "to checkpoint-recorded test indices"
        ),
    )
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--save-profiles",
        action="store_true",
        help="Save RBPNet target/control/IP predicted profiles as memory-mappable .npy arrays",
    )
    p.add_argument("--calibration-bins", type=int, default=10)
    p.add_argument("--enrichment-pseudocount", type=float, default=0.5)
    p.add_argument("--representative-seed", type=int, default=123)
    p.add_argument("--representative-per-tier", type=int, default=3)
    p.add_argument("--representative-min-profile-count", type=int, default=10)

    for name, help_text in [
        ("ism", "Run single-nucleotide ISM"),
        ("deep-shap", "Run reference-aware DeepLIFT/SHAP attribution"),
        ("window-ism", "Run window-level random-mutagenesis ISM"),
        ("scan-legnet", "Score endogenous transcript windows with an MPRA-LegNet checkpoint"),
        ("codon-ism", "Run CDS codon-level ISM"),
        ("region-ablation", "Run Saluki transcript-region and junction ablations"),
        ("motif-ablation", "Run motif ablation"),
        ("motif-context", "Run motif context scan"),
        ("epistasis", "Run pairwise motif epistasis"),
    ]:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("checkpoint", nargs="?", metavar="CHECKPOINT", help="Checkpoint path; prefer --checkpoint")
        p.add_argument("dataset", nargs="?", metavar="DATASET", help="Dataset bundle; prefer --dataset")
        p.add_argument("out_dir", nargs="?", metavar="OUT_DIR", help="Output directory; prefer --out-dir")
        p.add_argument("--checkpoint", dest="checkpoint_flag", help="Checkpoint path")
        p.add_argument("--dataset", dest="dataset_flag", help="Dataset bundle directory")
        p.add_argument("--out-dir", dest="out_dir_flag", help="Output directory")
        p.add_argument("--device", default="cpu")
        p.add_argument("--batch-size", type=int, default=128)
        if name in {"ism", "window-ism", "region-ablation", "motif-ablation", "motif-context", "epistasis"}:
            p.add_argument(
                "--backend",
                choices=["tangermeme", "transcriptml"],
                default="tangermeme",
                help="Interpretation backend (default: tangermeme)",
            )
        if name == "ism":
            p.add_argument(
                "--fast",
                action=argparse.BooleanOptionalAction,
                default=True,
                help=(
                    "Enable verified Tangermeme fastISM (default: enabled; "
                    "pass --no-fast to force full forward passes)"
                ),
            )
        if name == "deep-shap":
            p.add_argument(
                "--reference-strategy",
                choices=_DEEP_SHAP_REFERENCE_STRATEGIES,
                default="full-mono",
            )
            p.add_argument("--n-references", type=int, default=20)
            p.add_argument("--seed", type=int, default=123)
            p.add_argument("--target", type=int, default=0)
            p.add_argument("--attribution-batch-size", type=int, default=20)
            p.add_argument("--confidence-threshold", type=float, default=0.95)
            p.add_argument("--minimum-effect-size", type=float)
            p.add_argument("--zero-atol", type=float, default=1e-6)
            p.add_argument("--ig-points", type=int, default=8)
            p.add_argument("--max-ig-points", type=int, default=32)
            p.add_argument("--convergence-atol", type=float, default=1e-3)
            p.add_argument("--convergence-rtol", type=float, default=0.01)
            p.add_argument("--include-stop-codons", action="store_true")
            p.add_argument("--recode-initiation-codon", action="store_true")
            p.add_argument("--recode-terminal-stop", action="store_true")
            p.add_argument("--cds-channel", help="CDS annotation channel name or integer index")
            p.add_argument(
                "--reference-predictions-format",
                choices=["none", "csv", "parquet"],
                default="none",
            )
            p.add_argument("--sequence-start", type=int, help="Inclusive transcript index")
            p.add_argument("--sequence-end", type=int, help="Exclusive transcript index")
            p.add_argument("--sequence-shard-index", type=int, help="Zero-based transcript shard")
            p.add_argument("--sequence-shards", type=int, help="Total transcript shards")
        if name in {"motif-ablation", "motif-context", "epistasis"}:
            p.add_argument("--motif", required=True)
            p.add_argument(
                "--region",
                help="Optional region filter for motif sites: 5utr, cds, or 3utr",
            )
            p.add_argument("--cds-channel", help="CDS annotation channel name or integer index")
            p.add_argument("--n-scrambles", type=int, default=10)
            p.add_argument(
                "--strategy",
                default="random_different",
                choices=["random_different", "shuffle", "dinuc_shuffle"],
            )
            p.add_argument("--seed", type=int, default=123)
        if name in {
            "ism",
            "window-ism",
            "codon-ism",
            "region-ablation",
            "motif-ablation",
            "motif-context",
            "epistasis",
        }:
            p.add_argument("--mutation-batch-size", type=int, default=512)
        if name == "window-ism":
            p.add_argument("--window-size", type=int, required=True)
            p.add_argument("--stride", type=int, help="Window stride; defaults to --window-size")
            p.add_argument("--n-ablations", type=int, default=30)
            p.add_argument("--seed", type=int, default=123)
        if name == "scan-legnet":
            p.add_argument("--window-size", type=int, required=True)
            p.add_argument(
                "--stride",
                type=int,
                help="Window stride; defaults to max(1, --window-size // 4)",
            )
            p.add_argument(
                "--regions",
                default="3utr",
                help="Comma-separated 5utr,cds,3utr; or all; or transcript (default: 3utr)",
            )
            p.add_argument("--cds-channel", help="CDS annotation channel name or integer index")
            p.add_argument(
                "--save-sequences",
                action="store_true",
                help="Save aligned four-channel windows to sequences.npy",
            )
        if name == "codon-ism":
            p.add_argument(
                "--mutation-policy",
                default="synonymous-only",
                choices=["synonymous-only", "synonymous", "all-codons", "all"],
            )
            p.add_argument("--exclude-stop-codons", action="store_true")
            p.add_argument("--cds-channel", help="CDS annotation channel name or integer index")
            p.add_argument("--position-scores", action="store_true", help="Also save max-absolute codon effects")
            p.add_argument(
                "--sequence-start",
                type=int,
                help="Inclusive transcript index for a contiguous codon-ISM slice",
            )
            p.add_argument(
                "--sequence-end",
                type=int,
                help="Exclusive transcript index for a contiguous codon-ISM slice",
            )
            p.add_argument(
                "--sequence-shard-index",
                type=int,
                help="Zero-based transcript shard index for codon ISM",
            )
            p.add_argument(
                "--sequence-shards",
                type=int,
                help="Total transcript shards for codon ISM",
            )
            p.add_argument(
                "--table-format",
                default="npz",
                choices=["csv", "npz", "parquet", "arrow"],
                help="Streaming long-form mutation table format",
            )
            p.add_argument("--rows-per-shard", type=int, default=100_000)
        if name == "region-ablation":
            p.add_argument("--families", type=_region_families, default=None,
                           help="all (default) or comma-separated family names")
            p.add_argument("--junction-densities", type=_density_values, default=(),
                           help="Target CDS junctions/kb; comma-separated values including zero")
            p.add_argument("--junction-density-quantiles", type=_density_quantiles, default=(),
                           help="Dataset density quantiles in [0,1]; default 0.1 when neither target list is supplied")
            p.add_argument("--n-ablations", type=int, default=100)
            p.add_argument(
                "--n-ablations-for",
                type=_region_ablation_override,
                action="append",
                default=[],
                metavar="FAMILY=COUNT",
                help="Override replicates for one family; repeat as needed; zero disables it",
            )
            for family in _REGION_ABLATION_FAMILIES:
                p.add_argument(
                    f"--disable-{family.replace('_', '-')}",
                    action="store_true",
                    help=f"Disable the {family} ablation family",
                )
            p.add_argument(
                "--junction-counts",
                type=_positive_int_csv,
                default=(1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50),
                help="Unique positive junction counts in execution order",
            )
            p.add_argument("--junction-min-spacing", type=int, default=25)
            p.add_argument("--seed", type=int, default=123)
            p.add_argument("--cds-channel", help="CDS annotation channel name or integer index")
            p.add_argument("--splice-channel", help="Splice annotation channel name or integer index")
            p.add_argument("--sequence-start", type=int, help="Inclusive transcript index")
            p.add_argument("--sequence-end", type=int, help="Exclusive transcript index")
            p.add_argument("--sequence-shard-index", type=int, help="Zero-based transcript shard")
            p.add_argument("--sequence-shards", type=int, help="Total transcript shards")
        if name == "motif-context":
            p.add_argument("--window-size", type=int, default=5)
            p.add_argument("--context-width", type=int)
            p.add_argument("--n-window-scrambles", type=int, default=5)
        if name == "epistasis":
            p.add_argument("--motif2")
            p.add_argument("--include-overlaps", action="store_true")
            p.add_argument("--max-pairs", type=int)

    p = sub.add_parser("plot-ism", help="Plot a single sequence from single-nucleotide ISM arrays")
    p.add_argument("--ism", type=Path, help="Path to .npy or .npz ISM array with shape (N, 4, L)")
    p.add_argument("--ism-key", help="Array key to read from --ism when it is a .npz file")
    p.add_argument("--dataset", type=Path, help="Dataset bundle directory used to default X.npy and metadata.json")
    p.add_argument("--seq-features", type=Path, help="Optional .npy or .npz sequence/features array")
    p.add_argument("--seq-features-key", help="Array key to read from --seq-features when it is a .npz file")
    p.add_argument("--seq-index", type=int, help="Zero-based sequence index to plot")
    p.add_argument("--metadata", type=Path, help="Optional metadata JSON list with one record per sequence")
    p.add_argument("--metadata-field", help="Metadata field to match for sequence lookup")
    p.add_argument("--metadata-value", help="Metadata value to match for sequence lookup")
    p.add_argument("--gene-id", help="Shortcut for --metadata-field gene_id --metadata-value VALUE")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int)
    p.add_argument("--out", type=Path, help="Output figure path")
    p.add_argument("--dpi", type=int, default=220)
    p.add_argument("--show", action="store_true")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--title")
    p.add_argument("--gene-name")
    p.add_argument("--base-labels", default="A,C,G,U")
    p.add_argument("--cmap", default="RdBu_r")
    p.add_argument("--center", type=float, default=0.0)
    p.add_argument("--vmin", type=float)
    p.add_argument("--vmax", type=float)
    p.add_argument("--logo-vlim", type=float)
    p.add_argument("--logo-font", default="DejaVu Sans")
    p.add_argument("--figsize", type=float, nargs=2, metavar=("WIDTH", "HEIGHT"))
    p.add_argument("--max-xticks", type=int, default=12)
    p.add_argument("--xtick-rotation", type=int, default=0)
    p.add_argument("--pad-atol", type=float, default=0.0)
    p.add_argument("--mean-center", action="store_true")
    p.add_argument("--no-trim-padding", action="store_true")
    p.add_argument("--no-logo", action="store_true")
    p.add_argument("--no-isoform", action="store_true")
    p.add_argument("--no-cbar", action="store_true")
    p.add_argument("--no-robust", action="store_true")
    p.add_argument("--no-symmetric", action="store_true")

    p = sub.add_parser(
        "slice-attribution-inputs",
        help="Write dataset sequences aligned to a DeepSHAP confidence partition",
    )
    p.add_argument("--dataset", required=True, help="Dataset bundle directory")
    p.add_argument("--attribution-dir", required=True, help="DeepSHAP output directory")
    p.add_argument("--out-dir", required=True, help="Output directory for aligned sequences")
    p.add_argument("--confidence", choices=["high", "low"], default="high")
    p.add_argument(
        "--all-channels",
        dest="all_channels",
        action="store_true",
        default=True,
        help="Keep every dataset channel (default; retained for compatibility)",
    )
    p.add_argument(
        "--base-channels-only",
        dest="all_channels",
        action="store_false",
        help="Write only A/C/G/U channels instead of all dataset channels",
    )

    p = sub.add_parser(
        "average-attributions",
        help="Combine aligned fold-level DeepSHAP or ISM attribution tensors",
    )
    p.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing fold0, fold1, ... subdirectories",
    )
    p.add_argument(
        "--input-file",
        help=(
            "Relative ISM attribution path inside each fold (default: deltas.npy)"
        ),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        help="Output directory (default: INPUT_DIR)",
    )
    p.add_argument(
        "--ism",
        action="store_true",
        help="Treat inputs as ISM and also write a nucleotide-channel-centered tensor",
    )
    p.add_argument(
        "--confidence",
        choices=["high", "low", "all"],
        help=(
            "Required DeepSHAP confidence subset; 'all' combines eligible high- "
            "and low-confidence rows; not used with --ism"
        ),
    )
    p.add_argument(
        "--dataset",
        type=Path,
        help="Required DeepSHAP dataset used to write aligned input sequences",
    )
    p.add_argument(
        "--all-channels",
        dest="all_channels",
        action="store_true",
        default=True,
        help="Keep every dataset channel (default; retained for compatibility)",
    )
    p.add_argument(
        "--base-channels-only",
        dest="all_channels",
        action="store_false",
        help="Write only A/C/G/U channels in the aligned sequence tensor",
    )
    p.add_argument(
        "--method",
        choices=["mean", "median", "conservative"],
        default="mean",
        help=(
            "ISM fold combination (default: mean); conservative selects the "
            "value closest to zero. DeepSHAP always uses mean"
        ),
    )
    p.add_argument(
        "--alignment",
        choices=["intersection", "union", "mode", "exact"],
        default="intersection",
        help=(
            "How fold-level DeepSHAP confidence memberships are combined: "
            "intersection (all folds), union (any fold), mode (more than the "
            "configured fold fraction), or exact (identical rows and order)"
        ),
    )
    p.add_argument(
        "--mode-threshold",
        type=float,
        default=0.5,
        help=(
            "For --alignment mode, require membership in strictly more than "
            "this fraction of folds (default: 0.5)"
        ),
    )
    p.add_argument(
        "--use-all-folds",
        action="store_true",
        help=(
            "After selecting high/low transcripts by fold membership, average "
            "their attribution from every eligible fold, including the opposite "
            "confidence partition"
        ),
    )
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--dtype", default="float32")

    p = sub.add_parser("codon-usage", help="Compute and plot CDS-position codon usage")
    p.add_argument("--data-dir", type=Path, required=True, help="Directory containing X.npy, metadata.json, schema.json")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory for tables, plots, and README")
    p.add_argument("--n-bins", type=int, default=20)
    p.add_argument("--plots", choices=["all", "none"], default="all")
    p.add_argument("--dpi", type=int, default=300)

    p = sub.add_parser("summarize-ism", help="Average and mean-center fold-level single-nucleotide ISM")
    p.add_argument("--input-dir", type=Path, required=True, help="Directory containing fold*/deltas.npy files")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory for averaged ISM arrays")
    p.add_argument("--dataset", type=Path, help="Optional dataset bundle used for IDs and projected scores")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--write-fold-std", action="store_true", help="Also write fold_std_deltas.npy")
    p.add_argument(
        "--write-projected",
        action="store_true",
        help="Also write centered scores projected onto reference bases; requires --dataset",
    )

    p = sub.add_parser("summarize-window-ism", help="Aggregate matching fold-level window-ISM tracks")
    p.add_argument("--input-dir", type=Path, required=True, help="Directory containing fold*/ window-ISM outputs")
    p.add_argument("--out-dir", type=Path, required=True, help="Directory for aggregated window-ISM arrays")
    p.add_argument("--dataset", type=Path, help="Optional dataset bundle used to validate and write sequence IDs")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--dtype", default="float32")

    p = sub.add_parser("summarize-codon-ism", help="Summarize codon-ISM mutation tables")
    p.add_argument("--mode", required=True, choices=["synonymous", "all-codons"])
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-bins", type=int, default=20)
    p.add_argument("--plots", choices=["all", "average-only", "folds-only", "none"], default="all")
    p.add_argument("--flip-sign", action="store_true")
    p.add_argument("--keep-input-position", action="store_true")
    p.add_argument("--dpi", type=int, default=300)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run the TranscriptML command-line interface.

    Args:
        argv: Optional argument vector to parse instead of ``sys.argv``. Pass
            ``None`` to use the process command-line arguments.
    """

    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "rbpnet":
        from transcriptml.rbpnet.cli import run_rbpnet_command

        run_rbpnet_command(args, parser)
        return
    if args.command == "init-run":
        from transcriptml.workflows import init_run

        out = init_run(args.workflow, args.out_dir, force=args.force)
        print(f"Wrote starter run configs to {out}")
        return
    if args.command == "models":
        from transcriptml.models.registry import list_models, model_default_params

        if args.models_command == "list":
            models = list_models()
            if args.json:
                print(json.dumps(models, indent=2))
            else:
                for name, config_cls in models.items():
                    print(f"{name}\t{config_cls}")
            return
        if args.models_command == "show":
            params = model_default_params(args.model)
            payload = {"name": args.model, "params": params}
            if args.json:
                print(json.dumps(payload, indent=2))
            else:
                print(args.model)
                for key, value in params.items():
                    print(f"{key}\t{value}")
            return
    if args.command == "param-count":
        from transcriptml.models.registry import count_model_parameters

        model_config = _resolve_param_count_model_config(args, parser)
        try:
            summary = count_model_parameters(model_config)
        except (ValueError, TypeError) as exc:
            parser.error(str(exc))
        if args.json:
            print(json.dumps(summary, indent=2))
        elif summary["non_trainable_params"] > 0:
            print(
                f"{summary['model']} ({summary['model_class']}): "
                f"{summary['total_params']:,} parameters "
                f"({summary['trainable_params']:,} trainable, "
                f"{summary['non_trainable_params']:,} non-trainable)"
            )
        else:
            print(
                f"{summary['model']} ({summary['model_class']}): "
                f"{summary['total_params']:,} parameters "
                f"({summary['trainable_params']:,} trainable)"
            )
        return
    if args.command == "cv":
        from transcriptml.workflows import find_fold_checkpoints, prepare_cv_fold

        if args.cv_command == "prepare-fold":
            config_path = prepare_cv_fold(
                dataset=args.dataset,
                base_config=args.base_config,
                cv_root=args.cv_root,
                fold=args.fold,
                model=args.model,
                n_folds=args.n_folds,
                seed=args.seed,
                val_offset=args.val_offset,
            )
            print(config_path)
            return
        if args.cv_command in {"create-chromosome-plan", "resolve-plan"}:
            from transcriptml.data.bundle import load_bundle
            from transcriptml.workflows import (
                create_chromosome_cv_plan,
                load_chromosome_cv_plan,
                resolve_chromosome_cv_plan,
                save_chromosome_cv_plan,
            )

            bundle = load_bundle(args.dataset, mmap_mode="r")
            if bundle.metadata is None:
                raise SystemExit("Dataset bundle has no metadata for chromosome CV")
            if args.cv_command == "create-chromosome-plan":
                plan = create_chromosome_cv_plan(
                    bundle.metadata,
                    n_folds=args.n_folds,
                    group_col=args.group_col,
                )
                output = save_chromosome_cv_plan(plan, args.output)
                print(output)
                return
            plan = load_chromosome_cv_plan(args.cv_plan)
            resolution = resolve_chromosome_cv_plan(
                plan, bundle.metadata, fold=args.fold
            )
            result = {
                "plan_id": plan.plan_id,
                "fold": resolution.fold,
                "validation_fold": resolution.validation_fold,
                "chromosomes": {
                    name: list(values) for name, values in resolution.groups.items()
                },
                "indices": resolution.indices,
            }
            if args.output:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                Path(args.output).write_text(
                    json.dumps(result, indent=2) + "\n", encoding="utf-8"
                )
                print(args.output)
            else:
                print(json.dumps(result, indent=2))
            return
        if args.cv_command == "ensemble-predict":
            from transcriptml.progress import log_progress
            from transcriptml.training.evaluation import evaluate_fold_checkpoints

            checkpoint_paths = find_fold_checkpoints(
                args.cv_root,
                checkpoint_name=args.checkpoint_name,
            )
            if not checkpoint_paths:
                raise SystemExit(
                    f"No fold*/model/{args.checkpoint_name} checkpoints found under {args.cv_root}"
                )
            log_progress(
                (
                    f"ensemble-predict: discovered {len(checkpoint_paths)} checkpoints "
                    f"under {args.cv_root}; "
                    f"scope={'fold test sets' if args.test_only else 'full dataset'}"
                )
            )
            evaluate_fold_checkpoints(
                checkpoint_paths,
                args.dataset,
                args.out_csv,
                batch_size=args.batch_size,
                device=args.device,
                test_only=args.test_only,
            )
            print(args.out_csv)
            return
    if args.command == "plot-ism":
        from transcriptml.plotting.single_nt_ism import plot_ism_from_args

        plot_ism_from_args(args)
        return
    if args.command == "slice-attribution-inputs":
        from transcriptml.interpret.deep_shap import slice_attribution_inputs

        output = slice_attribution_inputs(
            args.dataset,
            args.attribution_dir,
            args.out_dir,
            confidence=args.confidence,
            all_channels=args.all_channels,
        )
        print(output)
        return
    if args.command == "average-attributions":
        from transcriptml.analysis.attribution_average import (
            run_average_attributions_from_args,
        )

        if args.ism and args.confidence is not None:
            parser.error("average-attributions: --confidence cannot be used with --ism")
        if not args.ism and args.input_file is not None:
            parser.error("average-attributions: --input-file is only available with --ism")
        summary = run_average_attributions_from_args(args)
        for output in summary["outputs"].values():
            print(output)
        return
    if args.command == "codon-usage":
        from transcriptml.analysis.codon_usage import run_codon_usage_from_args

        run_codon_usage_from_args(args)
        return
    if args.command == "summarize-ism":
        from transcriptml.analysis.ism_summary import run_ism_summary_from_args

        run_ism_summary_from_args(args)
        return
    if args.command == "summarize-window-ism":
        from transcriptml.analysis.window_ism_summary import run_window_ism_summary_from_args

        run_window_ism_summary_from_args(args)
        return
    if args.command == "summarize-codon-ism":
        common = [
            "--out-dir",
            str(args.out_dir),
            "--n-bins",
            str(args.n_bins),
            "--plots",
            args.plots,
            "--dpi",
            str(args.dpi),
        ]
        if args.flip_sign:
            common.append("--flip-sign")
        if args.keep_input_position:
            common.append("--keep-input-position")
        try:
            if args.mode == "synonymous":
                from transcriptml.analysis.codon_ism_synonymous import main as summarize_synonymous

                fold_dirs = sorted(args.input_dir.glob("fold[0-9]*"))
                if not fold_dirs:
                    raise SystemExit(f"No fold directories found under {args.input_dir}")
                summarize_synonymous(["--fold-dirs", *[str(path) for path in fold_dirs], *common])
            else:
                from transcriptml.analysis.codon_ism_all import main as summarize_all

                summarize_all(["--input-dir", str(args.input_dir), *common])
        except ModuleNotFoundError as exc:
            missing = exc.name or "analysis dependency"
            raise SystemExit(f"Missing {missing}. {_analysis_install_message()}") from exc
        return
    if args.command == "build-mpra":
        from transcriptml.data.builders import build_mpra_dataset

        build_mpra_dataset(
            args.table,
            args.out_dir,
            sequence_col=args.sequence_col,
            target_col=args.target_col,
            id_col=args.id_col,
            length=args.length,
            metadata_cols=_csv_list(args.metadata_cols),
            split_col=args.split_col,
            delimiter=args.delimiter,
        )
        return
    if args.command == "build-saluki":
        from transcriptml.data.builders import build_saluki_dataset

        build_saluki_dataset(
            table_path=args.table,
            out_dir=args.out_dir,
            sequence_col=args.sequence_col,
            id_col=args.id_col,
            target_col=args.target_col,
            cds_positions_col=args.cds_positions_col,
            splice_positions_col=args.splice_positions_col,
            length=args.length,
            truncate_from=args.truncate_from,
            metadata_cols=_csv_list(args.metadata_cols),
            split_col=args.split_col,
            delimiter=args.delimiter,
        )
        return
    if args.command == "build-saluki-gtf":
        from transcriptml.data.builders import build_saluki_dataset_from_gtf

        build_saluki_dataset_from_gtf(
            gtf_path=args.gtf,
            fasta_path=args.fasta,
            out_dir=args.out_dir,
            targets_path=args.targets,
            target_col=args.target_col,
            target_id_col=args.target_id_col,
            length=args.length,
            truncate_from=args.truncate_from,
            mrna_only=args.mrna_only,
            include_stop_codon_in_cds=args.include_stop_codon_in_cds,
            metadata_cols=_csv_list(args.metadata_cols),
            split_col=args.split_col,
            delimiter=args.delimiter,
        )
        return
    if args.command == "train":
        from transcriptml.training.trainer import train_from_config

        train_from_config(
            args.config,
            cv_plan=args.cv_plan,
            fold=args.fold,
            dataset=args.dataset,
            output_dir=args.output_dir,
        )
        return
    if args.command == "evaluate":
        from transcriptml.progress import log_progress
        from transcriptml.training.evaluation import evaluate_checkpoint

        evaluate_paths = _resolve_evaluate_args(args, parser)
        result = evaluate_checkpoint(
            evaluate_paths["checkpoint"],
            evaluate_paths["dataset"],
            evaluate_paths.get("out_csv"),
            out_dir=evaluate_paths.get("out_dir"),
            split=args.split,
            batch_size=args.batch_size,
            device=args.device,
            save_profiles=args.save_profiles,
            calibration_bins=args.calibration_bins,
            enrichment_pseudocount=args.enrichment_pseudocount,
            representative_seed=args.representative_seed,
            representative_per_tier=args.representative_per_tier,
            representative_min_profile_count=args.representative_min_profile_count,
        )
        if "report_dir" in result:
            log_progress(f"evaluate: wrote RBPNet report to {result['report_dir']}")
            return
        non_summary_fields = {
            "predictions", "targets", "indices", "example_ids", "pi",
            "enrichment_logit", "depth_offsets", "replicate_names",
        }
        metrics = {k: v for k, v in result.items() if k not in non_summary_fields}
        summary_path = Path(evaluate_paths["out_csv"]).with_suffix(".summary.json")
        log_progress(f"evaluate: writing summary to {summary_path}")
        summary_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return

    from transcriptml.data.bundle import load_bundle
    from transcriptml.interpret.predictor import Predictor
    from transcriptml.progress import log_progress

    interpret_paths = _resolve_interpret_args(args, parser)
    checkpoint = interpret_paths["checkpoint"]
    dataset = interpret_paths["dataset"]
    out_dir = interpret_paths["out_dir"]

    log_progress(f"{args.command}: loading dataset {dataset}")
    bundle = load_bundle(
        dataset,
        mmap_mode="r"
        if args.command in {"codon-ism", "deep-shap", "window-ism", "region-ablation", "scan-legnet"}
        else None,
    )
    log_progress(f"{args.command}: loading checkpoint {checkpoint}")
    if args.command == "scan-legnet":
        from transcriptml.devices import resolve_device
        from transcriptml.models.registry import load_checkpoint

        resolved_device = resolve_device(args.device)
        model, checkpoint_data = load_checkpoint(checkpoint, map_location=resolved_device)
        model_config = checkpoint_data.get("model_config", {})
        if str(model_config.get("name", "")) != "legnet":
            raise ValueError("scan-legnet requires a checkpoint whose model_config.name is 'legnet'")
        model_params = dict(model_config.get("params") or {})
        if int(model_params.get("in_ch", 4)) != 4:
            raise ValueError("scan-legnet requires a LegNet checkpoint with in_ch=4")
        if int(model_params.get("output_dim", 1)) != 1:
            raise ValueError("scan-legnet requires a scalar-output LegNet checkpoint")
        predictor = Predictor(model, device=resolved_device, batch_size=args.batch_size)
    else:
        predictor = Predictor.from_checkpoint(checkpoint, device=args.device, batch_size=args.batch_size)
    cds_channel = _maybe_int(getattr(args, "cds_channel", None))
    if args.command == "ism":
        from transcriptml.interpret.ism import compute_ism, save_ism_result

        result = compute_ism(
            bundle.X,
            predictor,
            mutation_batch_size=args.mutation_batch_size,
            backend=args.backend,
            fast=args.fast,
        )
        save_ism_result(result, out_dir)
    elif args.command == "deep-shap":
        from transcriptml.interpret.deep_shap import ReferenceConfig, run_deep_shap

        run_deep_shap(
            bundle.X,
            predictor,
            out_dir,
            schema=bundle.schema,
            sequence_ids=bundle.ids,
            reference_config=ReferenceConfig(
                strategy=args.reference_strategy,
                n_references=args.n_references,
                seed=args.seed,
                preserve_initiation_codon=not args.recode_initiation_codon,
                preserve_terminal_stop_codon=not args.recode_terminal_stop,
                include_stop_codons=args.include_stop_codons,
                cds_channel=cds_channel,
            ),
            target=args.target,
            prediction_batch_size=args.batch_size,
            attribution_batch_size=args.attribution_batch_size,
            confidence_threshold=args.confidence_threshold,
            minimum_effect_size=args.minimum_effect_size,
            zero_atol=args.zero_atol,
            ig_points=args.ig_points,
            max_ig_points=args.max_ig_points,
            convergence_atol=args.convergence_atol,
            convergence_rtol=args.convergence_rtol,
            sequence_start=args.sequence_start,
            sequence_end=args.sequence_end,
            sequence_shard_index=args.sequence_shard_index,
            sequence_shards=args.sequence_shards,
            reference_predictions_format=args.reference_predictions_format,
            checkpoint=checkpoint,
            dataset=dataset,
        )
    elif args.command == "window-ism":
        from transcriptml.interpret.window_ism import compute_window_ism, save_window_ism_result

        result = compute_window_ism(
            bundle.X,
            predictor,
            window_size=args.window_size,
            stride=args.stride,
            n_ablations=args.n_ablations,
            seed=args.seed,
            mutation_batch_size=args.mutation_batch_size,
            backend=args.backend,
        )
        save_window_ism_result(
            result,
            out_dir,
            checkpoint=checkpoint,
            dataset=dataset,
            sequence_ids=bundle.ids,
        )
    elif args.command == "scan-legnet":
        from transcriptml.interpret.legnet_scan import save_legnet_scan_result, scan_legnet_windows

        result = scan_legnet_windows(
            bundle.X,
            predictor,
            window_size=args.window_size,
            stride=args.stride,
            regions=args.regions,
            schema=bundle.schema,
            sequence_ids=bundle.ids,
            metadata=bundle.metadata,
            cds_channel=cds_channel,
            batch_size=args.batch_size,
            save_sequences=args.save_sequences,
            storage_dir=out_dir,
        )
        save_legnet_scan_result(
            result,
            out_dir,
            checkpoint=checkpoint,
            dataset=dataset,
        )
    elif args.command == "codon-ism":
        from transcriptml.interpret.codon_ism import compute_codon_ism, mutation_table_writer, save_codon_ism_result

        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        if args.table_format == "csv":
            table_path = out_path / "mutations.csv"
        elif args.table_format == "parquet":
            table_path = out_path / "mutations.parquet"
        elif args.table_format == "arrow":
            table_path = out_path / "mutations.arrow"
        else:
            table_path = out_path / "mutations_npz"
        writer = mutation_table_writer(table_path, format=args.table_format, rows_per_shard=args.rows_per_shard)
        result = compute_codon_ism(
            bundle.X,
            predictor,
            schema=bundle.schema,
            cds_channel=cds_channel,
            mutation_policy=args.mutation_policy,
            include_stop_codons=not args.exclude_stop_codons,
            mutation_batch_size=args.mutation_batch_size,
            compute_position_scores=args.position_scores,
            writer=writer,
            collect=False,
            sequence_start=args.sequence_start,
            sequence_end=args.sequence_end,
            sequence_shard_index=args.sequence_shard_index,
            sequence_shards=args.sequence_shards,
        )
        save_codon_ism_result(result, out_dir, save_mutations=False)
    elif args.command == "region-ablation":
        from transcriptml.interpret.region_ablation import (
            RegionAblationConfig,
            region_ablation,
            save_region_ablation_result,
        )

        overrides = _resolve_region_ablation_overrides(args, parser)
        result = region_ablation(
            bundle.X,
            predictor,
            schema=bundle.schema,
            sequence_ids=bundle.ids,
            metadata=bundle.metadata,
            config=RegionAblationConfig(
                n_ablations=args.n_ablations,
                n_ablations_for=overrides,
                families=args.families,
                junction_densities=args.junction_densities,
                junction_density_quantiles=args.junction_density_quantiles,
                junction_counts=tuple(args.junction_counts),
                junction_min_spacing=args.junction_min_spacing,
                seed=args.seed,
            ),
            cds_channel=cds_channel,
            backend=args.backend,
            splice_channel=_maybe_int(args.splice_channel),
            reference_batch_size=args.batch_size,
            mutation_batch_size=args.mutation_batch_size,
            sequence_start=args.sequence_start,
            sequence_end=args.sequence_end,
            sequence_shard_index=args.sequence_shard_index,
            sequence_shards=args.sequence_shards,
            storage_dir=out_dir,
        )
        save_region_ablation_result(
            result,
            out_dir,
            checkpoint=checkpoint,
            dataset=dataset,
        )
    elif args.command == "motif-ablation":
        from transcriptml.interpret.ablation import motif_ablation, save_motif_ablation_result

        result = motif_ablation(
            bundle.X,
            predictor,
            motif=args.motif,
            n_scrambles=args.n_scrambles,
            strategy=args.strategy,
            seed=args.seed,
            region=args.region,
            schema=bundle.schema,
            cds_channel=cds_channel,
            mutation_batch_size=args.mutation_batch_size,
            backend=args.backend,
        )
        save_motif_ablation_result(result, out_dir)
    elif args.command == "motif-context":
        from transcriptml.interpret.context import motif_context_scan, save_motif_context_result

        result = motif_context_scan(
            bundle.X,
            predictor,
            motif=args.motif,
            window_size=args.window_size,
            context_width=args.context_width,
            n_motif_scrambles=args.n_scrambles,
            n_window_scrambles=args.n_window_scrambles,
            strategy=args.strategy,
            seed=args.seed,
            region=args.region,
            schema=bundle.schema,
            cds_channel=cds_channel,
            mutation_batch_size=args.mutation_batch_size,
            backend=args.backend,
        )
        save_motif_context_result(result, out_dir)
    elif args.command == "epistasis":
        from transcriptml.interpret.epistasis import motif_epistasis, save_epistasis_result

        result = motif_epistasis(
            bundle.X,
            predictor,
            motif=args.motif,
            motif2=args.motif2,
            n_scrambles=args.n_scrambles,
            strategy=args.strategy,
            seed=args.seed,
            skip_overlaps=not args.include_overlaps,
            max_pairs=args.max_pairs,
            region=args.region,
            schema=bundle.schema,
            cds_channel=cds_channel,
            mutation_batch_size=args.mutation_batch_size,
            backend=args.backend,
        )
        save_epistasis_result(result, out_dir)


if __name__ == "__main__":
    main()
