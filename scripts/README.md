# Sherlock Scripts

These scripts are intentionally Sherlock-specific and deliberately small. For a new run, keep the cloned TranscriptML repo clean, copy the full `scripts/` directory to a run/work directory, edit the copied config files there, and submit jobs from the copied scripts.

## Files

- `sherlock_config.sh`: per-run shell config after you copy `scripts/`; set paths, runtime backend, fold count, motifs, and runtime knobs in the copied file.
- `example_train_config.json`: default `saluki_exact` (`saluki_v2`) base training config with `"monitor": ["val_loss", "val_pearson"]`. The training scripts replace `dataset` and `output_dir` in generated configs.
- `example_convolution_universe_train_config.json`: `convolution_universe` (`ribonn_style_v1`) base training config with `"monitor": ["val_loss", "val_pearson"]`.
- `example_saluki_v3_train_config.json`: `saluki_denovo_motif` (`saluki_v3`) base training config with `"monitor": ["val_loss", "val_pearson"]`.
- `build_saluki_gtf.sh`: builds a Saluki-style dataset bundle with `transcriptml build-saluki-gtf`.
- `mpra_endogenous_fusion.py`: builds one Saluki-6 bundle containing GTF-derived endogenous transcripts and MPRA inserts embedded in a labeled reporter construct.
- `train_eval_split.sh` and `submit_train_eval_split.sh`: train and evaluate one predefined train/validation/test split from the dataset bundle.
- `train_eval_cv_fold.sh` and `submit_train_eval_cv.sh`: 10-fold CV as a SLURM job array, one job per fold.
- `make_saluki_hparam_grid.py`, `submit_hparam_sweep_cv.sh`, and `hparam_sweep_cv_combo.sh`: generate or consume a hyperparameter table and run one CV sweep combo per SLURM array task.
- `summarize_hparam_sweep.py`: aggregate completed sweep combo/fold summaries into `${SWEEP_ROOT}/sweep_summary.tsv`.
- `ism_by_fold.sh` and `submit_ism_by_fold.sh`: single-nucleotide ISM, one job per trained fold.
- `run_deep_shap.sh` and `submit_deep_shap.sh`: reference-aware DeepLIFT/SHAP, optionally sharded within each trained fold.
- `codon_ism_by_fold.sh` and `submit_codon_ism_by_fold.sh`: synonymous codon ISM, one job per trained fold.
- `all_codon_ism_shard_by_fold.sh` and `submit_all_codon_ism_shard_by_fold.sh`: all-codon ISM across a unified `N_FOLDS * CODON_ISM_SHARDS_PER_FOLD` SLURM job array (`akundaje` partition).
- `region_ablation_by_fold.sh` and `submit_region_ablation_by_fold.sh`: all-family Saluki region and exon-junction density ablations, one job per fold.
- `region_ablation_custom_by_fold.sh` and `submit_region_ablation_custom_by_fold.sh`: custom subset of Saluki region ablations (e.g., `3utr_shuffle`), one job per fold.
- `motif_ablation_by_fold.sh`, `submit_motif_ablation_by_fold.sh`, `motif_ablation_all_folds.sh`, and `submit_motif_ablation_all_folds.sh`: 3-prime UTR (or configured region) motif ablations, either one job per fold or all folds in a single job.
- `motif_epistasis_by_fold.sh`, `submit_motif_epistasis_by_fold.sh`, `motif_epistasis_all_folds.sh`, and `submit_motif_epistasis_all_folds.sh`: motif epistasis across the configured motif-pair list.
- `mpra/`: MPRA 3-prime UTR insert workflows for building 4-channel LegNet input, training LegNet, and running single-nucleotide ISM. See `mpra/README.md`.
- `rbpnet/`: **experimental** eCLIP preprocessing, scan/selection/bundle construction, immutable balanced chromosome CV planning, RBPNet training, and structured scientific evaluation per chromosome fold. See `rbpnet/README.md`.

> **Experimental RBPNet status:** Every RBPNet/eCLIP stage is minimally tested.
> The workflow has only been confirmed to preprocess data successfully and train
> reasonable models on PUM2 eCLIP data, and it needs substantially more
> validation than the other TranscriptML workflows.

## Configure A Run

All job scripts source `scripts/sherlock_config.sh` before doing work. For a
normal run, edit the copied config values and ignore the internal helper code.
The important knobs are paths, your conda environment, and a few run settings.

From a clean TranscriptML checkout, copy the full scripts directory to a run/work directory:

```bash
TRANSCRIPTML_REPO="/home/users/isvock/TranscriptML"
RUN_WORKDIR="/scratch/users/isvock/transcriptml_runs/human_kdeg_saluki_exact"

mkdir -p "${RUN_WORKDIR}"
cp -R "${TRANSCRIPTML_REPO}/scripts" "${RUN_WORKDIR}/scripts"
cd "${RUN_WORKDIR}"
```

### What To Edit In `sherlock_config.sh`

Edit the copied `scripts/sherlock_config.sh`, not the one in the clean repo.
For the usual "clean repo in home/OAK, copied scripts in scratch" setup, set
these values:

```bash
# /scratch/users/isvock/transcriptml_runs/human_kdeg_saluki_exact/scripts/sherlock_config.sh

# 1. TranscriptML checkout and Apptainer runtime.
# Set TRANSCRIPTML_REPO because these copied scripts live outside the repo.
RUNTIME_BACKEND="apptainer"
APPTAINER_IMAGE="${OAK}/isvock/containers/transcriptml-deps_v1.sif"
TRANSCRIPTML_REPO="${OAK}/isvock/software/TranscriptML"

# 2. Input files and column names for build_saluki_gtf.sh.
GTF="${OAK}/isvock/genomes/Hsap/MANE_SELECT.GRCh38.v1.4.refseq.gtf"
FASTA="${OAK}/isvock/genomes/Hsap/hg38.fa"
TARGETS="/scratch/users/isvock/rna_decay/targets.csv"
TARGET_ID_COL="transcript_id"
TARGET_COL="log_kdeg_w"
SPLIT_COL=""
SALUKI_TRUNCATE_FROM="5prime"
SALUKI_MRNA_ONLY="0"

# 3. Output directories for this run.
RUN_NAME="Calu3_Finkel"
RUN_PARENT_DIR="/scratch/users/isvock/RNAStability/RDC_Cells/v3"
RUN_ROOT="${RUN_PARENT_DIR}/${RUN_NAME}"
DATASET_DIR="${RUN_ROOT}/data/saluki"
# Point INTERPRET_DATASET_DIR to a shared full-transcriptome bundle (e.g. All_seqs),
# or leave as ${DATASET_DIR} to interpret on the training bundle.
INTERPRET_DATASET_DIR="${RUN_PARENT_DIR}/All_seqs"
EXP_NAME=""
EXPERIMENTS_DIR="${RUN_ROOT}/experiments"
# When EXP_NAME is set (via sherlock_config.sh or --exp NAME), EXP_ROOT is
# ${EXPERIMENTS_DIR}/${EXP_NAME}; otherwise EXP_ROOT defaults to ${RUN_ROOT}.
TRAIN_OUTPUT_ROOT="${EXP_ROOT}/train_eval"
CV_ROOT="${EXP_ROOT}/cv10"
INTERPRET_ROOT="${EXP_ROOT}/interpret"

# 4. Runtime choices.
N_FOLDS="10"
CV_SEED="42"
CV_MODEL="saluki_exact"
DEVICE="cuda"
```

What each group means:

| Variable(s) | When to change |
| --- | --- |
| `RUNTIME_BACKEND`, `APPTAINER_IMAGE` | Defaults to `RUNTIME_BACKEND="apptainer"` and `APPTAINER_IMAGE="${OAK}/isvock/containers/transcriptml-deps_v1.sif"`. Each job copies the `.sif` to `$L_SCRATCH_JOB` (controlled by `STAGE_SIF_TO_LSCRATCH=1`) and runs isolated with `--cleanenv` and job-local caches. Set `RUNTIME_BACKEND=conda` to fall back to the legacy Conda environment. |
| `TRANSCRIPTML_REPO`, `TRANSCRIPTML_SRC_TAR`, `CODE_SNAPSHOT_ENABLED` | Clean TranscriptML checkout used to stage `src/` into `$L_SCRATCH_JOB` without rebuilding the container. By default (`CODE_SNAPSHOT_ENABLED=1`), `submit_*.sh` creates a content-addressed `<1 MB` tarball under `${EXP_ROOT}/code_snapshot/` at submission time so queued jobs stay frozen if you keep editing code. Set `TRANSCRIPTML_SRC_TAR` to pin a pre-built release tarball. |
| `STAGE_DATASET_TO_LSCRATCH`, `JOB_START_JITTER_MAX`, `CODON_ISM_MAX_CONCURRENT` | Controls deduplicated dataset bundle staging (`X.npy`/`y.npy`) to `$L_SCRATCH_JOB` (default `1`), random `0–15s` array startup jitter, and default array concurrency caps (`20` for hyperparameter sweeps, DeepSHAP, and sharded all-codon ISM). |
| `CONDA_ENV`, `SHERLOCK_CONDA_ROOT` | Used only when `RUNTIME_BACKEND="conda"`. |
| `GTF`, `FASTA`, `TARGETS` | Set these to your annotation GTF, genome FASTA, and target table. |
| `TARGET_ID_COL`, `TARGET_COL`, `SPLIT_COL`, `METADATA_COLS` | Match these to columns in `TARGETS`. Leave `SPLIT_COL=""` if your target table does not already define train/val/test splits. |
| `SALUKI_LENGTH`, `SALUKI_TRUNCATE_FROM`, `SALUKI_MRNA_ONLY` | Set the encoded width, which end is removed from overlength transcripts (`5prime` for legacy behavior or `3prime` to retain the 5-prime end; short transcripts are always padded on the right), and whether `build_saluki_gtf.sh` passes `--mrna-only` (`0/1`, `false/true`, or `no/yes`). |
| `RUN_NAME`, `RUN_PARENT_DIR`, `RUN_ROOT` | Pick a dataset/project run name and scratch/OAK parent directory (`RUN_ROOT` defaults to `${RUN_PARENT_DIR}/${RUN_NAME}`). Either `RUN_PARENT_DIR` or `RUN_ROOT` can be edited directly without being overwritten by `--exp`. |
| `EXP_NAME`, `EXPERIMENTS_DIR`, `EXP_ROOT` | Optional experiment namespace for training and interpreting multiple models on the same dataset in parallel. When `EXP_NAME` is set (or `--exp NAME` is passed on the CLI), `EXP_ROOT` becomes `${RUN_ROOT}/experiments/${EXP_NAME}`. When `EXP_NAME` is empty, `EXP_ROOT` defaults to `${RUN_ROOT}` (the legacy single-model layout). |
| `DATASET_DIR`, `INTERPRET_DATASET_DIR`, `TRAIN_OUTPUT_ROOT`, `CV_ROOT`, `INTERPRET_ROOT` | `DATASET_DIR` defaults to `${RUN_ROOT}/data/saluki` (shared across experiments). `INTERPRET_DATASET_DIR` defaults to `${DATASET_DIR}` and tracks `--dataset` unless pointed to a shared interpretation bundle (e.g., `All_seqs`), which is preserved across `--exp` runs. `TRAIN_OUTPUT_ROOT`, `CV_ROOT`, `SWEEP_ROOT`, and `INTERPRET_ROOT` default to subdirectories under `${EXP_ROOT}`. |
| `SWEEP_TABLE`, `SWEEP_ROOT`, `SWEEP_MAX_CONCURRENT`, `SWEEP_SKIP_COMPLETED` | Hyperparameter sweep controls. By default the sweep table is `scripts/saluki_hparams.tsv`, outputs go under `${EXP_ROOT}/hparam_sweep`, and completed folds are skipped on rerun. |
| `N_FOLDS`, `CV_SEED`, `CV_VAL_OFFSET`, `CV_MODEL`, `EVAL_SPLIT` | Change these if you do not want the default 10-fold CV behavior or model name. |
| `MODEL_DIR`, `EVAL_DIR`, `GENERATED_TRAIN_CONFIG`, `TRAIN_SEED`, `REQUIRE_SPLIT_FILE` | Optional controls for `train_eval_split.sh`. By default it writes under `${TRAIN_OUTPUT_ROOT}` and requires `${DATASET_DIR}/splits.json`. |
| `PRED_BATCH_SIZE`, `MUTATION_BATCH_SIZE`, `DEVICE` | Runtime controls for GPU/CPU and prediction/perturbation batch sizes (defaults: `PRED_BATCH_SIZE=128`, `MUTATION_BATCH_SIZE=128`, `DEVICE=cuda`). |
| `DEEP_SHAP_REFERENCE_STRATEGY`, `DEEP_SHAP_N_REFERENCES`, `DEEP_SHAP_SEED`, `DEEP_SHAP_TARGET` | DeepSHAP reference distribution, sampling, reproducibility, and model-output target. |
| `DEEP_SHAP_CONFIDENCE_THRESHOLD`, `DEEP_SHAP_MINIMUM_EFFECT_SIZE`, `DEEP_SHAP_ZERO_ATOL` | Directional-consistency classification and near-zero/effect-size controls. |
| `DEEP_SHAP_IG_POINTS`, `DEEP_SHAP_MAX_IG_POINTS`, `DEEP_SHAP_CONVERGENCE_ATOL`, `DEEP_SHAP_CONVERGENCE_RTOL` | Local integrated-gradients quadrature and summation-to-delta convergence controls. |
| `DEEP_SHAP_RUN_NAME`, `DEEP_SHAP_OUT_ROOT`, `DEEP_SHAP_CHECKPOINT_NAME` | DeepSHAP output label/root and fold checkpoint filename. Use a distinct run name for each configuration. |
| `DEEP_SHAP_SEQUENCE_SHARDS`, `DEEP_SHAP_MAX_CONCURRENT`, `DEEP_SHAP_ATTRIBUTION_BATCH_SIZE` | Number of sequence shards per fold, optional SLURM array concurrency cap, and attribution pair batch size (defaults to `20`). |
| `DEEP_SHAP_REFERENCE_PREDICTIONS_FORMAT`, `DEEP_SHAP_CDS_CHANNEL` | Optional per-reference table (`none`, `csv`, or `parquet`) and CDS-channel override. |
| `DEEP_SHAP_INCLUDE_STOP_CODONS`, `DEEP_SHAP_RECODE_INITIATION_CODON`, `DEEP_SHAP_RECODE_TERMINAL_STOP` | Saluki codon-reference opt-ins; each accepts `0/1`, `false/true`, or `no/yes`. |
| `REGION_ABLATION_N`, `REGION_JUNCTION_COUNTS`, `REGION_JUNCTION_MIN_SPACING`, `REGION_ABLATION_SEED`, `REGION_ABLATION_BACKEND` | Universal region-ablation replicate count, fixed-count junction grid, soft spacing target, deterministic seed, and backend (`transcriptml` by default, or `tangermeme`). |
| `REGION_ABLATION_N_FOR` | Optional Bash array of `FAMILY=COUNT` overrides; a zero count disables that family. |
| `REGION_ABLATION_DISABLED` | Custom workflow only: optional Bash array of family names to disable. |
| `REGION_ABLATION_FAMILIES`, `REGION_ABLATION_CUSTOM_RUN_NAME` | Custom workflow subset (default `3utr_shuffle,junction_density`) and output run name (default `custom`). |
| `REGION_JUNCTION_DENSITIES`, `REGION_JUNCTION_DENSITY_QUANTILES` | Comma-separated CDS junctions/kb and/or quantiles in [0,1]. Empty lists default to quantile 0.1. |
| `MOTIF_REGION` | Region for motif ablation and epistasis jobs. Defaults to `3utr`; use `5utr`, `cds`, `3utr`, or leave empty for whole-transcript analyses. |
| `MOTIF_ABLATION_SPECS`, `MOTIF_EPISTASIS_SPECS` | Edit only when running motif ablation or motif epistasis with a custom motif list. |

You normally do not need to edit:

- `_TRANSCRIPTML_SCRIPT_DIR`, `SCRIPT_CONFIG_DIR`, `_TRANSCRIPTML_REPO_CANDIDATE`, or `TRANSCRIPTML_CLI_LOCKED_VARS`: internal path discovery and CLI-override locking for the copied scripts.
- `TRANSCRIPTML_RUN_CONFIG`: optional advanced override file. Prefer editing the copied `scripts/sherlock_config.sh` directly. When `TRANSCRIPTML_RUN_CONFIG` (or `--config FILE`) is used, CLI overrides (`--exp`, `--model`, `--train-config`, `--set`, and snapshotted `BASE_TRAIN_CONFIG`) are automatically locked across compute-node re-sourcing while Bash arrays (`MOTIF_ABLATION_SPECS`, `REGION_ABLATION_N_FOR`, `REGION_ABLATION_DISABLED`) still load on the worker node.
- `parse_motif_ablation_spec`, `parse_motif_epistasis_spec`, or `setup_transcriptml_env`: helper functions used by the job scripts.

Then edit the copied `scripts/example_train_config.json` for model and training hyperparameters. For example, a smaller fast pass could use:

```json
{
  "dataset": "SCRIPT_OVERWRITES_THIS_FROM_DATASET_DIR",
  "output_dir": "SCRIPT_OVERWRITES_THIS_OUTPUT_DIR",
  "model": {"name": "saluki_exact", "params": {"seq_depth": 6, "filters": 32}},
  "batch_size": 64,
  "epochs": 10,
  "learning_rate": 0.001,
  "gradient_clip_norm": 0.5,
  "patience": 3,
  "monitor": ["val_loss", "val_pearson"],
  "device": "auto",
  "mmap_mode": "r",
  "seed": 42
}
```

For the script workflows, leave `dataset` and `output_dir` as placeholders in `scripts/example_train_config.json`. `train_eval_split.sh` and `train_eval_cv_fold.sh` both generate a per-run train config and overwrite those two fields. If you edit those two keys in the copied base config, the script-generated configs still replace them. Edit them only when running `transcriptml train` directly outside these workflows.

Training early stopping can monitor one metric or a list of metrics. With
`"monitor": ["val_loss", "val_pearson"]`, an epoch counts as improved if the
validation loss decreases or the validation Pearson correlation increases.

### Alternative Loss Functions

The training scripts preserve any `loss` block you add to the copied
`scripts/example_train_config.json`. `dataset` and `output_dir` are still
overwritten by `train_eval_split.sh` and `train_eval_cv_fold.sh`; the loss
configuration is not overwritten.

TranscriptML uses ordinary unweighted MSE when the config has no `loss` block.
To train with weighted MSE, first make sure the target table column named by
`TARGET_COL` is the scalar target you want to predict, usually `log_kdeg`.
Then make sure the weight or standard-error column is written to bundle
metadata:

```bash
# scripts/sherlock_config.sh
TARGET_COL="log_kdeg"

# Leave METADATA_COLS empty to keep all non-target target-table columns, or list
# the exact columns you need.
METADATA_COLS="log_kdeg_se,split"
```

If your target table already contains the final per-transcript weights, add a
`weight_col` loss block to `scripts/example_train_config.json`:

```json
{
  "loss": {
    "name": "weighted_mse",
    "weight_col": "log_kdeg_weight",
    "min_weight": 0.01,
    "max_weight": 100.0
  }
}
```

If your target table contains a standard error for `log_kdeg`, use `se_col`
instead. TranscriptML derives weights as `1 / (se^2 + eps)` and clips them to
avoid extreme influence from tiny or huge uncertainty estimates:

```json
{
  "loss": {
    "name": "weighted_mse",
    "se_col": "log_kdeg_se",
    "eps": 1e-8,
    "min_weight": 0.01,
    "max_weight": 100.0
  }
}
```

To train with the binomial count likelihood, the target table must contain one
row per transcript with total reads, new reads, and pulse duration in hours.
The model output is interpreted as natural-log `kdeg`, and the likelihood uses
`new_reads ~ Binomial(total_reads, 1 - exp(-kdeg * pulse_hours))`.

```bash
# scripts/sherlock_config.sh
TARGET_COL="log_kdeg"
METADATA_COLS="total_reads,new_reads,pulse_hours,split"
```

Keeping `TARGET_COL="log_kdeg"` is recommended because it writes `y.npy` for
Pearson/MSE reporting, even though `binomial_nll` trains from the count columns.
Then add this to `scripts/example_train_config.json`:

```json
{
  "loss": {
    "name": "binomial_nll",
    "total_reads_col": "total_reads",
    "new_reads_col": "new_reads",
    "pulse_hours_col": "pulse_hours"
  }
}
```

After changing `METADATA_COLS` or any target-table columns, rerun the dataset
build job before submitting training jobs:

```bash
mkdir -p slurm_output
sbatch scripts/build_saluki_gtf.sh
bash scripts/submit_train_eval_split.sh
# or
bash scripts/submit_train_eval_cv.sh
```

## Build The Dataset

Submit the data processing job (create `slurm_output/` first when calling `sbatch` directly; all `submit_*.sh` wrappers create `slurm_output/` automatically):

```bash
cd /scratch/users/isvock/transcriptml_runs/human_kdeg_saluki_exact
mkdir -p slurm_output
sbatch scripts/build_saluki_gtf.sh
```

Submit `sbatch` commands from the run directory that contains the copied
`scripts/` directory. The job scripts use SLURM's submit directory to find the
matching copied `scripts/sherlock_config.sh`.

This writes the bundle under `${DATASET_DIR}`, including `X.npy`, `y.npy`, `ids.txt`, `schema.json`, and sidecar metadata.

### Fuse Endogenous And MPRA Examples

`mpra_endogenous_fusion.py` accepts the same kinds of endogenous and MPRA tables as the two dedicated builders, plus a tab-delimited reporter construct containing `5utr`, `orf`, `3utr.1`, and `3utr.2` rows. The MPRA insert is placed between the two 3-prime UTR segments and the complete reporter is encoded as Saluki-6 input.

```bash
python scripts/mpra_endogenous_fusion.py \
  --endogenous-table endogenous_targets.csv \
  --gtf annotation.gtf \
  --fasta genome.fa \
  --endogenous-target-col log_kdeg \
  --mpra-table mpra.csv \
  --mpra-sequence-col utr_insert \
  --mpra-target-col log_kdeg \
  --mpra-id-col variant_id \
  --construct fastUTR_BTV_construct.txt \
  --out-dir fused_saluki
```

Use `--endogenous-split-col` and `--mpra-split-col` to merge predefined splits, and the corresponding `--*-metadata-cols` or `--*-delimiter` options when needed. Bundle IDs are prefixed with `endogenous:` or `mpra:`, and `metadata.json` records `data_source` for source-specific evaluation. The two target columns are concatenated unchanged, so they must already use comparable units, direction, and transformation.

If you want to train from a target-table split column, set `SPLIT_COL` in the
copied `scripts/sherlock_config.sh` before building the dataset. The split
column values should include `train`, `val` or `validation`, and `test`. The
builder writes those row assignments to `${DATASET_DIR}/splits.json`, and
`transcriptml train` uses that file automatically.

## Train And Evaluate One Predefined Split

Use this workflow when the dataset bundle already has a `splits.json`, for
example because you built it from a target table with `SPLIT_COL="split"`.

```bash
cd /scratch/users/isvock/transcriptml_runs/human_kdeg_saluki_exact
bash scripts/submit_train_eval_split.sh
```

This submits one SLURM job. It writes:

```text
${TRAIN_OUTPUT_ROOT}/train_config.json
${MODEL_DIR}/best.pt
${EVAL_DIR}/test_predictions.csv
${EVAL_DIR}/test_predictions.summary.json
```

For cross-validation, use the CV workflow below. It writes fold-specific
bundles and train configs from one built dataset bundle, so you do not need to
make separate run directories or target tables for each fold.

## Train And Evaluate 10-Fold CV

Submit one training/evaluation job per fold:

```bash
bash scripts/submit_train_eval_cv.sh
```

Each fold writes:

```text
${CV_ROOT}/fold0/dataset/splits.json
${CV_ROOT}/fold0/train_config.json
${CV_ROOT}/fold0/model/best.pt
${CV_ROOT}/fold0/eval/test_predictions.csv
${CV_ROOT}/fold0/eval/test_predictions.summary.json
```

The fold split is deterministic from `CV_SEED`. For fold `i`, fold `i` is the
test split, fold `i + CV_VAL_OFFSET` modulo `N_FOLDS` is validation, and the
remaining folds are training.

## Running Multiple Models In Parallel On One Dataset

All `submit_*.sh` and worker scripts accept command-line options so you can use `sherlock_config.sh` as a shared dataset-level base config and launch multiple model experiments in parallel without editing `sherlock_config.sh` between submissions.

When you pass `--exp <name>` (or `-e <name>`), outputs are scoped under `${RUN_ROOT}/experiments/<name>` while the dataset bundle at `${DATASET_DIR}` (`${RUN_ROOT}/data/saluki`) remains shared:

```text
${RUN_ROOT}/
├── data/saluki/                              # Built once per dataset
└── experiments/
    ├── saluki_mse/
    │   ├── config_snapshot/base_train_config.json
    │   ├── cv10/
    │   ├── train_eval/
    │   └── interpret/
    ├── saluki_weighted/
    │   ├── config_snapshot/base_train_config.json
    │   ├── cv10/
    │   └── interpret/
    └── saluki_cnn/
        ├── config_snapshot/base_train_config.json
        ├── cv10/
        └── interpret/
```

When `--exp` is omitted (and `EXP_NAME` is empty), `EXP_ROOT` defaults to `${RUN_ROOT}`, preserving the single-model layout (`${RUN_ROOT}/cv10`, `${RUN_ROOT}/interpret`, etc.).

### Example Parallel Workflow

```bash
# 1. Build the dataset once using sherlock_config.sh defaults
mkdir -p slurm_output
sbatch scripts/build_saluki_gtf.sh

# 2. Submit multiple model trainings in parallel (each snapshots its train config at submit time)
bash scripts/submit_train_eval_cv.sh --exp saluki_v2       --model saluki_exact         --train-config scripts/example_train_config.json
bash scripts/submit_train_eval_cv.sh --exp ribonn_style_v1 --model convolution_universe --train-config scripts/example_convolution_universe_train_config.json
bash scripts/submit_train_eval_cv.sh --exp saluki_v3       --model saluki_denovo_motif  --train-config scripts/example_saluki_v3_train_config.json

# 3. Submit interpretation workflows for any trained experiment via --exp
bash scripts/submit_motif_ablation_all_folds.sh      --exp saluki_v3
bash scripts/submit_deep_shap.sh                     --exp saluki_v3 --deep-shap-strategy 3utr-mono
bash scripts/submit_region_ablation_custom_by_fold.sh --exp saluki_v3 --region-families 3utr_shuffle --region-custom-run-name 3utr_shuffle
```

### Supported CLI Flags

Run any script with `--help` to see all options:

- `-e, --exp, --experiment NAME`: Scope `EXP_ROOT` to `${RUN_ROOT}/experiments/NAME` (and derive `CV_ROOT`, `TRAIN_OUTPUT_ROOT`, `SWEEP_ROOT`, and `INTERPRET_ROOT` from `EXP_ROOT`).
- `-c, --train-config FILE`: Base JSON training config. Unless `--model` or `CV_MODEL` is explicitly overridden, `CV_MODEL` is automatically read from `model.name` in this config, and the file is snapshotted into `${EXP_ROOT}/config_snapshot/base_train_config.json` at submission time so queued jobs are unaffected by later file edits.
- `-m, --model NAME`: Override `CV_MODEL` (or single-split model name) from the CLI.
- `-d, --dataset, --dataset-dir DIR`: Override `DATASET_DIR` (and `INTERPRET_DATASET_DIR` unless set separately).
- `--interpret-dataset-dir DIR`: Override `INTERPRET_DATASET_DIR`.
- `-r, --run-root DIR` / `--run-name NAME`: Override `RUN_ROOT` or `RUN_NAME`.
- `--cv-root DIR`, `--interpret-root DIR`, `--train-output-root DIR`, `--sweep-root DIR`: Override individual output directories.
- `--deep-shap-strategy NAME`, `--deep-shap-run-name NAME`, `--deep-shap-out-root DIR`: DeepSHAP overrides.
- `--region-custom-run-name NAME`, `--region-families LIST`, `--motif-region REGION`: Region and motif ablation overrides.
- `--config, --run-config FILE`: Source an additional shell config file.
- `-s, --set KEY=VALUE` (repeatable): Override any variable in `sherlock_config.sh` (e.g., `-s N_FOLDS=5 -s PRED_BATCH_SIZE=256`).

## Hyperparameter Sweep CV

Use this when you want one SLURM job per hyperparameter combo, with all CV
folds run sequentially inside that job.

Generate a starter table, or provide your own CSV/TSV with one row per combo:

```bash
python scripts/make_saluki_hparam_grid.py --preset smoke --out scripts/saluki_hparams.tsv
```

Sweep-table columns can be top-level training config fields such as
`learning_rate`, `batch_size`, `epochs`, `patience`, or `weight_decay`; Saluki
model params such as `filters`, `dropout`, and `kernel_size`; or dotted config
paths such as `model.params.filters`. Values are parsed as JSON when possible,
so arrays and booleans can be written as `[64,96,128]` and `true`.

Submit the sweep:

```bash
bash scripts/submit_hparam_sweep_cv.sh
```

Each SLURM array task writes one combo under `${SWEEP_ROOT}`:

```text
${SWEEP_ROOT}/sweep_table.tsv
${SWEEP_ROOT}/combo_0000/hparams.json
${SWEEP_ROOT}/combo_0000/fold0/train_config.json
${SWEEP_ROOT}/combo_0000/fold0/model/summary.json
${SWEEP_ROOT}/combo_0000/fold0/eval/test_predictions.summary.json
${SWEEP_ROOT}/combo_0000/combo_summary.json
${SWEEP_ROOT}/sweep_summary.tsv
```

To refresh the aggregate table after manual edits or partial reruns:

```bash
python scripts/summarize_hparam_sweep.py --sweep-root "${SWEEP_ROOT}"
```

## Run ISM

After CV finishes:

```bash
bash scripts/submit_ism_by_fold.sh
```

Outputs go to:

```text
${INTERPRET_ROOT}/ism/fold0/
${INTERPRET_ROOT}/ism/fold1/
...
```

## Run DeepLIFT/SHAP

After CV finishes, submit reference-aware Tangermeme DeepLIFT/SHAP for every
fold:

```bash
bash scripts/submit_deep_shap.sh
```

The default uses 20 full-transcript mononucleotide shuffles and writes:

```text
${INTERPRET_ROOT}/deep_shap/full-mono/fold0/
${INTERPRET_ROOT}/deep_shap/full-mono/fold1/
...
```

Set `DEEP_SHAP_REFERENCE_STRATEGY` to `full-dinuc`, a 5-prime/3-prime UTR
strategy, or a CDS codon strategy. Set `DEEP_SHAP_RUN_NAME` when comparing
multiple settings for the same strategy so runs cannot overwrite one another.

For large transcript datasets, split each fold into independent sequence
shards and optionally cap concurrent jobs:

```bash
DEEP_SHAP_SEQUENCE_SHARDS=10 \
DEEP_SHAP_MAX_CONCURRENT=20 \
bash scripts/submit_deep_shap.sh
```

This submits `N_FOLDS * DEEP_SHAP_SEQUENCE_SHARDS` tasks. Task indices are
mapped deterministically to folds and shards, with outputs under
`${DEEP_SHAP_OUT_ROOT}/foldN/shardM/`. With one shard, outputs are written
directly under `${DEEP_SHAP_OUT_ROOT}/foldN/`. Each shard retains global
sequence indices, so its attribution rows remain unambiguously aligned to the
source bundle.

To run one fold or fold/shard interactively through the same worker:

```bash
bash scripts/run_deep_shap.sh 3       # fold 3, unsharded
bash scripts/run_deep_shap.sh 3 7     # fold 3, shard 7 when shards > 1
```

## Run Region Ablation

```bash
bash scripts/submit_region_ablation_by_fold.sh
```

The all-family workflow runs all ten families: eight sequence controls, the
fixed-count `junction_scatter` grid, and the CDS-only `junction_density` sweep.
It defaults to 100 replicates, fixed counts `1,5,10,...,50`, and one density
target at the input dataset's 10th percentile. Outputs go to
`${INTERPRET_ROOT}/region_ablation/fold*/`.

Configure a sweep in the copied `sherlock_config.sh` or `TRANSCRIPTML_RUN_CONFIG`:

```bash
REGION_JUNCTION_DENSITIES="0,2,5"
REGION_JUNCTION_DENSITY_QUANTILES="0.1,0.5,0.9"
REGION_JUNCTION_MIN_SPACING=25
REGION_ABLATION_N_FOR=("cds_synonymous=250")
```

Both lists are additive; explicit densities alone do not add the default quantile.
The all-family wrapper rejects disabled families and zero replicate overrides.
For a custom subset, use:

```bash
REGION_ABLATION_FAMILIES=3utr_shuffle,junction_density \
REGION_ABLATION_CUSTOM_RUN_NAME=utr_and_density \
bash scripts/submit_region_ablation_custom_by_fold.sh
```

Custom outputs go to
`${INTERPRET_ROOT}/region_ablation_custom/${REGION_ABLATION_CUSTOM_RUN_NAME}/fold*/`.
The custom workflow also accepts `REGION_ABLATION_DISABLED` and zero replicate
counts. Positive overrides must refer to selected, enabled families. Set Bash
array overrides in the sourced configuration file, rather than environment variables.
Use a distinct run name when changing the custom experiment.

Density targets use nearest-integer counts (ties up), capped at CDS length minus
one, and random layouts with a soft minimum spacing. Zero clears CDS junctions;
UTR junctions remain intact. Quantiles include zero densities and use the entire
input coding population, independently of selected shards or training splits.

## Run Synonymous Codon ISM

```bash
bash scripts/submit_codon_ism_by_fold.sh
```

The script uses:

```bash
--mutation-policy synonymous-only
--exclude-stop-codons
--table-format npz
```

Outputs go to `${INTERPRET_ROOT}/codon_ism/fold*/`.

## Run Sharded All-Codon ISM

```bash
bash scripts/submit_all_codon_ism_shard_by_fold.sh
```

This submits one unified SLURM job array of `N_FOLDS * ${CODON_ISM_SHARDS_PER_FOLD:-10}` tasks (capped at `${CODON_ISM_MAX_CONCURRENT:-20}` concurrent tasks when set). Each task maps `SLURM_ARRAY_TASK_ID` deterministically to `(FOLD, SHARD_INDEX)` and runs all-codon ISM on a contiguous transcript shard using:

```bash
--mutation-policy all
--table-format npz
--sequence-shard-index "${SHARD_INDEX}"
--sequence-shards "${CODON_ISM_SHARDS_PER_FOLD:-10}"
```

Outputs go to `${INTERPRET_ROOT}/all_codon_ism/fold*/shard*/`.

## Run Motif Ablations

The default motif list in `sherlock_config.sh` includes 14 3-prime UTR regulatory and control motifs: PRE (`UGUA[A|U|C]AUA`), `ARE_heptamer` (`UAUUUAU`), eight miRNA 7mer-m8 seed targets (`let-7`, `miR-16`, `miR-19`, `miR-17`, `miR-29`, `miR-130`, `miR-92a`, `miR-181a`), `GRE` (`UGUUUGUUUGU`), `PCBP_Crich` (`CCCUCCC`), and two random sequence controls (`random_ctl1`, `random_ctl2`). Sherlock motif jobs default to `MOTIF_REGION="3utr"`, so only motif instances fully inside the 3-prime UTR are analyzed. Set `MOTIF_REGION=""`, `5utr`, or `cds` in the copied `sherlock_config.sh` to change this.

To run one SLURM job per fold:

```bash
bash scripts/submit_motif_ablation_by_fold.sh
```

To run all folds sequentially in one job:

```bash
bash scripts/submit_motif_ablation_all_folds.sh
```

Outputs go to `${INTERPRET_ROOT}/motif_ablation/<motif_label>/fold*/`.

To make one box-and-points summary plot per fold after motif ablations finish,
run this in an environment with NumPy and Matplotlib:

```bash
python scripts/plot_motif_ablation_effects.py \
  "${INTERPRET_ROOT}/motif_ablation" \
  --out-dir "${INTERPRET_ROOT}/motif_ablation/plots" \
  --ylim -0.45 0.45
```

The plotting script reads each
`${INTERPRET_ROOT}/motif_ablation/<motif_label>/fold*/effects.npy` file and
writes one figure per fold.

## Run Motif Epistasis

The default motif-pair list includes same-motif pairs (`PRE_PRE`, `ARE_ARE`) and `PRE_ARE`. Like motif ablations, Sherlock epistasis jobs use `MOTIF_REGION="3utr"` by default.

To run one SLURM job per fold:

```bash
bash scripts/submit_motif_epistasis_by_fold.sh
```

To run all folds sequentially in one job:

```bash
bash scripts/submit_motif_epistasis_all_folds.sh
```

Outputs go to `${INTERPRET_ROOT}/motif_epistasis/<pair_label>/fold*/`.

## Common Tweaks

Change the ablation motif list in the copied `scripts/sherlock_config.sh`:

```bash
MOTIF_ABLATION_SPECS=(
  "PRE|UGUA[A|U|C]AUA"
  "ARE_nonamer|UUAUUUAUU"
  "GGACU|GGACU"
  "let7_7mer_m8|CUACCUC"
  "miR16_7mer_m8|UGCUGCU"
)
```

Change epistasis pairs in the copied `scripts/sherlock_config.sh`:

```bash
MOTIF_EPISTASIS_SPECS=(
  "PRE_ARE|UGUA[A|U|C]AUA|UUAUUUAUU"
  "PRE_PRE|UGUA[A|U|C]AUA|"
)
```

The motif syntax supports `A/C/G/U/T`, `N` wildcards, and bracket alternatives like `UGUA[A|U|C]AUA`. In motif specs, top-level `|` characters separate fields; `|` characters inside bracket alternatives stay part of the motif.
