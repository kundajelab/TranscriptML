"""Test CLI argument parsing, experiment scoping, and backwards compatibility across Sherlock workflow scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

import pytest


SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _clean_env() -> dict[str, str]:
    drop_prefixes = (
        "DEEP_SHAP_",
        "REGION_",
        "MOTIF_",
        "SLURM_",
        "TRANSCRIPTML_",
        "EVAL_",
    )
    drop_keys = {
        "RUN_NAME",
        "RUN_PARENT_DIR",
        "RUN_ROOT",
        "DATASET_DIR",
        "BUNDLE_DIR",
        "PROCESSED_DIR",
        "WINDOW_PREFIX",
        "SELECTION_PREFIX",
        "CV_PLAN",
        "EXP_NAME",
        "EXPERIMENTS_DIR",
        "EXP_ROOT",
        "CV_ROOT",
        "SWEEP_ROOT",
        "SWEEP_TABLE",
        "INTERPRET_ROOT",
        "INTERPRET_DATASET_DIR",
        "TRAIN_OUTPUT_ROOT",
        "MODEL_DIR",
        "EVAL_DIR",
        "GENERATED_TRAIN_CONFIG",
        "ISM_OUT_DIR",
        "LEGNET_CHECKPOINT",
        "CV_MODEL",
        "BASE_TRAIN_CONFIG",
        "TRAIN_MODEL_OVERRIDE",
        "N_FOLDS",
        "FOLD",
        "SHARD",
    }
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(drop_prefixes) and k not in drop_keys
    }


def test_saluki_legacy_and_multi_experiment_cli(tmp_path: Path):
    work = tmp_path / "scripts"
    work.mkdir()
    for name in (
        "submit_train_eval_cv.sh",
        "train_eval_cv_fold.sh",
        "submit_ism_by_fold.sh",
        "ism_by_fold.sh",
        "submit_deep_shap.sh",
        "run_deep_shap.sh",
    ):
        shutil.copyfile(SCRIPTS / name, work / name)
        subprocess.run(["bash", "-n", str(work / name)], check=True)

    run_root = tmp_path / "run_root"
    dataset_dir = run_root / "data" / "saluki"
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "X.npy").touch()

    default_cfg = work / "example_train_config.json"
    shutil.copyfile(SCRIPTS / "example_train_config.json", default_cfg)

    cnn_cfg = tmp_path / "saluki_cnn.json"
    cnn_cfg.write_text(
        json.dumps(
            {
                "dataset": "placeholder",
                "output_dir": "placeholder",
                "model": {"name": "saluki_cnn", "params": {"filters": 32}},
            }
        ),
        encoding="utf-8",
    )

    (work / "sherlock_config.sh").write_text(
        f"RUN_ROOT={shlex.quote(str(run_root))}\n"
        f"source {shlex.quote(str(SCRIPTS / 'sherlock_config.sh'))}\n"
        "setup_transcriptml_env() { _resolve_cv_model_from_config; }\n"
        'transcriptml() { printf "%s\\n" "$@"; }\n'
        'sbatch() { printf "SBATCH:%s\\n" "$@"; printf "ENV_EXP=%s\\nENV_CV=%s\\nENV_CFG=%s\\nENV_MODEL=%s\\n" "${EXP_NAME}" "${CV_ROOT}" "${BASE_TRAIN_CONFIG}" "${CV_MODEL}"; }\n',
        encoding="utf-8",
    )

    env = _clean_env()

    # 1. Legacy single-model workflow (no --exp)
    legacy = subprocess.run(
        ["bash", str(work / "submit_train_eval_cv.sh")],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
    )
    assert legacy.returncode == 0, legacy.stderr
    lines = legacy.stdout.splitlines()
    assert lines[0] == "SBATCH:--array=0-9"
    assert f"ENV_CV={run_root}/cv10" in lines
    assert f"ENV_CFG={run_root}/cv10/config_snapshot/base_train_config.json" in lines
    assert "ENV_MODEL=saluki_exact" in lines

    # 2. Multi-experiment workflow with --exp and relative --train-config
    # (even when SLURM_SUBMIT_DIR is inherited from an Open OnDemand session)
    ood_env = {**env, "SLURM_SUBMIT_DIR": "/var/www/ood/apps/sys/dashboard"}
    exp_sub = subprocess.run(
        [
            "bash",
            "scripts/submit_train_eval_cv.sh",
            "--exp",
            "cnn_v1",
            "--train-config",
            "saluki_cnn.json",
            "--n-folds",
            "5",
        ],
        cwd=tmp_path,
        env=ood_env,
        text=True,
        capture_output=True,
    )
    assert exp_sub.returncode == 0, exp_sub.stderr
    exp_lines = exp_sub.stdout.splitlines()
    assert exp_lines[0] == "SBATCH:--array=0-4"
    expected_exp_root = run_root / "experiments" / "cnn_v1"
    expected_snapshot = expected_exp_root / "config_snapshot" / "base_train_config.json"
    assert expected_snapshot.is_file()
    assert f"ENV_EXP=cnn_v1" in exp_lines
    assert f"ENV_CV={expected_exp_root}/cv10" in exp_lines
    assert f"ENV_CFG={expected_snapshot}" in exp_lines
    assert "ENV_MODEL=saluki_cnn" in exp_lines

    # 3. Interpretation worker with --exp scopes checkpoint and output to experiment
    ckpt = expected_exp_root / "cv10" / "fold2" / "model" / "best.pt"
    ckpt.parent.mkdir(parents=True)
    ckpt.touch()
    ism_res = subprocess.run(
        ["bash", str(work / "ism_by_fold.sh"), "--exp", "cnn_v1", "2"],
        env=env,
        text=True,
        capture_output=True,
    )
    assert ism_res.returncode == 0, ism_res.stderr
    ism_args = ism_res.stdout.splitlines()
    assert ism_args[0] == "ism"
    assert ism_args[ism_args.index("--checkpoint") + 1] == str(ckpt)
    assert ism_args[ism_args.index("--dataset") + 1] == str(dataset_dir)
    assert ism_args[ism_args.index("--out-dir") + 1] == f"{expected_exp_root}/interpret/ism/fold2"


def test_mpra_and_rbpnet_experiment_scoping(tmp_path: Path):
    # Test MPRA config scoping
    mpra_work = tmp_path / "mpra"
    mpra_work.mkdir()
    shutil.copyfile(SCRIPTS / "mpra" / "ism_by_fold.sh", mpra_work / "ism_by_fold.sh")
    mpra_root = tmp_path / "mpra_run"
    (mpra_root / "data" / "mpra").mkdir(parents=True)
    (mpra_root / "data" / "mpra" / "X.npy").touch()
    mpra_ckpt = mpra_root / "experiments" / "legnet_alt" / "cv10" / "fold1" / "model" / "best.pt"
    mpra_ckpt.parent.mkdir(parents=True)
    mpra_ckpt.touch()

    (mpra_work / "mpra_config.sh").write_text(
        f"RUN_ROOT={shlex.quote(str(mpra_root))}\n"
        f"source {shlex.quote(str(SCRIPTS / 'mpra' / 'mpra_config.sh'))}\n"
        "setup_transcriptml_env() { :; }\n"
        'transcriptml() { printf "%s\\n" "$@"; }\n',
        encoding="utf-8",
    )

    mpra_res = subprocess.run(
        ["bash", str(mpra_work / "ism_by_fold.sh"), "--exp", "legnet_alt", "1"],
        env=_clean_env(),
        text=True,
        capture_output=True,
    )
    assert mpra_res.returncode == 0, mpra_res.stderr
    mpra_args = mpra_res.stdout.splitlines()
    assert mpra_args[mpra_args.index("--checkpoint") + 1] == str(mpra_ckpt)
    assert mpra_args[mpra_args.index("--dataset") + 1] == f"{mpra_root}/data/mpra"
    assert mpra_args[mpra_args.index("--out-dir") + 1] == f"{mpra_root}/experiments/legnet_alt/interpret/ism/fold1"

    # Test RBPNet config scoping
    rbp_work = tmp_path / "rbpnet"
    rbp_work.mkdir()
    shutil.copyfile(SCRIPTS / "rbpnet" / "eval_cv_fold.sh", rbp_work / "eval_cv_fold.sh")
    rbp_root = tmp_path / "rbp_run"
    (rbp_root / "data" / "rbpnet").mkdir(parents=True)
    (rbp_root / "data" / "rbpnet" / "config.json").write_text("{}", encoding="utf-8")
    rbp_ckpt = rbp_root / "experiments" / "profile_only" / "cv" / "fold0" / "model" / "best.pt"
    rbp_ckpt.parent.mkdir(parents=True)
    rbp_ckpt.touch()

    (rbp_work / "rbpnet_config.sh").write_text(
        f"RUN_ROOT={shlex.quote(str(rbp_root))}\n"
        f"source {shlex.quote(str(SCRIPTS / 'rbpnet' / 'rbpnet_config.sh'))}\n"
        "setup_transcriptml_env() { :; }\n"
        'transcriptml() { printf "%s\\n" "$@"; }\n',
        encoding="utf-8",
    )

    rbp_res = subprocess.run(
        ["bash", str(rbp_work / "eval_cv_fold.sh"), "--exp", "profile_only", "--eval-split", "val", "0"],
        env=_clean_env(),
        text=True,
        capture_output=True,
    )
    assert rbp_res.returncode == 0, rbp_res.stderr
    rbp_args = rbp_res.stdout.splitlines()
    assert rbp_args[rbp_args.index("--checkpoint") + 1] == str(rbp_ckpt)
    assert rbp_args[rbp_args.index("--dataset") + 1] == f"{rbp_root}/data/rbpnet"
    assert rbp_args[rbp_args.index("--out-dir") + 1] == f"{rbp_root}/experiments/profile_only/cv/evaluation/fold0/val"


def test_run_config_preserves_cli_overrides_across_compute_node_resourcing(tmp_path: Path):
    work = tmp_path / "scripts"
    work.mkdir()
    for name in (
        "submit_train_eval_cv.sh",
        "train_eval_cv_fold.sh",
        "submit_motif_ablation_all_folds.sh",
        "motif_ablation_all_folds.sh",
        "example_train_config.json",
        "example_saluki_v3_train_config.json",
    ):
        shutil.copyfile(SCRIPTS / name, work / name)

    run_root = tmp_path / "dataset_run"
    (run_root / "data" / "saluki").mkdir(parents=True)
    (run_root / "data" / "saluki" / "X.npy").touch()
    shared_interp = tmp_path / "All_seqs"
    shared_interp.mkdir()
    (shared_interp / "X.npy").touch()

    run_cfg = tmp_path / "override_run_config.sh"
    run_cfg.write_text(
        f"RUN_ROOT={shlex.quote(str(run_root))}\n"
        f"INTERPRET_DATASET_DIR={shlex.quote(str(shared_interp))}\n"
        'EXP_NAME="default_from_run_config"\n'
        'CV_MODEL="saluki_exact"\n'
        f"BASE_TRAIN_CONFIG={shlex.quote(str(work / 'example_train_config.json'))}\n"
        'N_FOLDS="10"\n'
        'MOTIF_ABLATION_SPECS=("custom_motif|AUGCAUG")\n',
        encoding="utf-8",
    )

    (work / "sherlock_config.sh").write_text(
        f"source {shlex.quote(str(SCRIPTS / 'sherlock_config.sh'))}\n"
        "setup_transcriptml_env() { _resolve_cv_model_from_config; }\n"
        'transcriptml() { printf "%s\\n" "$@"; }\n'
        'sbatch() {\n'
        '  python3 -c "import json, os; keys = [\n'
        "    'TRANSCRIPTML_RUN_CONFIG', 'TRANSCRIPTML_CLI_LOCKED_VARS', 'RUN_ROOT',\n"
        "    'EXP_NAME', 'EXP_ROOT', 'CV_ROOT', 'INTERPRET_ROOT', 'INTERPRET_DATASET_DIR',\n"
        "    'CV_MODEL', 'BASE_TRAIN_CONFIG', 'N_FOLDS'\n"
        '  ]; print(\'EXPORTED_JSON:\' + json.dumps({k: os.environ.get(k, \'\') for k in keys}))"\n'
        '}\n',
        encoding="utf-8",
    )

    # Pass CLI overrides BEFORE --config to verify order-independence as well as compute-node re-sourcing
    sub = subprocess.run(
        [
            "bash",
            str(work / "submit_train_eval_cv.sh"),
            "--exp",
            "saluki_v3",
            "--train-config",
            str(work / "example_saluki_v3_train_config.json"),
            "--n-folds",
            "2",
            "--config",
            str(run_cfg),
        ],
        cwd=tmp_path,
        env=_clean_env(),
        text=True,
        capture_output=True,
    )
    assert sub.returncode == 0, sub.stderr
    exported_line = next(line for line in sub.stdout.splitlines() if line.startswith("EXPORTED_JSON:"))
    exported = json.loads(exported_line.split("EXPORTED_JSON:", 1)[1])

    expected_exp_root = run_root / "experiments" / "saluki_v3"
    expected_snapshot = expected_exp_root / "config_snapshot" / "base_train_config.json"
    assert exported["EXP_NAME"] == "saluki_v3"
    assert exported["CV_MODEL"] == "saluki_denovo_motif"
    assert exported["N_FOLDS"] == "2"
    assert exported["BASE_TRAIN_CONFIG"] == str(expected_snapshot)
    assert expected_snapshot.is_file()

    # Simulate compute-node execution where SLURM exports env (including TRANSCRIPTML_RUN_CONFIG)
    # and re-sources sherlock_config.sh with NO CLI flags.
    for fold in range(2):
        ckpt = expected_exp_root / "cv10" / f"fold{fold}" / "model" / "best.pt"
        ckpt.parent.mkdir(parents=True)
        ckpt.touch()

    worker_env = {**_clean_env(), **exported}
    motif_worker = subprocess.run(
        ["bash", str(work / "motif_ablation_all_folds.sh")],
        cwd=tmp_path,
        env=worker_env,
        text=True,
        capture_output=True,
    )
    assert motif_worker.returncode == 0, motif_worker.stderr
    margs = motif_worker.stdout.splitlines()
    # Both folds ran (N_FOLDS=2 preserved, not clobbered back to 10)
    assert margs.count("motif-ablation") == 2
    assert f"{expected_exp_root}/cv10/fold0/model/best.pt" in margs
    assert f"{expected_exp_root}/cv10/fold1/model/best.pt" in margs
    # Bash array MOTIF_ABLATION_SPECS from TRANSCRIPTML_RUN_CONFIG still loaded on compute node!
    assert "AUGCAUG" in margs
    assert f"{expected_exp_root}/interpret/motif_ablation/custom_motif/fold0" in margs
    assert str(shared_interp) in margs


def test_edited_run_root_and_shared_interpret_dataset_preserved_under_exp(tmp_path: Path):
    work = tmp_path / "scripts"
    work.mkdir()
    for name in ("submit_motif_ablation_all_folds.sh", "motif_ablation_all_folds.sh"):
        shutil.copyfile(SCRIPTS / name, work / name)

    v3_parent = tmp_path / "v3"
    custom_run_root = v3_parent / "Calu3_Finkel"
    (custom_run_root / "data" / "saluki").mkdir(parents=True)
    shared_all_seqs = v3_parent / "All_seqs"
    shared_all_seqs.mkdir(parents=True)
    (shared_all_seqs / "X.npy").touch()

    for fold in range(2):
        ckpt = custom_run_root / "experiments" / "saluki_v3" / "cv10" / f"fold{fold}" / "model" / "best.pt"
        ckpt.parent.mkdir(parents=True)
        ckpt.touch()

    # Edit RUN_NAME, RUN_ROOT (without touching RUN_PARENT_DIR), and INTERPRET_DATASET_DIR
    # directly inside the copied sherlock_config.sh, matching the documented workflow.
    real_cfg = (SCRIPTS / "sherlock_config.sh").read_text(encoding="utf-8")
    edited_cfg = (
        real_cfg.replace(
            'RUN_NAME="${RUN_NAME:-RDC_TTDB_All_SalukiExact}"',
            'RUN_NAME="${RUN_NAME:-Calu3_Finkel}"',
            1,
        )
        .replace(
            'RUN_ROOT="${RUN_ROOT:-${RUN_PARENT_DIR}/${RUN_NAME}}"',
            f'RUN_ROOT="${{RUN_ROOT:-{v3_parent}/${{RUN_NAME}}}}"',
            1,
        )
        .replace(
            'INTERPRET_DATASET_DIR="${INTERPRET_DATASET_DIR:-${DATASET_DIR}}"',
            f'INTERPRET_DATASET_DIR="${{INTERPRET_DATASET_DIR:-{shared_all_seqs}}}"',
            1,
        )
        .replace(
            'N_FOLDS="${N_FOLDS:-10}"',
            'N_FOLDS="${N_FOLDS:-2}"',
            1,
        )
    )
    edited_cfg += (
        "\nMOTIF_ABLATION_SPECS=(\"PRE|UGUA[A|U|C]AUA\")\n"
        "setup_transcriptml_env() { :; }\n"
        'transcriptml() { printf "%s\\n" "$@"; }\n'
    )
    (work / "sherlock_config.sh").write_text(edited_cfg, encoding="utf-8")

    res = subprocess.run(
        ["bash", str(work / "motif_ablation_all_folds.sh"), "--exp", "saluki_v3"],
        cwd=tmp_path,
        env=_clean_env(),
        text=True,
        capture_output=True,
    )
    assert res.returncode == 0, res.stderr
    args = res.stdout.splitlines()
    assert f"{custom_run_root}/experiments/saluki_v3/cv10/fold0/model/best.pt" in args
    assert f"{custom_run_root}/experiments/saluki_v3/interpret/motif_ablation/PRE/fold0" in args
    assert args[args.index("--dataset") + 1] == str(shared_all_seqs)


def test_all_scripts_syntax_akundaje_partition_and_submit_mkdir():
    sh_files = sorted(SCRIPTS.rglob("*.sh"))
    assert sh_files
    for sh_file in sh_files:
        subprocess.run(["bash", "-n", str(sh_file)], check=True)
        text = sh_file.read_text(encoding="utf-8")
        for line in text.splitlines():
            if line.startswith("#SBATCH --partition="):
                partitions = {p.strip() for p in line.split("=", 1)[1].split(",")}
                assert "gpu" not in partitions, f"{sh_file} still requests gpu partition: {line}"
        if sh_file.name.startswith("submit_"):
            assert re.search(r"mkdir\s+-p\b[^\n]*\bslurm_output\b", text), (
                f"{sh_file} is missing mkdir -p ... slurm_output"
            )

    expected_models = {
        "example_train_config.json": "saluki_exact",
        "example_convolution_universe_train_config.json": "convolution_universe",
        "example_saluki_v3_train_config.json": "saluki_denovo_motif",
    }
    for fname, model_name in expected_models.items():
        payload = json.loads((SCRIPTS / fname).read_text(encoding="utf-8"))
        assert payload["model"]["name"] == model_name
        assert payload["monitor"] == ["val_loss", "val_pearson"]
