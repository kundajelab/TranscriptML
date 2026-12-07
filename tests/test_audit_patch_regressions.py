from __future__ import annotations

import csv
import inspect
import json
from pathlib import Path
from unittest import mock

import numpy as np
import pysam
import pytest
import torch

from transcriptml.data.builders import build_saluki_dataset_from_gtf
from transcriptml.data.bundle import DatasetBundle, save_bundle
from transcriptml.data.controls import (
    apply_sequence_controls_array,
    normalize_sequence_control_config,
)
from transcriptml.data.encoding import decode_rna_one_hot, encode_saluki_transcript
from transcriptml.data.genomics import extract_transcript_records
from transcriptml.data.region_edits import region_bounds
from transcriptml.interpret import deep_shap as deep_shap_mod
from transcriptml.interpret.codon_ism import codon_alternates, find_cds_codon_starts
from transcriptml.interpret.deep_shap import (
    ReferenceConfig,
    ReferenceGenerator,
    _TargetPredictor,
    compute_deep_shap_attributions,
    evaluate_references,
)
from transcriptml.interpret.predictor import Predictor
from transcriptml.interpret.region_ablation import RegionAblationConfig, region_ablation
from transcriptml.models.registry import load_checkpoint
from transcriptml.models.saluki_denovo_motif import DeNovoMotifScannerBranch, SalukiDeNovoMotif
from transcriptml.models.cnn import SmallCNN
from transcriptml.rbpnet.bundle import RBPNetBundleConfig, make_rbpnet_bundle
from transcriptml.rbpnet.coordinates import Exon, Transcript
from transcriptml.rbpnet.dataset import RBPNetDataset
from transcriptml.rbpnet.experiment import ProcessedECLIPDataset
from transcriptml.rbpnet.preprocessing import PipelineConfig, Sample, preprocess_eclip
from transcriptml.rbpnet.selection import SelectionConfig, load_selection_manifest, select_regions
from transcriptml.rbpnet.signals import ExonBinIndex, create_signal_store, extract_bam_to_store
from transcriptml.rbpnet.windows import WindowScanConfig, scan_windows
from transcriptml.training.evaluation import evaluate_model
from transcriptml.training.losses import RegressionMSELoss
from transcriptml.training.trainer import (
    TrainConfig,
    _monitor_improved,
    _monitor_names,
    _select_splits,
    _update_best_metrics,
    train_model,
)
from transcriptml.workflows.cv import prepare_cv_fold


def _encode_saluki6(seq: str, cds_positions: list[int], length: int = 64) -> np.ndarray:
    return encode_saluki_transcript(
        seq,
        length=length,
        cds_positions=cds_positions,
        splice_positions=[],
    ).astype(np.float32)


def test_trainer_reloads_best_pt_before_test_evaluation(tmp_path: Path):
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    X = np.zeros((24, 4, 24), dtype=np.float32)
    bases = rng.integers(0, 4, size=(24, 24))
    X[np.arange(24)[:, None], bases, np.arange(24)[None, :]] = 1.0
    y = rng.normal(0.0, 1.0, size=24).astype(np.float32)
    bundle = DatasetBundle(
        X=X,
        y=y,
        ids=[f"seq_{i}" for i in range(24)],
        schema="rna4",
        splits={"train": list(range(16)), "val": [16, 17, 18, 19], "test": [20, 21, 22, 23]},
    )

    out_dir = tmp_path / "run"
    # High LR + tiny data guarantees epoch-to-epoch divergence between best.pt and last.pt
    cfg = TrainConfig(
        dataset="unused",
        output_dir=str(out_dir),
        model={"name": "small_cnn", "params": {"in_ch": 4, "n_filters": 8}},
        batch_size=4,
        epochs=6,
        learning_rate=0.25,
        patience=10,
        monitor="val_loss",
        seed=11,
        device="cpu",
        progress=False,
    )
    res = train_model(bundle, cfg)
    best_model, _ = load_checkpoint(out_dir / "best.pt")
    expected = evaluate_model(best_model, bundle, indices=[20, 21, 22, 23], batch_size=4, device="cpu", progress=False)

    assert res["summary"]["test_mse"] == pytest.approx(expected["loss"], abs=1e-6)
    assert res["summary"]["test_pearson"] == pytest.approx(expected["pearson"], abs=1e-6)
    with (out_dir / "test_predictions.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    preds_csv = np.array([float(r["prediction"]) for r in rows], dtype=np.float32)
    np.testing.assert_allclose(preds_csv, expected["predictions"], atol=1e-6)
    # Returned in-memory model should also match best.pt
    returned_eval = evaluate_model(res["model"], bundle, indices=[20, 21, 22, 23], batch_size=4, device="cpu", progress=False)
    np.testing.assert_allclose(returned_eval["predictions"], expected["predictions"], atol=1e-6)


def test_multi_monitor_updates_best_ever_independently_without_ratchet():
    monitors = _monitor_names(["val_loss", "val_pearson"])
    best: dict[str, float | None] = {m: None for m in monitors}

    # Reproduce real Agarwal_saluki_utr3_motif/fold0 epochs 147 -> 149 -> 150
    imp147, vals147 = _monitor_improved({"val_loss": 0.4355, "val_pearson": 0.7523}, monitors, best)
    assert imp147
    best = _update_best_metrics(best, vals147, monitors)
    assert best == {"val_loss": 0.4355, "val_pearson": 0.7523}

    # Epoch 149: Pearson sets new record, loss worsens -> checkpoint accepted, but val_loss best stays 0.4355!
    imp149, vals149 = _monitor_improved({"val_loss": 0.4592, "val_pearson": 0.7528}, monitors, best)
    assert imp149
    best = _update_best_metrics(best, vals149, monitors)
    assert best == {"val_loss": 0.4355, "val_pearson": 0.7528}

    # Epoch 150: strictly worse than ep 147 on BOTH metrics -> MUST NOT count as improvement!
    imp150, vals150 = _monitor_improved({"val_loss": 0.4514, "val_pearson": 0.7510}, monitors, best)
    assert not imp150
    assert best == {"val_loss": 0.4355, "val_pearson": 0.7528}


def test_saluki_denovo_motif_warmup_never_saves_branch_scale_zero_as_best(tmp_path: Path):
    torch.manual_seed(5)
    X = np.stack(
        [_encode_saluki6("AAAAUGGCUGAAUAAGGGCUACCUCAAAUUUGGGCCC", [3, 6, 9, 12], 64) for _ in range(12)],
        axis=0,
    ).astype(np.uint8)
    y = np.linspace(-1.0, 1.0, 12, dtype=np.float32)
    bundle = DatasetBundle(
        X=X,
        y=y,
        ids=[f"tx_{i}" for i in range(12)],
        schema="saluki6",
        splits={"train": list(range(8)), "val": [8, 9], "test": [10, 11]},
    )
    cfg = TrainConfig(
        dataset="unused",
        output_dir=str(tmp_path / "warmup_run"),
        model={
            "name": "saluki_denovo_motif",
            "params": {
                "filters": 8,
                "kernel_size": 3,
                "num_layers": 1,
                "gate_mode": "none",
                "motif_channels": 8,
                "stem_kernels": [5],
                "compose_kernel_size": 3,
                "warmup_start_epoch": 2,
                "warmup_end_epoch": 4,
            },
        },
        batch_size=4,
        epochs=5,
        learning_rate=1e-3,
        device="cpu",
        progress=False,
    )
    res = train_model(bundle, cfg)
    assert res["summary"]["best_epoch"] >= 4
    loaded, _ = load_checkpoint(tmp_path / "warmup_run" / "best.pt")
    assert float(loaded.branch_scale.item()) == pytest.approx(1.0)


def test_saluki_denovo_motif_pos_local_normalizes_by_occupied_bases_and_respects_hooks_and_trunk_aux():
    torch.manual_seed(0)
    branch = DeNovoMotifScannerBranch(
        gate_mode="pos_local",
        motif_channels=8,
        stem_kernels=(5,),
        compose_kernel_size=3,
        gate_hidden_dim=8,
    ).eval()

    # 1. Pure poly-U 3' UTR of length 20 and 200 -> local_short and local_long U-fraction must be 1.0 everywhere inside UTR!
    for u3_len in (20, 200):
        seq = "AAAAUGGCUGAAUAA" + ("U" * u3_len)
        x = torch.from_numpy(_encode_saluki6(seq, [3, 6, 9, 12], length=512)).unsqueeze(0)
        captured: dict[str, torch.Tensor] = {}

        def _cap(_m, inp, _out):
            captured["ctx"] = inp[0].detach()

        handle = branch.gate_conv1.register_forward_hook(_cap)
        try:
            with torch.no_grad():
                branch.forward_features(x)
        finally:
            handle.remove()

        ctx = captured["ctx"]  # (1, 17, L_crop); last 8 channels are local_short (9:13) and local_long (13:17)
        halo = branch.rf_halo
        u_short = ctx[0, 9 + 3, halo : halo + u3_len]
        u_long = ctx[0, 13 + 3, halo : halo + u3_len]
        torch.testing.assert_close(u_short, torch.ones_like(u_short), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(u_long, torch.ones_like(u_long), atol=1e-5, rtol=1e-5)

    # 2. Forward hook on any submodule disables micro-bucketing at B=20, L=1024
    x_big = torch.stack(
        [
            torch.from_numpy(_encode_saluki6("AAAAUGGCUGAAUAA" + "ACGU" * (10 + i), [3, 6, 9, 12], length=1024))
            for i in range(20)
        ],
        dim=0,
    )
    seen_batches: list[int] = []
    h = branch.stem_conv.register_forward_hook(lambda _m, inp, _o: seen_batches.append(int(inp[0].shape[0])))
    try:
        with torch.no_grad():
            branch.forward_features(x_big)
    finally:
        h.remove()
    assert seen_batches == [20]

    # 3. trunk_aux_weight is honored when decouple_trunk_grad=True
    m0 = SalukiDeNovoMotif(
        filters=6, kernel_size=3, num_layers=1, gate_mode="none", motif_channels=8,
        stem_kernels=(5,), compose_kernel_size=3, augment_shift=0,
        decouple_trunk_grad=True, trunk_aux_weight=0.0, diversity_weight=0.0,
        l1_readout_weight=0.0, l2_readout_weight=0.0, warmup_start_epoch=0, warmup_end_epoch=0,
    )
    m2 = SalukiDeNovoMotif(
        filters=6, kernel_size=3, num_layers=1, gate_mode="none", motif_channels=8,
        stem_kernels=(5,), compose_kernel_size=3, augment_shift=0,
        decouple_trunk_grad=True, trunk_aux_weight=2.0, diversity_weight=0.0,
        l1_readout_weight=0.0, l2_readout_weight=0.0, warmup_start_epoch=0, warmup_end_epoch=0,
    )
    m2.load_state_dict(m0.state_dict())
    xb = x_big[:2, :, :128]
    yb = torch.tensor([0.5, -0.5], dtype=torch.float32)
    loss_fn = RegressionMSELoss()
    m0.eval()
    m2.eval()
    with torch.no_grad():
        _, _, tot0 = m0.compute_training_loss(xb, yb, loss_fn, {})
        _, _, tot2 = m2.compute_training_loss(xb, yb, loss_fn, {})
        y_trunk, _ = m0.forward_branches(xb)
        expected_diff = 2.0 * loss_fn(y_trunk, yb, {}).loss
    assert float((tot2 - tot0).item()) == pytest.approx(float(expected_diff.item()), abs=1e-6)


def test_genomics_merges_stop_codon_honors_frame_and_avoids_stub_codons(tmp_path: Path):
    # Genome (1-based coords):
    # 1..3: AAA (5' UTR), 4..12: ATGGCTGAA (CDS), 13..15: TAA (stop_codon), 16..21: GGGCCC (3' UTR)
    # Minus-strand gene on 31..51: revcomp of (AAA ATGGCTGAA TAA GGGCCC) = GGGCCC TTA TTCAGCCAT TTT
    fasta = tmp_path / "genome.fa"
    plus_seq = "AAAATGGCTGAATAAGGGCCC"
    minus_genomic = "GGGCCCTTATTCAGCCATTTT"
    # Phase=1 & non-mult-3 CDS on chr2: 1..7 = CATGGCT (frame=1 -> complete codons at 1, 4; length=7)
    fasta.write_text(
        f">chr1\n{plus_seq}{'N' * 9}{minus_genomic}\n>chr2\nCATGGCTAAA\n",
        encoding="utf-8",
    )
    gtf = tmp_path / "ann.gtf"
    gtf.write_text(
        "\n".join(
            [
                'chr1\tt\texon\t1\t21\t.\t+\t.\tgene_id "G1"; transcript_id "tx_plus";',
                'chr1\tt\tCDS\t4\t12\t.\t+\t0\tgene_id "G1"; transcript_id "tx_plus";',
                'chr1\tt\tstop_codon\t13\t15\t.\t+\t0\tgene_id "G1"; transcript_id "tx_plus";',
                'chr1\tt\texon\t31\t51\t.\t-\t.\tgene_id "G2"; transcript_id "tx_minus";',
                'chr1\tt\tCDS\t40\t48\t.\t-\t0\tgene_id "G2"; transcript_id "tx_minus";',
                'chr1\tt\tstop_codon\t37\t39\t.\t-\t0\tgene_id "G2"; transcript_id "tx_minus";',
                'chr2\tt\texon\t1\t10\t.\t+\t.\tgene_id "G3"; transcript_id "tx_phase";',
                'chr2\tt\tCDS\t1\t7\t.\t+\t1\tgene_id "G3"; transcript_id "tx_phase";',
                "",
            ]
        ),
        encoding="utf-8",
    )

    recs_default = {r.transcript_id: r for r in extract_transcript_records(gtf, fasta, progress=False)}
    # Default include_stop_codon_in_cds=True puts stop codon at 12 inside CDS; 3utr starts at 15!
    assert recs_default["tx_plus"].cds_positions == (3, 6, 9, 12)
    assert recs_default["tx_plus"].metadata["cds_start"] == 3
    assert recs_default["tx_plus"].metadata["cds_end"] == 15
    assert recs_default["tx_plus"].metadata["cds_length"] == 12
    assert recs_default["tx_minus"].sequence == plus_seq
    assert recs_default["tx_minus"].cds_positions == (3, 6, 9, 12)
    assert recs_default["tx_minus"].metadata["cds_length"] == 12

    # Frame=1 & non-mult-3 CDS (len=7): codons at (1, 4) only (no stub), true cds_length=7
    assert recs_default["tx_phase"].cds_positions == (1, 4)
    assert recs_default["tx_phase"].metadata["cds_length"] == 7

    # Legacy opt-out flag still works
    recs_legacy = {
        r.transcript_id: r
        for r in extract_transcript_records(gtf, fasta, include_stop_codon_in_cds=False, progress=False)
    }
    assert recs_legacy["tx_plus"].cds_positions == (3, 6, 9)
    assert recs_legacy["tx_plus"].metadata["cds_end"] == 12

    # Bundle records include_stop_codon_in_cds=True and region_bounds("3utr") excludes stop codon
    bundle = build_saluki_dataset_from_gtf(
        gtf_path=gtf, fasta_path=fasta, out_dir=tmp_path / "b", length=32, progress=False
    )
    assert bundle.config["include_stop_codon_in_cds"] is True
    idx_plus = bundle.ids.index("tx_plus")
    cds = find_cds_codon_starts(bundle.X[idx_plus], bundle.schema, valid_length=21)
    assert region_bounds("3utr", valid_length=21, cds=cds) == (15, 21)


def test_cds_codon_shuffle_holds_start_and_stop_codons_fixed():
    # 5utr(3) + AUG + CCC + GGG + UUU + UAA + 3utr(3)
    seq = "AAAAUGCCCGGGUUUUAAAGC"
    # indices: 0..2=AAA, 3..5=AUG, 6..8=CCC, 9..11=GGG, 12..14=UUU, 15..17=UAA, 18..20=AGC
    x = encode_saluki_transcript(seq, length=24, cds_positions=[3, 6, 9, 12, 15], splice_positions=[])
    X = x[None].astype(np.uint8)

    # 1. Sequence controls shuffle_codons across multiple seeds
    saw_internal_change = False
    for seed in range(20):
        out, _ = apply_sequence_controls_array(X, {"shuffle_codons": True, "seed": seed}, progress=False)
        decoded = decode_rna_one_hot(out[0, :4])[:21]
        assert decoded[3:6] == "AUG"
        assert decoded[15:18] == "UAA"
        assert sorted([decoded[6:9], decoded[9:12], decoded[12:15]]) == ["CCC", "GGG", "UUU"]
        if decoded[6:15] != "CCCGGGUUU":
            saw_internal_change = True
    assert saw_internal_change

    # 2. region_ablation cds_codon_shuffle
    seen_mutants: list[np.ndarray] = []

    class _CapPredictor:
        def predict(self, arr: np.ndarray, batch_size: int | None = None) -> np.ndarray:
            seen_mutants.append(np.array(arr, copy=True))
            return np.zeros(arr.shape[0], dtype=np.float32)

    region_ablation(
        X.astype(np.float32),
        _CapPredictor(),
        metadata=[{"cds_length": 15}],
        config=RegionAblationConfig(
            n_ablations=10,
            families=("cds_codon_shuffle",),
            seed=7,
        ),
        progress=False,
    )
    mutants = seen_mutants[1]
    assert mutants.shape[0] == 10
    for m in mutants:
        dec = decode_rna_one_hot(m[:4])[:21]
        assert dec[3:6] == "AUG"
        assert dec[15:18] == "UAA"


def test_codon_ism_synonymous_respects_exclude_stop_codons():
    assert codon_alternates("UAA", mutation_policy="synonymous-only", include_stop_codons=False) == ()
    assert codon_alternates("UAG", mutation_policy="synonymous-only", include_stop_codons=False) == ()
    assert codon_alternates("UGA", mutation_policy="synonymous-only", include_stop_codons=False) == ()
    assert codon_alternates("UAA", mutation_policy="synonymous-only", include_stop_codons=True) == ("UAG", "UGA")


def test_prepare_cv_fold_forces_bundle_split_source_and_strips_cv_plan(tmp_path: Path):
    bundle_dir = tmp_path / "ds"
    X = np.zeros((20, 4, 8), dtype=np.uint8)
    y = np.arange(20, dtype=np.float32)
    save_bundle(DatasetBundle(X=X, y=y, ids=[f"id_{i}" for i in range(20)], schema="rna4"), bundle_dir)

    base_cfg = tmp_path / "base.json"
    base_cfg.write_text(
        json.dumps(
            {
                "dataset": str(bundle_dir),
                "output_dir": str(tmp_path / "out"),
                "model": {"name": "small_cnn", "params": {"in_ch": 4}},
                "split_source": "config",
                "cv_plan": "/stale/plan.json",
                "fold": 4,
                "split": {"method": "random", "val_frac": 0.2, "test_frac": 0.2, "seed": 999},
            }
        ),
        encoding="utf-8",
    )
    fold_cfg_path = prepare_cv_fold(
        dataset=bundle_dir,
        cv_root=tmp_path / "cv",
        base_config=base_cfg,
        fold=0,
        model="small_cnn",
        n_folds=5,
        seed=42,
    )
    fold_cfg = json.loads(fold_cfg_path.read_text(encoding="utf-8"))
    assert fold_cfg["split_source"] == "bundle"
    assert "cv_plan" not in fold_cfg
    assert "fold" not in fold_cfg

    fold_splits = json.loads((tmp_path / "cv" / "fold0" / "dataset" / "splits.json").read_text(encoding="utf-8"))
    fold_bundle = DatasetBundle(
        X=X, y=y, ids=[f"id_{i}" for i in range(20)], schema="rna4", splits=fold_splits
    )
    selected, source_used = _select_splits(fold_bundle, TrainConfig(**fold_cfg))
    assert source_used == "bundle"
    assert set(selected["train"]).isdisjoint(set(fold_splits["test"]))
    assert selected["test"] == fold_splits["test"]


def test_sequence_controls_accepts_all_aliases_and_rejects_typos():
    assert len(normalize_sequence_control_config({"shuffle_codon": True}).operations) == 1
    assert len(normalize_sequence_control_config({"frameshift": 1}).operations) == 1
    assert len(normalize_sequence_control_config({"ablate": ["3utr"]}).operations) == 1
    assert len(normalize_sequence_control_config({"cds_frameshift": False}).operations) == 0
    assert len(normalize_sequence_control_config({"cds_frameshift": None}).operations) == 0

    with pytest.raises(ValueError, match="Unknown sequence_controls key"):
        normalize_sequence_control_config({"shuffle_nuclotides": ["5utr"], "seed": 42})


def test_deep_shap_default_batch_size_and_single_model_adaptation():
    assert inspect.signature(compute_deep_shap_attributions).parameters["attribution_batch_size"].default == 20
    assert inspect.signature(deep_shap_mod.run_deep_shap).parameters["attribution_batch_size"].default == 20

    torch.manual_seed(0)
    model = SmallCNN(in_ch=4, n_filters=4).eval()
    predictor = Predictor(model, device="cpu", batch_size=8)
    rng = np.random.default_rng(1)
    X = np.zeros((3, 4, 24), dtype=np.float32)
    b = rng.integers(0, 4, size=(3, 24))
    X[np.arange(3)[:, None], b, np.arange(24)[None, :]] = 1.0

    gen = ReferenceGenerator(ReferenceConfig(strategy="full-mono", n_references=4, seed=3), schema="rna4")
    ev = evaluate_references(X, _TargetPredictor(predictor, target=0, batch_size=8), gen, confidence_threshold=0.0, progress=False)

    with mock.patch.object(
        deep_shap_mod,
        "_adapt_attribution_model",
        wraps=deep_shap_mod._adapt_attribution_model,
    ) as spy:
        compute_deep_shap_attributions(X, predictor, gen, ev, progress=False)
    assert spy.call_count == 1


def test_rbpnet_eclip_read2_seclip_shift_and_star_nh_filter(tmp_path: Path):
    # Spliced + strand transcript: exon1 [100, 110) -> tx 0..9, exon2 [200, 210) -> tx 10..19
    tx_plus = Transcript(
        "tx_plus", "g_p", "", "", "lncRNA", "chr1", "+",
        [Exon("chr1", 100, 110, "+"), Exon("chr1", 200, 210, "+")],
    )
    tx_plus.finalize()
    tx_minus = Transcript(
        "tx_minus", "g_m", "", "", "lncRNA", "chr1", "-",
        [Exon("chr1", 300, 320, "-")],
    )
    tx_minus.finalize()
    tx_minus.offset = tx_plus.length

    bam_path = tmp_path / "eclip.bam"
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 500}]}
    with pysam.AlignmentFile(bam_path, "wb", header=header) as bam:
        # Write in coordinate-sorted order (102, 104, 104, 200, 310) so pysam.index succeeds.
        # 1. Read 1 fragmentation mate (should be skipped under default read2!)
        r_read1 = pysam.AlignedSegment()
        r_read1.query_name = "r1_skip"
        r_read1.query_sequence = "AAAA"
        r_read1.flag = 83  # paired + proper_pair + read1 + reverse
        r_read1.reference_id = 0
        r_read1.reference_start = 102
        r_read1.mapping_quality = 255
        r_read1.cigar = ((pysam.CMATCH, 4),)
        r_read1.set_tag("NH", 1)
        bam.write(r_read1)

        # 2. Improper pair Read 2 (should be skipped!)
        r_imp = pysam.AlignedSegment()
        r_imp.query_name = "r2_improper"
        r_imp.query_sequence = "AAAA"
        r_imp.flag = 129  # paired + read2, NO proper_pair
        r_imp.reference_id = 0
        r_imp.reference_start = 104
        r_imp.mapping_quality = 255
        r_imp.cigar = ((pysam.CMATCH, 4),)
        r_imp.set_tag("NH", 1)
        bam.write(r_imp)

        # 3. STAR multi-mapper Read 2 (MAPQ=3 >= min_mapq=1, but NH=2 -> must be filtered!)
        r_multi = pysam.AlignedSegment()
        r_multi.query_name = "r2_nh2"
        r_multi.query_sequence = "AAAA"
        r_multi.flag = 131
        r_multi.reference_id = 0
        r_multi.reference_start = 104
        r_multi.mapping_quality = 3
        r_multi.cigar = ((pysam.CMATCH, 4),)
        r_multi.set_tag("NH", 2)
        bam.write(r_multi)

        # 4. Valid Read 2 proper pair on + exon2 start (200 -> tx_pos=10 -> shift -1 => tx_pos=9 on exon1!)
        r_good_splice = pysam.AlignedSegment()
        r_good_splice.query_name = "r2_splice"
        r_good_splice.query_sequence = "AAAA"
        r_good_splice.flag = 131  # paired + proper_pair + read2 + forward (+)
        r_good_splice.reference_id = 0
        r_good_splice.reference_start = 200
        r_good_splice.mapping_quality = 255
        r_good_splice.cigar = ((pysam.CMATCH, 4),)
        r_good_splice.set_tag("NH", 1)
        bam.write(r_good_splice)

        # 5. Valid Read 2 proper pair on - strand (310..314 -> 5' base 313 -> tx_pos=6 -> shift -1 => tx_pos=5)
        r_minus = pysam.AlignedSegment()
        r_minus.query_name = "r2_minus"
        r_minus.query_sequence = "AAAA"
        r_minus.flag = 147  # paired + proper_pair + read2 + reverse (-)
        r_minus.reference_id = 0
        r_minus.reference_start = 310
        r_minus.mapping_quality = 255
        r_minus.cigar = ((pysam.CMATCH, 4),)
        r_minus.set_tag("NH", 1)
        bam.write(r_minus)
    pysam.index(str(bam_path))

    transcripts = [tx_plus, tx_minus]
    with create_signal_store(tmp_path / "sig.h5", transcripts, ["ip"], ["ip"]) as store:
        qc, counts = extract_bam_to_store(
            bam_path, 0, store["counts"], transcripts, ExonBinIndex(transcripts),
            "same", 1, True, tmp_path, progress=False,
        )
        row_arr = np.asarray(store["counts"][0])
    assert qc["retained"] == 2
    assert qc["wrong_read_mate"] == 1
    assert qc["improper_pair"] == 1
    assert qc["multimapper_nh"] == 1
    assert counts.tolist() == [1, 1]
    assert int(row_arr[9]) == 1  # shifted across splice junction from tx_pos 10 -> 9
    assert int(row_arr[tx_plus.length + 5]) == 1  # shifted on minus strand from tx_pos 6 -> 5

    # Single-end eCLIP (seCLIP): flag=0 (+ strand, is_paired=False, is_read1=False, is_read2=False)
    se_bam = tmp_path / "seclip.bam"
    with pysam.AlignmentFile(se_bam, "wb", header=header) as bam:
        r_se = pysam.AlignedSegment()
        r_se.query_name = "se1"
        r_se.query_sequence = "AAAA"
        r_se.flag = 0
        r_se.reference_id = 0
        r_se.reference_start = 105
        r_se.mapping_quality = 255
        r_se.cigar = ((pysam.CMATCH, 4),)
        r_se.set_tag("NH", 1)
        bam.write(r_se)
    pysam.index(str(se_bam))
    with create_signal_store(tmp_path / "se.h5", [tx_plus], ["ip"], ["ip"]) as store:
        se_qc, se_counts = extract_bam_to_store(
            se_bam, 0, store["counts"], [tx_plus], ExonBinIndex([tx_plus]),
            "same", 1, True, tmp_path, informative_read="single_end", progress=False,
        )
        se_arr = np.asarray(store["counts"][0])
    assert se_qc["retained"] == 1
    assert se_counts.tolist() == [1]
    assert int(se_arr[4]) == 1  # tx_pos 5 shifted -1 -> 4


def test_rbpnet_peak_gray_negative_caps_stitched_span_for_jitter_dataset(tmp_path: Path):
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\n" + ("ACGT" * 200) + "\n", encoding="utf-8")
    gtf = tmp_path / "ann.gtf"
    gtf.write_text(
        'chr1\tt\ttranscript\t1\t600\t.\t+\t.\tgene_id "g1"; transcript_id "t1"; transcript_type "lncRNA";\n'
        'chr1\tt\texon\t1\t600\t.\t+\t.\tgene_id "g1"; transcript_id "t1"; exon_number 1;\n',
        encoding="utf-8",
    )
    header = {"HD": {"VN": "1.6", "SO": "coordinate"}, "SQ": [{"SN": "chr1", "LN": 800}]}
    ip_bam = tmp_path / "ip.bam"
    sm_bam = tmp_path / "sm.bam"
    # Populate 6 consecutive enriched 100-nt stride-50 windows (positions 50..400)
    with pysam.AlignmentFile(ip_bam, "wb", header=header) as bam:
        for pos in range(55, 395, 10):
            for k in range(3):
                r = pysam.AlignedSegment()
                r.query_name = f"ip_{pos}_{k}"
                r.query_sequence = "AAAA"
                r.flag = 131
                r.reference_id = 0
                r.reference_start = pos
                r.mapping_quality = 255
                r.cigar = ((pysam.CMATCH, 4),)
                bam.write(r)
    with pysam.AlignmentFile(sm_bam, "wb", header=header) as bam:
        for pos in range(10, 590, 50):
            r = pysam.AlignedSegment()
            r.query_name = f"sm_{pos}"
            r.query_sequence = "AAAA"
            r.flag = 131
            r.reference_id = 0
            r.reference_start = pos
            r.mapping_quality = 255
            r.cigar = ((pysam.CMATCH, 4),)
            bam.write(r)
    pysam.index(str(ip_bam))
    pysam.index(str(sm_bam))

    proc = tmp_path / "proc"
    preprocess_eclip(
        PipelineConfig(
            genome_fasta=fasta,
            gtf=gtf,
            sminput=Sample("sm", sm_bam, "sminput"),
            ips=(Sample("ip1", ip_bam, "ip"),),
            output_dir=proc,
            progress=False,
        )
    )
    win = tmp_path / "win"
    scan_windows(WindowScanConfig(processed_dir=proc, output_prefix=win, window_size=100, stride=50, progress=False))
    sel = tmp_path / "sel"
    select_regions(
        SelectionConfig(
            processed_dir=proc,
            windows=win,
            output_prefix=sel,
            strategy="peak_gray_negative",
            min_total_count=1,
            peak_fdr=1.0,
            peak_min_log2_ratio=-10.0,
            progress=False,
        )
    )
    rows = load_selection_manifest(sel).rows
    assert len(rows) >= 2
    assert all((int(r["selection_end"]) - int(r["selection_start"])) <= 200 for r in rows)

    bundle = make_rbpnet_bundle(
        RBPNetBundleConfig(
            processed_dir=proc,
            selection_manifest=sel,
            output_dir=tmp_path / "bundle",
            input_length=300,
            profile_length=300,
            max_jitter=32,
            progress=False,
        )
    )
    # Must NOT raise ValueError on Sherlock defaults (input_length=300, max_jitter=32)!
    ds = RBPNetDataset(bundle, max_train_jitter=32, training=True, require_full_measurement_interval=True)
    assert len(ds) == len(rows)
    _ = ds[0]
