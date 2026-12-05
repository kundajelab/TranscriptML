from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from tangermeme.deep_lift_shap import deep_lift_shap

from transcriptml.data.bundle import DatasetBundle
from transcriptml.interpret.deep_shap import (
    ReferenceConfig,
    ReferenceGenerator,
    _TargetPredictor,
    _adapt_attribution_model,
    _local_ig_operations,
    compute_deep_shap_attributions,
    evaluate_references,
)
from transcriptml.interpret.predictor import Predictor
from transcriptml.training.losses import RegressionMSELoss
from transcriptml.models.registry import (
    count_model_parameters,
    load_checkpoint,
    model_default_params,
)
from transcriptml.models.saluki_denovo_motif import (
    DeNovoMotifScannerBranch,
    SalukiDeNovoMotif,
    _FusedZeroMeanConv1d,
)
from transcriptml.training.optim import build_optimizer, build_scheduler
from transcriptml.training.trainer import TrainConfig, train_model


BASES = "ACGU"


def _encode_saluki6(
    seq: str,
    codon_starts: list[int],
    splice_sites: list[int] | None = None,
    total_length: int = 128,
) -> torch.Tensor:
    assert len(seq) <= total_length
    x = torch.zeros((6, total_length), dtype=torch.float32)
    for pos, ch in enumerate(seq.upper().replace("T", "U")):
        if ch in BASES:
            x[BASES.index(ch), pos] = 1.0
    for c_pos in codon_starts:
        x[4, c_pos] = 1.0
    for s_pos in splice_sites or []:
        x[5, s_pos] = 1.0
    return x


def test_registry_defaults_and_100_percent_trainable_parameters():
    defaults = model_default_params("saluki_denovo_motif")
    assert defaults["seq_depth"] == 6
    assert defaults["filters"] == 64
    assert defaults["num_layers"] == 5
    assert defaults["gate_mode"] == "none"
    assert defaults["motif_channels"] == 64
    assert defaults["stem_kernels"] == [5, 7, 9]
    assert defaults["compose_kernel_size"] == 3
    assert defaults["context_dilation"] == 0
    assert defaults["decouple_trunk_grad"] is True
    assert "num_tasks" not in defaults
    assert "feature_decorr_weight" not in defaults

    counts = count_model_parameters("saluki_denovo_motif")
    assert counts["non_trainable_params"] == 0
    assert counts["trainable_params"] == counts["total_params"]


def test_fused_zero_mean_conv_matches_per_bank_convs_exactly():
    torch.manual_seed(7)
    fused = _FusedZeroMeanConv1d(4, 17, (5, 7, 9))
    x = torch.randn(3, 4, 73)
    y_fused = fused(x)

    parts = [
        F.conv1d(x, w, padding=int(w.shape[-1]) // 2)
        for w in fused.effective_bank_weights()
    ]
    y_ref = torch.cat(parts, dim=1)
    torch.testing.assert_close(y_fused, y_ref, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("gate_mode", ["none", "minimal", "pos_local"])
@pytest.mark.parametrize("context_dilation", [0, 4])
def test_variants_forward_backward_and_stateless_no_graph_leak(
    gate_mode: str,
    context_dilation: int,
):
    torch.manual_seed(13)
    model = SalukiDeNovoMotif(
        filters=8,
        kernel_size=3,
        num_layers=2,
        gate_mode=gate_mode,
        motif_channels=12,
        stem_kernels=(5, 7),
        compose_kernel_size=3,
        context_dilation=context_dilation,
        context_kernel_size=5,
        gate_hidden_dim=8,
        augment_shift=2,
    )
    # Give pw_conv nonzero weights when context_dilation > 0 so all layers carry grad on step 1
    if model.motif_branch.context_block is not None:
        with torch.no_grad():
            model.motif_branch.context_block.pw_conv.weight.normal_(0.0, 0.1)

    seq1 = "AAACCCAUGGCUGAAUAAGGGCUACCUCAAAUUUCCCGGGAAAUUU"
    seq2 = "AAACCCAUGGCUGAAUAAUGUAAAUAUUAUUUAUUCCCGGGAAAUU"
    codons = [6, 9, 12, 15]
    x = torch.stack(
        [
            _encode_saluki6(seq1, codons, [9, 25], 96),
            _encode_saluki6(seq2, codons, [9], 96),
        ],
        dim=0,
    )

    model.eval()
    out_bcl = model(x)
    out_blc = model(x.transpose(1, 2))
    assert out_bcl.shape == (2,)
    torch.testing.assert_close(out_bcl, out_blc)

    # Standalone train() call must NOT cache any tensors on self or motif_branch
    model.train()
    pred_standalone = model(x)
    for obj in (model, model.motif_branch):
        for attr_name, attr_val in obj.__dict__.items():
            if not attr_name.startswith("_"):
                assert not isinstance(attr_val, torch.Tensor), f"Unexpected tensor attr {attr_name}"
            elif attr_name not in {"_buffers", "_parameters", "_modules"}:
                assert not isinstance(attr_val, torch.Tensor), f"Leaked cached tensor {attr_name}"

    loss = ((pred_standalone - torch.tensor([1.0, -1.0])) ** 2).mean() + model.regularization_loss()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"


@pytest.mark.parametrize("gate_mode", ["none", "minimal", "pos_local"])
@pytest.mark.parametrize("context_dilation", [0, 4])
def test_utr3_cropping_padding_invariance_and_batch_invariance(
    gate_mode: str,
    context_dilation: int,
):
    torch.manual_seed(21)
    branch = DeNovoMotifScannerBranch(
        gate_mode=gate_mode,
        motif_channels=12,
        stem_kernels=(5, 7),
        compose_kernel_size=3,
        context_dilation=context_dilation,
        context_kernel_size=5,
        scanner_dropout=0.0,
        motif_feat_dropout=0.0,
        min_threshold=0.10,
        init_threshold=0.20,
        gate_hidden_dim=8,
    ).eval()
    with torch.no_grad():
        branch.linear_skip.weight.normal_(0.0, 0.3)
        if branch.context_block is not None:
            branch.context_block.pw_conv.weight.normal_(0.0, 0.2)

    # 1. Identical 3' UTR, different 5' UTR & CDS bases -> identical output
    seq_a = "AAAAUGGCUGAAUAAGGGCUACCUCAAAUUUGGGCCCAAA"
    seq_b = "CCCAUGCUACCUUAAGGGCUACCUCAAAUUUGGGCCCAAA"
    assert seq_a[15:] == seq_b[15:]
    codons = [3, 6, 9, 12]  # cds_end = 15
    xa_64 = _encode_saluki6(seq_a, codons, [6, 22], 64)
    xb_64 = _encode_saluki6(seq_b, codons, [6, 22], 64)
    xa_512 = _encode_saluki6(seq_a, codons, [6, 22], 512)
    x_noncoding = _encode_saluki6(seq_a, [], [], 64)

    # Long sequence with much longer CDS & 3' UTR to test mixed-length batch cropping
    seq_long = "AAAGGG" + ("AUGGCUGAA" * 8) + "UAA" + ("GGGCUACCUCAAAUUUUGUAAAUAUUAUUUAUU" * 6)
    codons_long = list(range(6, 6 + 72 + 1, 3))
    x_long_600 = _encode_saluki6(seq_long, codons_long, [18, 95], 600)
    xa_600 = _encode_saluki6(seq_a, codons, [6, 22], 600)

    with torch.no_grad():
        fa_64 = branch(xa_64.unsqueeze(0))
        fb_64 = branch(xb_64.unsqueeze(0))
        fa_512 = branch(xa_512.unsqueeze(0))
        flong_600 = branch(x_long_600.unsqueeze(0))
        f_batched = branch(torch.stack([xa_600, x_long_600], dim=0))
        # Also verify B=20, L=600 sorted micro-bucketing matches unbucketed execution bit-for-bit
        big_batch = torch.stack([xa_600 if i % 3 else x_long_600 for i in range(20)], dim=0)
        feats_bucketed = branch.forward_features(big_batch)
        feats_unbucketed = branch._forward_features_chunk(big_batch)
        fnc_feat = branch.forward_features(x_noncoding.unsqueeze(0))

    torch.testing.assert_close(fa_64, fb_64, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(fa_64, fa_512, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(f_batched, torch.cat([fa_64, flong_600], dim=0), atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(feats_bucketed, feats_unbucketed, atol=1e-6, rtol=1e-5)
    assert float(fnc_feat.abs().max().item()) == pytest.approx(0.0, abs=1e-7)


def test_trainer_integration_stateless_loss_and_proportional_cosine_eta_min(tmp_path: Path):
    torch.manual_seed(31)
    X = np.stack(
        [
            _encode_saluki6("AAAAUGGCUGAAUAAGGGCUACCUCAAAUUUGGGCCC", [3, 6, 9, 12], [6], 64).numpy()
            for _ in range(12)
        ],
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
        output_dir=str(tmp_path / "run"),
        model={
            "name": "saluki_denovo_motif",
            "params": {
                "filters": 8,
                "kernel_size": 3,
                "num_layers": 1,
                "gate_mode": "minimal",
                "motif_channels": 8,
                "stem_kernels": [5, 7],
                "compose_kernel_size": 3,
                "gate_hidden_dim": 6,
                "motif_lr_mult": 2.5,
                "warmup_start_epoch": 0,
                "warmup_end_epoch": 0,
            },
        },
        batch_size=4,
        epochs=4,
        learning_rate=1e-3,
        lr_scheduler={"name": "warmup_cosine", "warmup_epochs": 1, "start_factor": 0.2, "eta_min": 1e-5},
        device="cpu",
        progress=False,
    )
    result = train_model(bundle, cfg)
    best_ckpt = tmp_path / "run" / "best.pt"
    assert best_ckpt.exists()
    assert result["summary"]["epochs_run"] == 4
    loaded, _ = load_checkpoint(best_ckpt)
    assert isinstance(loaded, SalukiDeNovoMotif)

    # Verify proportional eta_min scaling across both cosine and warmup_cosine when motif_lr_mult != 1.0
    for sched_cfg in [
        {"name": "cosine", "T_max": 5, "eta_min": 1e-5},
        {"name": "warmup_cosine", "warmup_epochs": 2, "start_factor": 0.2, "T_max": 5, "eta_min": 1e-5},
    ]:
        opt, _ = build_optimizer(loaded, cfg)
        sb = build_scheduler(opt, sched_cfg, epochs=5)
        for _ in range(5):
            opt.step()
            sb.step_epoch()
        assert opt.param_groups[0]["lr"] == pytest.approx(1e-5, rel=1e-5)
        assert opt.param_groups[1]["lr"] == pytest.approx(2.5e-5, rel=1e-5)

    # Verify compute_training_loss decouples y_motif gradient from trunk while training both streams
    loss_fn = RegressionMSELoss()
    loaded.train(True)
    loaded.zero_grad(set_to_none=True)
    xb = torch.as_tensor(X[:4], dtype=torch.float32)
    yb = torch.as_tensor(y[:4], dtype=torch.float32)
    yhat, loss_out, _ = loaded.compute_training_loss(xb, yb, loss_fn, {})
    loss_out.loss.backward()
    assert loaded.trunk.conv0.weight.grad is None
    assert loaded.motif_branch.stem_conv.weights[0].grad is not None


@pytest.mark.parametrize("gate_mode", ["none", "minimal", "pos_local"])
@pytest.mark.parametrize("context_dilation", [0, 4])
def test_tangermeme_deep_shap_conservation_shuffle_and_zero_baselines(
    gate_mode: str,
    context_dilation: int,
):
    torch.manual_seed(47)
    model = SalukiDeNovoMotif(
        filters=6,
        kernel_size=3,
        num_layers=2,
        dropout=0.0,
        augment_shift=0,
        gate_mode=gate_mode,
        motif_channels=8,
        stem_kernels=(5, 7),
        compose_kernel_size=3,
        context_dilation=context_dilation,
        context_kernel_size=5,
        scanner_dropout=0.0,
        motif_feat_dropout=0.0,
        min_threshold=0.15,
        init_threshold=0.25,
        gate_hidden_dim=6,
        warmup_start_epoch=0,
        warmup_end_epoch=0,
    ).eval()
    with torch.no_grad():
        model.motif_branch.linear_skip.weight.normal_(mean=0.0, std=0.4)
        if model.motif_branch.context_block is not None:
            model.motif_branch.context_block.pw_conv.weight.normal_(mean=0.0, std=0.25)
        if model.motif_branch.gate_conv2 is not None:
            model.motif_branch.gate_conv2.weight.normal_(mean=0.0, std=0.35)

    seq = "AAACCCAUGGCUGAAUAAGGGCUACCUCAAAUUUCCCGGGAAAUUU"
    x = _encode_saluki6(seq, [6, 9, 12, 15], [9, 24], 96).unsqueeze(0).numpy().astype(np.int8)

    adapted = _adapt_attribution_model(model).eval()
    x_f32 = torch.tensor(x, dtype=torch.float32)
    with torch.no_grad():
        torch.testing.assert_close(adapted(x_f32), model(x_f32), atol=1e-6, rtol=1e-5)

    # 1. TranscriptML 3utr-mono shuffle DeepSHAP pipeline
    predictor = Predictor(model, device="cpu", batch_size=4)
    generator = ReferenceGenerator(
        ReferenceConfig(strategy="3utr-mono", n_references=4, seed=17),
        schema="saluki6",
    )
    evaluation = evaluate_references(
        x,
        _TargetPredictor(predictor, target=0, batch_size=4),
        generator,
        confidence_threshold=0.0,
        progress=False,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = compute_deep_shap_attributions(
            x,
            predictor,
            generator,
            evaluation,
            attribution_batch_size=2,
            ig_points=8,
            max_ig_points=32,
            convergence_atol=1e-4,
            convergence_rtol=0.01,
            progress=False,
        )
    diag = evaluation.diagnostics[0]
    assert diag.convergence_pass is True, f"Conservation error: {diag.convergence_absolute_error}"
    assert diag.convergence_absolute_error is not None and diag.convergence_absolute_error < 1e-5
    assert result.unresolved_convergence_indices.size == 0
    assert not any("treated as linear" in str(w.message) for w in caught)

    # 2. All-zero nucleotide baseline conservation test (verifies zero step-threshold leakage!)
    class _ZeroBaselineWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, bases: torch.Tensor, ann: torch.Tensor) -> torch.Tensor:
            return self.inner(torch.cat([bases, ann], dim=1)).unsqueeze(-1)

    # 2a. Exact (< 1e-5) zero-baseline conservation on the 3' UTR motif branch itself
    branch_wrapper = _ZeroBaselineWrapper(adapted.motif_branch).eval()
    branch_ops = _local_ig_operations(branch_wrapper, 16)
    bases_obs = x_f32[:, :4].contiguous()
    ann_obs = x_f32[:, 4:].contiguous()
    bases_zero_ref = torch.zeros((1, 1, 4, x.shape[-1]), dtype=torch.float32)

    with warnings.catch_warnings(record=True) as branch_caught:
        warnings.simplefilter("always")
        attr_branch_zero = deep_lift_shap(
            branch_wrapper,
            bases_obs,
            args=(ann_obs,),
            references=bases_zero_ref,
            hypothetical=False,
            additional_nonlinear_ops=branch_ops or None,
            only_warn=True,
            dtype=torch.float32,
            device="cpu",
            verbose=False,
        )
    assert not any("treated as linear" in str(w.message) for w in branch_caught)
    with torch.no_grad():
        dy_branch = (branch_wrapper(bases_obs, ann_obs) - branch_wrapper(bases_zero_ref[0], ann_obs)).item()
    assert float(attr_branch_zero.sum().item()) == pytest.approx(dy_branch, abs=1e-5)

    # 2b. Full dual-stream model (Saluki GRU + 3' UTR branch) zero-baseline conservation (< 1e-3)
    wrapper = _ZeroBaselineWrapper(adapted).eval()
    ops = _local_ig_operations(wrapper, 32)
    with warnings.catch_warnings(record=True) as zero_caught:
        warnings.simplefilter("always")
        attr_zero = deep_lift_shap(
            wrapper,
            bases_obs,
            args=(ann_obs,),
            references=bases_zero_ref,
            hypothetical=False,
            additional_nonlinear_ops=ops or None,
            only_warn=True,
            dtype=torch.float32,
            device="cpu",
            verbose=False,
        )
    assert not any("treated as linear" in str(w.message) for w in zero_caught)
    with torch.no_grad():
        y_obs = wrapper(bases_obs, ann_obs).item()
        y_zero = wrapper(bases_zero_ref[0], ann_obs).item()
    assert float(attr_zero.sum().item()) == pytest.approx(y_obs - y_zero, abs=1e-4)


def test_warmup_schedule_and_sum_only_pool():
    torch.manual_seed(59)
    model = SalukiDeNovoMotif(
        filters=6,
        kernel_size=3,
        num_layers=2,
        dropout=0.0,
        augment_shift=0,
        gate_mode="none",
        motif_channels=8,
        stem_kernels=(7,),
        compose_kernel_size=3,
        pool_mode="sum",
        warmup_start_epoch=2,
        warmup_end_epoch=6,
    )
    assert model.motif_branch.in_features == 9
    model.set_training_epoch(1)
    assert float(model.branch_scale.item()) == pytest.approx(0.0)
    model.set_training_epoch(4)
    assert float(model.branch_scale.item()) == pytest.approx(0.5)
    model.set_training_epoch(6)
    assert float(model.branch_scale.item()) == pytest.approx(1.0)
