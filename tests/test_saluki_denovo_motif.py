from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pytest
import torch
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
from transcriptml.models.registry import (
    build_model,
    count_model_parameters,
    load_checkpoint,
    model_default_params,
    save_checkpoint,
)
from transcriptml.models.saluki_denovo_motif import (
    DeNovoMotifScannerBranch,
    SalukiDeNovoMotif,
    SalukiDeNovoMotifConfig,
)
from transcriptml.training.optim import build_optimizer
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
    assert defaults["scanner_type"] == "compositional_2layer"
    assert defaults["compartment_mode"] == "utr3"
    assert defaults["gate_mode"] == "cross_trunk"
    assert defaults["motif_channels"] == 128
    assert defaults["trunk_aux_weight"] == pytest.approx(0.30)

    counts = count_model_parameters("saluki_denovo_motif")
    assert counts["non_trainable_params"] == 0
    assert counts["trainable_params"] == counts["total_params"]


@pytest.mark.parametrize("scanner_type", ["compositional_2layer", "single_layer_pwm", "unconstrained_dense"])
@pytest.mark.parametrize("gate_mode", ["none", "pos_local", "cross_trunk"])
def test_variants_forward_backward_and_trunk_parity(scanner_type: str, gate_mode: str):
    torch.manual_seed(13)
    model = SalukiDeNovoMotif(
        filters=8,
        kernel_size=3,
        num_layers=2,
        motif_channels=12,
        stem_kernels=(5, 7),
        compose_kernel_size=3,
        gate_hidden_dim=8,
        trunk_context_dim=4,
        trunk_upstream_bins=3,
        motif_hidden_dim=6,
        scanner_type=scanner_type,
        gate_mode=gate_mode,
        augment_shift=2,
    )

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

    # Verify _forward_trunk_with_spatial matches SalukiExact.forward bit-for-bit
    with torch.no_grad():
        y_trunk_spatial, z_pyr, gru_spatial = model._forward_trunk_with_spatial(x)
        y_trunk_direct = model.trunk(x)
        torch.testing.assert_close(y_trunk_spatial, y_trunk_direct)
        assert z_pyr.shape[1] == 8
        assert gru_spatial.shape == z_pyr.shape

    # Verify backward pass populates gradients in all trainable parameters
    model.train()
    pred = model(x)
    loss = ((pred - torch.tensor([1.0, -1.0])) ** 2).mean() + model.regularization_loss()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"


def test_utr3_compartment_isolation_and_noncoding_handling():
    torch.manual_seed(21)
    branch = DeNovoMotifScannerBranch(
        scanner_type="compositional_2layer",
        compartment_mode="utr3",
        gate_mode="pos_local",
        motif_channels=12,
        stem_kernels=(5, 7),
        compose_kernel_size=3,
        gate_hidden_dim=8,
        motif_hidden_dim=6,
    ).eval()

    # Identical 3' UTR (positions 18..40), different 5' UTR & CDS bases -> identical 3' UTR branch output!
    seq_a = "AAAAUGGCUGAAUAAGGGCUACCUCAAAUUUGGGCCCAAA"
    seq_b = "CCCAUGCUACCUUAAGGGCUACCUCAAAUUUGGGCCCAAA"
    assert seq_a[15:] == seq_b[15:]
    codons = [3, 6, 9, 12]  # cds_end = 15
    xa = _encode_saluki6(seq_a, codons, [6], 64)
    xb = _encode_saluki6(seq_b, codons, [6], 64)
    x_noncoding = _encode_saluki6(seq_a, [], [], 64)

    with torch.no_grad():
        fa = branch.forward_features(xa.unsqueeze(0))
        fb = branch.forward_features(xb.unsqueeze(0))
        fnc = branch.forward_features(x_noncoding.unsqueeze(0))
    torch.testing.assert_close(fa, fb)
    assert float(fnc.abs().max().item()) == pytest.approx(0.0, abs=1e-7)


def test_trainer_integration_checkpoint_and_multitask_slice(tmp_path: Path):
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
                "motif_channels": 8,
                "stem_kernels": [5, 7],
                "compose_kernel_size": 3,
                "gate_hidden_dim": 6,
                "trunk_context_dim": 4,
                "trunk_upstream_bins": 3,
                "motif_hidden_dim": 4,
            },
        },
        batch_size=4,
        epochs=2,
        learning_rate=1e-3,
        device="cpu",
        progress=False,
    )
    result = train_model(bundle, cfg)
    best_ckpt = tmp_path / "run" / "best.pt"
    assert best_ckpt.exists()
    assert result["summary"]["epochs_run"] == 2
    loaded, _ = load_checkpoint(best_ckpt)
    assert isinstance(loaded, SalukiDeNovoMotif)

    # Verify optimizer parameter groups
    opt, _ = build_optimizer(loaded, cfg)
    assert len(opt.param_groups) == 2

    # Verify multi-task -> single-task slice exact equivalence
    mt_params = dict(cfg.model["params"])
    mt_params["num_tasks"] = 3
    mt_model = SalukiDeNovoMotif(**mt_params).eval()
    x_t = torch.as_tensor(X[:3], dtype=torch.float32)
    with torch.no_grad():
        mt_out = mt_model(x_t)
    assert mt_out.shape == (3, 3)

    for task_idx in range(3):
        st_model = SalukiDeNovoMotif(**cfg.model["params"]).eval()
        st_model.load_state_dict(mt_model.export_single_task_state_dict(task_idx), strict=True)
        with torch.no_grad():
            st_out = st_model(x_t)
        torch.testing.assert_close(st_out, mt_out[:, task_idx], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("gate_mode", ["none", "pos_local", "cross_trunk"])
@pytest.mark.parametrize("scanner_type", ["compositional_2layer", "single_layer_pwm"])
def test_tangermeme_deep_shap_conservation_shuffle_and_zero_baselines(
    gate_mode: str, scanner_type: str
):
    torch.manual_seed(47)
    model = SalukiDeNovoMotif(
        filters=6,
        kernel_size=3,
        num_layers=2,
        dropout=0.0,
        augment_shift=0,
        scanner_type=scanner_type,
        compartment_mode="utr3",
        gate_mode=gate_mode,
        motif_channels=8,
        stem_kernels=(5, 7),
        compose_kernel_size=3,
        scanner_dropout=0.0,
        min_threshold=0.20,
        init_threshold=0.30,
        gate_hidden_dim=6,
        trunk_context_dim=4,
        trunk_upstream_bins=3,
        motif_hidden_dim=6,
        motif_head_dropout=0.0,
    ).eval()
    with torch.no_grad():
        model.motif_branch.linear_skip.weight.normal_(mean=0.0, std=0.4)

    seq = "AAACCCAUGGCUGAAUAAGGGCUACCUCAAAUUUCCCGGGAAAUUU"
    x = _encode_saluki6(seq, [6, 9, 12, 15], [9, 24], 64).unsqueeze(0).numpy().astype(np.int8)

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
            convergence_atol=1e-3,
            convergence_rtol=0.01,
            progress=False,
        )
    diag = evaluation.diagnostics[0]
    assert diag.convergence_pass is True, f"Conservation error: {diag.convergence_absolute_error}"
    assert diag.convergence_absolute_error is not None and diag.convergence_absolute_error < 1e-3
    assert result.unresolved_convergence_indices.size == 0
    assert not any("treated as linear" in str(w.message) for w in caught)

    # 2. All-zero nucleotide baseline conservation test (verifies zero step-threshold leakage!)
    class _ZeroBaselineWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, bases: torch.Tensor, ann: torch.Tensor) -> torch.Tensor:
            return self.inner(torch.cat([bases, ann], dim=1)).unsqueeze(-1)

    wrapper = _ZeroBaselineWrapper(adapted).eval()
    ops = _local_ig_operations(wrapper, 16)
    bases_obs = x_f32[:, :4].contiguous()
    ann_obs = x_f32[:, 4:].contiguous()
    bases_zero_ref = torch.zeros((1, 1, 4, x.shape[-1]), dtype=torch.float32)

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
    assert float(attr_zero.sum().item()) == pytest.approx(y_obs - y_zero, abs=1e-3)


def test_compact_sum_linear_warmup_and_deepshap():
    torch.manual_seed(59)
    model = SalukiDeNovoMotif(
        filters=6,
        kernel_size=3,
        num_layers=2,
        dropout=0.0,
        augment_shift=0,
        scanner_type="compositional_2layer",
        compartment_mode="utr3",
        gate_mode="cross_trunk",
        motif_channels=8,
        stem_kernels=(7, 9),
        compose_kernel_size=1,
        pool_mode="sum",
        readout_mode="linear",
        min_threshold=0.20,
        init_threshold=0.35,
        gate_hidden_dim=6,
        trunk_context_dim=4,
        trunk_upstream_bins=3,
        warmup_start_epoch=2,
        warmup_end_epoch=6,
        num_tasks=2,
    )
    assert model.motif_branch.mlp is None
    assert model.motif_branch.in_features == 9

    model.set_training_epoch(1)
    assert float(model.branch_scale.item()) == pytest.approx(0.0)
    model.set_training_epoch(4)
    assert 0.45 < float(model.branch_scale.item()) < 0.55
    model.set_training_epoch(6)
    assert float(model.branch_scale.item()) == pytest.approx(1.0)

    # Slice multi-task linear-only model to single-task and verify legacy state_dict fallback
    model.set_training_epoch(4)
    st = SalukiDeNovoMotif(
        filters=6,
        kernel_size=3,
        num_layers=2,
        dropout=0.0,
        augment_shift=0,
        motif_channels=8,
        stem_kernels=(7, 9),
        compose_kernel_size=1,
        pool_mode="sum",
        readout_mode="linear",
        min_threshold=0.20,
        init_threshold=0.35,
        gate_hidden_dim=6,
        trunk_context_dim=4,
        trunk_upstream_bins=3,
        num_tasks=1,
    ).eval()
    sliced = model.export_single_task_state_dict(1)
    st.load_state_dict(sliced, strict=True)
    assert float(st.branch_scale.item()) == pytest.approx(0.5)

    seq = "AAACCCAUGGCUGAAUAAGGGCUACCUCAAAUUUCCCGGGAAAUUU"
    x = _encode_saluki6(seq, [6, 9, 12, 15], [9, 24], 64).unsqueeze(0).numpy().astype(np.int8)
    with torch.no_grad():
        st.motif_branch.linear_skip.weight.normal_(0.0, 0.5)
    predictor = Predictor(st, device="cpu", batch_size=2)
    gen = ReferenceGenerator(ReferenceConfig(strategy="3utr-mono", n_references=3, seed=5), schema="saluki6")
    ev = evaluate_references(x, _TargetPredictor(predictor, target=0, batch_size=2), gen, confidence_threshold=0.0, progress=False)
    res = compute_deep_shap_attributions(x, predictor, gen, ev, ig_points=8, max_ig_points=16, progress=False)
    assert ev.diagnostics[0].convergence_pass is True
    assert res.unresolved_convergence_indices.size == 0


def test_detach_trunk_gate_blocks_train_grad_and_preserves_deepshap():
    torch.manual_seed(71)
    model = SalukiDeNovoMotif(
        filters=6,
        kernel_size=3,
        num_layers=2,
        dropout=0.0,
        augment_shift=0,
        gate_mode="cross_trunk",
        detach_trunk_gate=True,
        motif_channels=8,
        stem_kernels=(7, 9),
        compose_kernel_size=1,
        pool_mode="sum_max",
        readout_mode="linear",
        min_threshold=0.20,
        init_threshold=0.35,
        gate_hidden_dim=6,
        trunk_context_dim=4,
        trunk_upstream_bins=3,
    )
    with torch.no_grad():
        model.motif_branch.linear_skip.weight.normal_(0.0, 0.5)
        model.motif_branch.gate_conv2.weight.normal_(0.0, 0.5)

    seq = "AAACCCAUGGCUGAAUAAGGGCUACCUCAAAUUUCCCGGGAAAUUU"
    x_t = _encode_saluki6(seq, [6, 9, 12, 15], [9, 24], 64).unsqueeze(0)

    # In train() mode, y_motif must NOT backpropagate into trunk conv0!
    model.train(True)
    model.zero_grad(set_to_none=True)
    _, y_motif = model.forward_branches(x_t)
    y_motif.sum().backward()
    assert model.trunk.conv0.weight.grad is None
    assert model.motif_branch.stem_convs[0].weight.grad is not None

    # In eval() mode, DeepSHAP conservation must remain < 1e-3 exact!
    model.eval()
    x_np = x_t.numpy().astype(np.int8)
    predictor = Predictor(model, device="cpu", batch_size=2)
    gen = ReferenceGenerator(ReferenceConfig(strategy="3utr-mono", n_references=3, seed=11), schema="saluki6")
    ev = evaluate_references(x_np, _TargetPredictor(predictor, target=0, batch_size=2), gen, confidence_threshold=0.0, progress=False)
    res = compute_deep_shap_attributions(x_np, predictor, gen, ev, ig_points=8, max_ig_points=16, progress=False)
    assert ev.diagnostics[0].convergence_pass is True
    assert res.unresolved_convergence_indices.size == 0


def test_decouple_trunk_grad_and_feat_dropout_exact_isolation_and_deepshap():
    torch.manual_seed(83)
    model = SalukiDeNovoMotif(
        filters=6,
        kernel_size=3,
        num_layers=2,
        dropout=0.0,
        augment_shift=0,
        gate_mode="pos_local",
        motif_channels=8,
        stem_kernels=(7, 9),
        compose_kernel_size=1,
        pool_mode="sum_max",
        readout_mode="linear",
        motif_feat_dropout=0.40,
        decouple_trunk_grad=True,
        warmup_start_epoch=1,
        warmup_end_epoch=3,
    )
    with torch.no_grad():
        model.motif_branch.linear_skip.weight.normal_(0.0, 0.5)

    seq = "AAACCCAUGGCUGAAUAAGGGCUACCUCAAAUUUCCCGGGAAAUUU"
    x_t = _encode_saluki6(seq, [6, 9, 12, 15], [9, 24], 64).unsqueeze(0)
    y_t = torch.tensor([1.25], dtype=torch.float32)

    # Verify main_loss alone does NOT touch trunk when decouple_trunk_grad=True, while aux_loss updates trunk cleanly
    model.set_training_epoch(3)
    model.train(True)
    model.zero_grad(set_to_none=True)
    y_hat = model(x_t)
    main_mse = ((y_hat - y_t) ** 2).mean()
    main_mse.backward(retain_graph=True)
    assert model.trunk.conv0.weight.grad is None
    assert model.motif_branch.stem_convs[0].weight.grad is not None

    # Now verify eval() DeepSHAP conservation with motif_feat_dropout=0.40 and decouple_trunk_grad=True
    model.eval()
    x_np = x_t.numpy().astype(np.int8)
    predictor = Predictor(model, device="cpu", batch_size=2)
    gen = ReferenceGenerator(ReferenceConfig(strategy="3utr-mono", n_references=3, seed=19), schema="saluki6")
    ev = evaluate_references(x_np, _TargetPredictor(predictor, target=0, batch_size=2), gen, confidence_threshold=0.0, progress=False)
    res = compute_deep_shap_attributions(x_np, predictor, gen, ev, ig_points=8, max_ig_points=16, progress=False)
    assert ev.diagnostics[0].convergence_pass is True
    assert res.unresolved_convergence_indices.size == 0


def test_barlow_decorrelation_and_cross_bank_diversity_loss():
    torch.manual_seed(97)
    model = SalukiDeNovoMotif(
        filters=6,
        kernel_size=3,
        num_layers=2,
        dropout=0.0,
        augment_shift=0,
        gate_mode="pos_local",
        motif_channels=12,
        stem_kernels=(7, 7, 9),
        compose_kernel_size=3,
        pool_mode="sum_max",
        readout_mode="linear",
        decouple_trunk_grad=True,
        diversity_weight=0.5,
        feature_decorr_weight=1.5,
        l2_readout_weight=0.01,
    )
    seqs = [
        "AAACCCAUGGCUGAAUAAGGGCUACCUCAAAUUUCCCGGGAAAUUU",
        "GGGAAAUUGGCUGAAUAACCCUUAUUUAUUAGGGCCCAAAUUUGGG",
        "CCCUUUAUGGCUGAAUAAUUUGCACAAAGGGCCCUUUAAACCCGGG",
        "UUUGGGAUGGCUGAAUAACAGUAUUCCCAAAGGGUUUCCCAAAGGG",
        "AAAGGGCCCAUGGAAUAAGGGUGGUGCUAAAUUUCCCGGGAAAUUU",
        "CCCGGGAAAUUGGAAUAAUGUAAAUAUUGGGCCCAAAUUUGGGCCC",
    ]
    xb = torch.stack([_encode_saluki6(s, [6, 9, 12], [9, 20], 64) for s in seqs], dim=0)
    model.train(True)
    y_hat = model(xb)
    reg = model.regularization_loss()
    assert reg.requires_grad and float(reg.item()) > 0.0
    (y_hat.sum() + reg).backward()
    assert model.motif_branch.compose_conv.weight.grad is not None




