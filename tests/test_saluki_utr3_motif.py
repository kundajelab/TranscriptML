from __future__ import annotations

from pathlib import Path
import warnings

import numpy as np
import pytest
import torch
from tangermeme.deep_lift_shap import deep_lift_shap

from transcriptml.interpret.ablation import enumerate_motif_instances
from transcriptml.interpret.deep_shap import (
    ReferenceConfig,
    ReferenceGenerator,
    _TargetPredictor,
    _adapt_attribution_model,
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
from transcriptml.models.saluki_utr3_motif import (
    DEFAULT_CONSERVED_3UTR_MOTIFS,
    FixedMotifUTR3Branch,
    SalukiUTR3Motif,
)
from transcriptml.training.optim import build_optimizer, build_scheduler
from transcriptml.training.trainer import TrainConfig


BASES = "ACGU"


def _encode_saluki6(seq: str, codon_starts: list[int], total_length: int = 128) -> torch.Tensor:
    assert len(seq) <= total_length
    x = torch.zeros((6, total_length), dtype=torch.float32)
    for pos, ch in enumerate(seq.upper().replace("T", "U")):
        x[BASES.index(ch), pos] = 1.0
    for c_pos in codon_starts:
        x[4, c_pos] = 1.0
    return x


def test_registry_defaults_and_parameter_counts():
    defaults = model_default_params("saluki_utr3_motif")
    assert defaults["seq_depth"] == 6
    assert defaults["filters"] == 64
    assert defaults["kernel_size"] == 5
    assert defaults["num_layers"] == 5
    assert defaults["dropout"] == pytest.approx(0.15)
    assert defaults["augment_shift"] == 3
    assert defaults["head_layernorm"] is True
    assert defaults["pooling"] == "max"
    assert defaults["use_optimal_head"] is True
    assert defaults["use_optimal_backbone"] is False
    assert defaults["spatial_dropout"] is False
    assert defaults["motif_lr"] == pytest.approx(5e-4)
    assert defaults["motif_weight_decay"] == pytest.approx(1e-2)

    assert len(DEFAULT_CONSERVED_3UTR_MOTIFS) == 36
    model = build_model("saluki_utr3_motif")
    assert isinstance(model, SalukiUTR3Motif)
    assert model.motif_branch.num_motifs == 36
    assert model.motif_branch.kernel_size == 11
    assert model.motif_branch.conv.weight.requires_grad is False
    assert model.motif_branch.conv.bias.requires_grad is False
    assert torch.count_nonzero(model.motif_branch.linear_skip.weight) == 0
    assert torch.count_nonzero(model.motif_branch.linear_skip.bias) == 0
    assert torch.count_nonzero(model.motif_branch.mlp[-1].bias) == 0

    counts = count_model_parameters("saluki_utr3_motif")
    assert counts["non_trainable_params"] == 36 * 4 * 11 + 36


def test_forward_backward_shapes_shared_shift_and_gradients():
    torch.manual_seed(7)
    model = SalukiUTR3Motif(filters=8, num_layers=2, augment_shift=3)
    seq1 = "AAACCCAUGGCUGAAUAAGGGCUACCUCAAACCC"
    seq2 = "AAACCCAUGGCUGAAUAAAAAUUAUUUAUUACCC"
    codons = [6, 9, 12, 15]
    x = torch.stack([_encode_saluki6(seq1, codons, 96), _encode_saluki6(seq2, codons, 96)], dim=0)

    model.eval()
    out_bcl = model(x)
    out_blc = model(x.transpose(1, 2))
    assert out_bcl.shape == (2,)
    assert out_blc.shape == (2,)
    torch.testing.assert_close(out_bcl, out_blc)

    # Verify shared StochasticShift feeds identical shifted inputs to both branches
    captured: dict[str, torch.Tensor] = {}

    def hook(name: str):
        def _fn(_mod, args):
            captured[name] = args[0].detach().clone()

        return _fn

    h1 = model.trunk.conv0.register_forward_pre_hook(hook("trunk"))
    h2 = model.motif_branch.register_forward_pre_hook(hook("motif"))
    try:
        model.train()
        torch.manual_seed(1234)
        pred = model(x)
        assert pred.shape == (2,)
        assert torch.equal(captured["trunk"], captured["motif"])
    finally:
        h1.remove()
        h2.remove()

    # Verify backward pass: frozen conv gets no grad, trunk + skip + hidden MLP get non-zero grads from step 1
    model.zero_grad(set_to_none=True)
    loss = ((pred - torch.tensor([1.5, -0.5])) ** 2).mean()
    loss.backward()

    assert model.motif_branch.conv.weight.grad is None
    assert model.motif_branch.conv.bias.grad is None
    assert model.motif_branch.linear_skip.weight.grad is not None
    assert torch.count_nonzero(model.motif_branch.linear_skip.weight.grad) > 0
    assert model.motif_branch.mlp[0].weight.grad is not None
    assert torch.count_nonzero(model.motif_branch.mlp[0].weight.grad) > 0
    assert model.motif_branch.mlp[-1].weight.grad is not None
    assert torch.count_nonzero(model.motif_branch.mlp[-1].weight.grad) > 0
    assert model.trunk.conv0.weight.grad is not None


def test_utr3_masking_and_exact_motif_matching():
    branch = FixedMotifUTR3Branch().eval()
    motifs = list(DEFAULT_CONSERVED_3UTR_MOTIFS)
    let7_idx = motifs.index("CUACCUC")
    polyc7_idx = motifs.index("CCCUCCC")
    polyc6_idx = motifs.index("CCCUCC")
    pre_idx = motifs.index("UGUAHAUA")

    # 1. CUACCUC in 5' UTR -> 0.0 in 3' UTR branch
    # 5' UTR: AAACUACCUCAA (12 nt, 0..11)
    # CDS: AUG GCU GAA UAA (12 nt, codons at 12, 15, 18, 21 -> cds_end = 24)
    # 3' UTR: GGGAAAUUU (9 nt, 24..32)
    x_utr5 = _encode_saluki6("AAACUACCUCAAAUGGCUGAAUAAGGGAAAUUU", [12, 15, 18, 21], 80)

    # 2. CUACCUC inside CDS -> 0.0 in 3' UTR branch
    # 5' UTR: AAA (0..2)
    # CDS: AUG CUACCU CAA UAA (15 nt: AUG=3, CUA=6, CCU=9, CAA=12, UAA=15 -> cds_end = 18; contains CUACCUC at 6..12!)
    # 3' UTR: GGGAAAUUU (18..26)
    x_cds = _encode_saluki6("AAAAUGCUACCUCAAUAAGGGAAAUUU", [3, 6, 9, 12, 15], 80)

    # 3. CUACCUC straddling stop codon / 3' UTR boundary -> 0.0 in 3' UTR branch
    # Codons at 3, 6, 9, 12, 15 -> cds_end = 18; CUACCUC at 12..19 straddles 12..17 (CDS) and 18 (3' UTR)
    x_straddle = _encode_saluki6("AAAAUGGCUGCCCUACCUCAAGGG", [3, 6, 9, 12, 15], 80)
    assert "AAAAUGGCUGCCCUACCUCAAGGG"[12:19] == "CUACCUC"

    # 4. CUACCUC strictly inside 3' UTR -> +1.0 raw count
    x_utr3_one = _encode_saluki6("AAAAUGGCUGAAUAAGGGCUACCUCAAAUUU", [3, 6, 9, 12], 80)

    # 5. Two CUACCUC sites in 3' UTR -> +2.0 raw count
    x_utr3_two = _encode_saluki6("AAAAUGGCUGAAUAAGGGCUACCUCAAACUACCUCUUU", [3, 6, 9, 12], 80)

    # 6. CCCUCCC in 3' UTR -> 0.0 on CUACCUC, +1.0 on CCCUCCC, +1.0 on CCCUCC (prefix CCCUCC)
    x_polyc = _encode_saluki6("AAAAUGGCUGAAUAAGGGCCCUCCCAAAUUU", [3, 6, 9, 12], 80)

    # 7. PRE IUPAC H=A/C/U: UGUAAAUA, UGUACAUA, UGUAUAUA match (+3.0), while UGUAGAUA does not (0.0)
    x_pre_match = _encode_saluki6(
        "AAAAUGGCUGAAUAAUGUAAAUAUGUACAUAUGUAUAUAGGG", [3, 6, 9, 12], 80
    )
    x_pre_mismatch = _encode_saluki6("AAAAUGGCUGAAUAAUGUAGAUAGGG", [3, 6, 9, 12], 80)

    # 8. Non-coding transcript (no CDS marks) with CUACCUC -> 0.0
    x_noncoding = _encode_saluki6("AAACUACCUCGGGAAAUUU", [], 80)

    batch = torch.stack(
        [
            x_utr5,
            x_cds,
            x_straddle,
            x_utr3_one,
            x_utr3_two,
            x_polyc,
            x_pre_match,
            x_pre_mismatch,
            x_noncoding,
        ],
        dim=0,
    )
    counts_raw, counts_end, log_u3_len = branch.scan_features(batch)

    assert counts_raw[0, let7_idx].item() == pytest.approx(0.0)
    assert counts_raw[1, let7_idx].item() == pytest.approx(0.0)
    assert counts_raw[2, let7_idx].item() == pytest.approx(0.0)
    assert counts_raw[3, let7_idx].item() == pytest.approx(1.0)
    assert counts_end[3, let7_idx].item() > 0.0
    assert counts_raw[4, let7_idx].item() == pytest.approx(2.0)
    assert counts_raw[5, let7_idx].item() == pytest.approx(0.0)
    assert counts_raw[5, polyc7_idx].item() == pytest.approx(1.0)
    assert counts_raw[5, polyc6_idx].item() == pytest.approx(1.0)
    assert counts_raw[6, pre_idx].item() == pytest.approx(3.0)
    assert counts_raw[7, pre_idx].item() == pytest.approx(0.0)
    assert counts_raw[8].sum().item() == pytest.approx(0.0)
    assert log_u3_len[8, 0].item() == pytest.approx(0.0)


def test_optimizer_parameter_groups_and_checkpoint_roundtrip(tmp_path: Path):
    cfg = TrainConfig(
        dataset="unused",
        output_dir=str(tmp_path),
        model={"name": "saluki_utr3_motif", "params": {"filters": 8, "num_layers": 1}},
        learning_rate=1e-4,
        weight_decay=0.0,
        lr_scheduler={"name": "cosine", "min_lr": 1e-5},
        epochs=250,
    )
    model = build_model(cfg.model)
    optimizer, _ = build_optimizer(model, cfg)
    assert len(optimizer.param_groups) == 2
    assert optimizer.param_groups[0]["lr"] == pytest.approx(1e-4)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.0)
    assert optimizer.param_groups[1]["lr"] == pytest.approx(5e-4)
    assert optimizer.param_groups[1]["weight_decay"] == pytest.approx(1e-2)

    opt_param_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert id(model.motif_branch.conv.weight) not in opt_param_ids
    assert id(model.motif_branch.conv.bias) not in opt_param_ids
    assert id(model.motif_branch.linear_skip.weight) in opt_param_ids
    assert id(model.trunk.conv0.weight) in opt_param_ids

    sched = build_scheduler(optimizer, cfg.lr_scheduler, epochs=250, steps_per_epoch=10)
    optimizer.step()
    sched.step_epoch()
    assert optimizer.param_groups[0]["lr"] < 1e-4
    assert optimizer.param_groups[1]["lr"] < 5e-4

    # Checkpoint save/load roundtrip
    model.eval()
    with torch.no_grad():
        model.motif_branch.linear_skip.weight[0, 0] = -0.75
    x = _encode_saluki6("AAAAUGGCUGAAUAAGGGCUACCUCAAAUUU", [3, 6, 9, 12], 64).unsqueeze(0)
    expected = model(x)

    ckpt_path = tmp_path / "saluki_utr3_motif.pt"
    save_checkpoint(ckpt_path, model, cfg.model, epoch=5, metrics={"val_pearson": 0.8})
    loaded, ckpt_data = load_checkpoint(ckpt_path)
    assert isinstance(loaded, SalukiUTR3Motif)
    assert loaded.motif_branch.conv.weight.requires_grad is False
    assert ckpt_data["epoch"] == 5
    torch.testing.assert_close(loaded(x), expected)


def test_tangermeme_deep_shap_compatibility():
    torch.manual_seed(19)
    model = SalukiUTR3Motif(
        filters=4,
        kernel_size=3,
        num_layers=1,
        dropout=0.0,
        augment_shift=0,
    ).eval()
    with torch.no_grad():
        # Give let-7 a clear causal weight so 3' UTR shuffle produces a strong delta
        model.motif_branch.linear_skip.weight[0, 0] = -1.5

    seq = "AAAAUGGCUGAAUAAGGGCUACCUCAAAUUUGGGCCC"
    x = _encode_saluki6(seq, [3, 6, 9, 12], 48).unsqueeze(0).numpy().astype(np.int8)

    # Verify adapter preserves predictions identically
    adapted = _adapt_attribution_model(model).eval()
    with torch.no_grad():
        torch.testing.assert_close(adapted(torch.tensor(x, dtype=torch.float32)), model(torch.tensor(x, dtype=torch.float32)))

    # 1. Test full TranscriptML reference-aware DeepSHAP pipeline (3utr-mono)
    predictor = Predictor(model, device="cpu", batch_size=4)
    generator = ReferenceGenerator(
        ReferenceConfig(strategy="3utr-mono", n_references=4, seed=11),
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
            convergence_atol=2e-3,
            convergence_rtol=0.02,
            progress=False,
        )
    diag = evaluation.diagnostics[0]
    assert diag.convergence_pass is True
    assert result.unresolved_convergence_indices.size == 0
    assert not any("treated as linear" in str(w.message) for w in caught)

    actual_attr = result.high_confidence_actual_attributions[0]  # (4, 48)
    let7_start = seq.index("CUACCUC")
    let7_attr_sum = float(actual_attr[:, let7_start : let7_start + 7].sum())
    utr5_attr_sum = float(np.abs(actual_attr[:, :3]).sum())
    assert let7_attr_sum < -0.5
    assert utr5_attr_sum == pytest.approx(0.0, abs=1e-6)

    # 2. Also test direct tangermeme.deep_lift_shap on FixedMotifUTR3Branch wrapper
    class _DirectBranchWrapper(torch.nn.Module):
        def __init__(self, branch: FixedMotifUTR3Branch) -> None:
            super().__init__()
            self.branch = branch

        def forward(self, bases: torch.Tensor, ann: torch.Tensor) -> torch.Tensor:
            return self.branch(torch.cat([bases, ann], dim=1)).unsqueeze(-1)

    wrapper = _DirectBranchWrapper(model.motif_branch).eval()
    refs = generator.generate(x[0], sequence_index=0).references
    assert refs is not None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        attr_direct = deep_lift_shap(
            wrapper,
            torch.tensor(x[:, :4], dtype=torch.float32),
            args=(torch.tensor(x[:, 4:], dtype=torch.float32),),
            references=torch.tensor(refs[:, :4], dtype=torch.float32).unsqueeze(0),
            hypothetical=False,
            only_warn=True,
            device="cpu",
            verbose=False,
        )
    with torch.no_grad():
        y_orig = model.motif_branch(torch.tensor(x, dtype=torch.float32)).item()
        y_refs = model.motif_branch(torch.tensor(refs, dtype=torch.float32)).mean().item()
    assert float(attr_direct.sum().item()) == pytest.approx(y_orig - y_refs, abs=1e-5)


def test_real_dataset_utr3_counts_match_enumerate_motif_instances():
    data_path = Path("/scratch/users/isvock/RNAStability/RDC_Cells/v2/Debug_Motifs/data/let7_only/X.npy")
    if not data_path.exists():
        pytest.skip("Workspace data/let7_only/X.npy not present")
    X = np.array(np.load(data_path, mmap_mode="r")[:200], copy=True)
    branch = FixedMotifUTR3Branch().eval()
    with torch.no_grad():
        counts_raw, _, _ = branch.scan_features(torch.as_tensor(X, dtype=torch.float32))

    motifs = list(DEFAULT_CONSERVED_3UTR_MOTIFS)
    for motif_str, query_str in [
        ("CUACCUC", "CUACCUC"),
        ("UGUAHAUA", "UGUA[A|C|U]AUA"),
        ("UUAUUUAUU", "UUAUUUAUU"),
        ("UGUUUGUUUGU", "UGUUUGUUUGU"),
    ]:
        idx = motifs.index(motif_str)
        instances = enumerate_motif_instances(X, query_str, region="3utr", schema="saluki6", progress=False)
        expected = np.zeros(X.shape[0], dtype=np.float32)
        for inst in instances:
            expected[inst.seq_index] += 1.0
        np.testing.assert_allclose(counts_raw[:, idx].numpy(), expected, atol=1e-6)
