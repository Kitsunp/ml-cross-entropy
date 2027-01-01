"""CPU controls for paired whole-model measurements. No native CUDA timing here."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from benchmark import compare_leviathan_lm as lm
from benchmark import mile_population


def test_full_fixture_geometry_and_rng_isolation():
    rng = torch.random.get_rng_state()
    model, batches, digest = lm._fixture(1729, 2, 1)
    cfg = model.embed.config
    assert tuple(batches.shape) == (6, 8, 128)
    assert len(batches.unique(dim=0)) == len(batches)
    assert (
        cfg.generator_num_modes,
        cfg.generator_d_seed,
        cfg.generator_num_knots,
        cfg.generator_krank,
    ) == (8, 128, 16, 64)
    assert cfg.dtype == torch.bfloat16 and model.head.weight.shape == (8192, 512)
    assert len(model.blocks) == 2
    assert all(b.self_attn.num_heads == 8 and b.dropout.p == 0 for b in model.blocks)
    assert digest == lm._fixture(1729, 2, 1)[-1] != lm._fixture(1730, 2, 1)[-1]
    assert torch.equal(torch.random.get_rng_state(), rng)


@pytest.fixture
def small(monkeypatch):
    for key, value in dict(B=2, T=5, V=32, D=16).items():
        monkeypatch.setattr(lm, key, value)
    model, windows, _ = lm._fixture(17, 1, 1)
    model.embed.use_reference = True
    return model, windows, torch.arange(lm.T), torch.ones(lm.T, lm.T, dtype=torch.bool).triu(1)


def test_causality_and_dense_validation_use_one_shift_per_sequence(small):
    model, windows, pos, causal = small
    ids = windows[-1]
    changed = ids.clone()
    changed[:, 3:] = (changed[:, 3:] + 1) % lm.V
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        z = model.head(lm._hidden(model, ids, pos, causal)).float()
        other = model.head(lm._hidden(model, changed, pos, causal)).float()
    torch.testing.assert_close(z[:, :3], other[:, :3])
    assert not torch.equal(z[:, 3:], other[:, 3:])
    ce, sample = lm._validation(model, ids, pos, causal)
    expected = torch.stack([F.cross_entropy(x[:-1], y[1:]) for x, y in zip(z, ids)]).mean()
    assert ce == pytest.approx(float(expected))
    np.testing.assert_array_equal(sample, z[:, -2].numpy())
    assert all(p.grad is None for p in model.parameters())


def test_real_adamw_update_and_exact_restoration_with_resident_moments(small):
    model, windows, pos, causal = small
    opt = torch.optim.AdamW(model.parameters(), lr=lm.LR, fused=True)
    flags = mile_population._flags("train", 0, "ce", lm.IMPL, False)
    initial = {name: p.clone() for name, p in model.state_dict().items()}

    def dense(hidden, weight, labels, **kwargs):
        assert kwargs == dict(impl="cce_kahan_full_c", shift=1, mu_loss_enabled=False)
        assert weight is model.head.weight and torch.equal(labels, windows[0])
        logits = F.linear(hidden, weight).float()
        return F.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())

    def update():
        result = lm._update(model, windows[0], pos, causal, opt, dense, flags)
        assert torch.isfinite(result) and not result.requires_grad
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert not torch.equal(model.head.weight, initial["head.weight"])
        assert not torch.equal(
            model.embed.generator.codebooks, initial["embed.generator.codebooks"]
        )
        return result

    first = update()
    changed = model.head.weight.detach().clone()
    resident = {id(v) for state in opt.state.values() for v in state.values()}
    lm._restore(model, initial, opt)
    assert all(torch.equal(model.state_dict()[k], v) for k, v in initial.items())
    assert all(p.grad is None for p in model.parameters())
    assert all(not torch.count_nonzero(v) for state in opt.state.values() for v in state.values())
    assert resident == {id(v) for state in opt.state.values() for v in state.values()}
    assert torch.equal(first, update()) and torch.equal(changed, model.head.weight)


def test_paired_comparison_reports_drift_and_rejects_unmatched_inputs(tmp_path):
    pair = {}
    for i, key in enumerate(("base", "candidate")):
        pair[key] = dict(
            input_sha256="A", dot=False, validation_before=4.0, validation_after=4.0 + i
        )
        np.savez(tmp_path / (key + ".npz"), train_loss=np.array([3.0, 4.0 + i]))
    lm._compare(pair, False, tmp_path)
    assert pair["drift"]["train_loss"]["relative_l2"] == pytest.approx(0.2)
    assert pair["drift"]["validation_after"] == 1
    pair["candidate"]["dot"] = True
    with pytest.raises(RuntimeError, match="policies"):
        lm._compare(pair, False, tmp_path)
    pair["candidate"]["input_sha256"] = "B"
    with pytest.raises(RuntimeError, match="differ"):
        lm._compare(pair, True, tmp_path)


def test_each_pair_replays_the_same_seed_and_alternates_arms(monkeypatch, tmp_path, capsys):
    calls = []

    def run(script, root, req):
        arm = "base" if root == tmp_path else "candidate"
        calls.append((arm, req["seed"]))
        assert req["check_only"] and Path(req["snapshot"]).stem == arm
        return {"cce": dict.fromkeys(("torch", "cuda", "triton", "gpu"))}, {"input_sha256": "x"}

    monkeypatch.setattr(lm, "_run", run)
    monkeypatch.setattr(sys, "argv", ["compare", str(tmp_path), "--check-only", "--pairs", "2"])
    lm.main()
    assert calls == [("base", 1729), ("candidate", 1729), ("candidate", 1730), ("base", 1730)]
    report = json.loads(capsys.readouterr().out)
    assert report["geometry"]["positions"] == 1024
    assert report["geometry"]["targets"] == 1016
    assert report["summary"] is None
