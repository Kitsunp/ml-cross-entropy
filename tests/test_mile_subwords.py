"""CPU-only checks of the subword protocol on synthetic IDs and fixed distributions."""

import hashlib
import json
import math

import numpy as np
import pytest
import torch

from benchmark import mile_subwords as study


def test_corpus_id_rejects_a_valid_but_different_encoding(monkeypatch):
    meta = {k: {"sha256": k} for k in ("train", "valid", "tokenizer")}
    expected = study.digest({k: k for k in meta})
    monkeypatch.setattr(study, "CORPUS", expected)
    assert study.corpus_id(meta) == expected
    meta["valid"]["sha256"] = "other"
    with pytest.raises(ValueError, match="registered"):
        study.corpus_id(meta)


def test_untied_model_is_causal_and_accepts_plan_dtype():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = study.SubwordLM(vocab=17, length=8, width=12, layers=2, heads=3).eval()
    assert model.token.weight.data_ptr() != model.head.weight.data_ptr()
    ids = torch.arange(16, dtype=torch.int32).reshape(2, 8)
    changed = ids.clone()
    changed[0, 4:] = 16
    with torch.no_grad():
        first = model.head(model(ids))
        second = model.head(model(changed))
        torch.testing.assert_close(first, model.head(model(ids.long())))
    torch.testing.assert_close(first[0, :4], second[0, :4], rtol=0, atol=0)
    torch.testing.assert_close(first[1], second[1], rtol=0, atol=0)
    assert not torch.equal(first[0, 4:], second[0, 4:])


def test_plan_is_seeded_and_shares_only_one_context_id():
    ids = np.arange(45, dtype="<u2")

    def plan(seed, steps=4):
        return study.sampling_plan(ids, seed, steps=steps, batch=2, length=5)

    original = plan(17)
    assert original.dtype == torch.int32 and original.shape == (4, 2, 6)
    assert torch.equal(original[:2], plan(17, steps=2))
    assert not torch.equal(original, plan(53))
    assert torch.equal(original, plan(17))
    assert (original.diff(dim=-1) == 1).all()
    assert original[:, :, 1:].flatten().sort().values.tolist() == list(range(1, 41))
    with pytest.raises(ValueError, match="distinct targets"):
        plan(17, steps=5)


def test_learning_rate_is_one_based_and_deterministic():
    rates = [study.rate(i) for i in range(1, study.STEPS + 1)]
    assert rates[0] == pytest.approx(study.PEAK_LR / 440)
    assert rates[439] == study.PEAK_LR
    assert rates[(study.STEPS + 440) // 2 - 1] == pytest.approx(study.PEAK_LR * 0.55)
    assert rates[-1] == pytest.approx(study.PEAK_LR * 0.1)
    assert all(a < b for a, b in zip(rates[:439], rates[1:440]))
    assert all(a > b for a, b in zip(rates[439:], rates[440:]))
    assert rates == [study.rate(i) for i in range(1, study.STEPS + 1)]
    for bad in (0, study.STEPS + 1):
        with pytest.raises(ValueError):
            study.rate(bad)


def test_frequency_boundaries_use_training_mass_before_each_id():
    train = np.array([0] * 14 + [9, 9, 2, 2, 7, 1], dtype="<u2")
    bins = study.training_bins(train, vocab=12)
    # Stable ID order breaks count ties. Prior mass is 0, 70, 80, 90, 95 and 100 percent.
    assert bins[[0, 2, 9, 1, 7, 3]].tolist() == [0, 0, 1, 1, 2, 2]


def test_streams_bind_train_and_valid_to_their_sources(tmp_path, monkeypatch):
    def digest(raw):
        return hashlib.sha256(raw).hexdigest()

    shards = {"train": digest(b"first"), "valid": digest(b"second")}
    monkeypatch.setattr(study, "SHARDS", shards)
    meta = dict(
        format="uint16-le", fit_rows=100000, vocab=study.V, tokenizer={"sha256": digest(b"{}")}
    )
    (tmp_path / "tokenizer.json").write_bytes(b"{}")
    manifest = tmp_path / "manifest.json"
    for name, offset in (("train", 0), ("valid", 1024)):
        ids = np.arange(offset, offset + 513, dtype="<u2")
        ids.tofile(tmp_path / (name + ".bin"))
        meta[name] = dict(
            tokens=len(ids), parquet_sha256=shards[name], sha256=digest(ids.tobytes())
        )
    manifest.write_text(json.dumps(meta))
    _, train, valid = study.streams(tmp_path)
    assert np.array_equal(valid, np.arange(1024, 1537))
    plan = study.sampling_plan(train, 17, steps=1, batch=2)
    assert plan.max().item() < valid.min()
    assert (study.training_bins(train)[valid.astype(np.int64)] == 2).all()
    del train, valid
    meta["train"], meta["valid"] = meta["valid"], meta["train"]
    manifest.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="Unexpected source"):
        study.streams(tmp_path)
    meta["train"], meta["valid"] = meta["valid"], meta["train"]
    manifest.write_text(json.dumps(meta))
    (tmp_path / "valid.bin").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="valid"):
        study.streams(tmp_path)


class _Lookup(torch.nn.Module):
    def __init__(self, logits):
        super().__init__()
        self.head = torch.nn.Identity()
        self.table = logits
        self.calls = []

    def forward(self, ids):
        assert not self.training and not torch.is_grad_enabled()
        self.calls.append(ids.clone())
        return self.table[ids]


@pytest.mark.parametrize("arm", ["CE", "M1", "F2", "R2"])
@pytest.mark.parametrize("blocks", [(1,), (4,), (8,), (8, 1), (8, 4), (8, 4, 3)])
def test_validation_uses_every_target_and_pools_confidence_bins(arm, blocks):
    n = sum(blocks)
    vocab = 17
    ids = torch.arange(n + 1)
    bins = torch.arange(vocab) % 3
    # Even rows predict the next ID. Odd rows miss in the same calibration bin.
    top = torch.tensor([0.54, 0.58, 0.31, 0.36, 0.87, 0.83, 0.94, 0.91] * 2, dtype=torch.float64)[
        :n
    ]
    p = ((1 - top[:, None]) / (vocab - 1)).expand(n, vocab).clone()
    p[ids[:-1], ids[1:] + ids[:-1] % 2] = top
    model = _Lookup(p.log().float())
    out = study.evaluate(model, ids, bins, arm, length=4, batch_size=2)
    assert out["n"] == n and model.training
    assert tuple(call.numel() for call in model.calls) == blocks
    assert all(call.size(1) <= 4 and call.size(0) <= 2 for call in model.calls)
    assert torch.equal(torch.cat([call.flatten() for call in model.calls]), ids[:-1])
    q = p[ids[:-1], ids[1:]]
    nll = -q.log()
    h = -(p * p.log()).sum(-1)
    hit = (ids[:-1] % 2 == 0).double()
    brier = (p - torch.nn.functional.one_hot(ids[1:], vocab)).square().sum(-1)
    raw = {
        "CE": torch.ones_like(h),
        "M1": 1 + h,
        "F2": 3 - 2 * q,
        "R2": 1 + 2 * (1 - h / math.log(vocab)) * (1 - q),
    }[arm]
    w = torch.cat([chunk / chunk.mean() for chunk in raw.split(blocks)])
    ece = 0.0
    for i in range(10):
        keep = (top >= i / 10) & (top < (i + 1) / 10)
        if keep.any():
            ece += int(keep.sum()) * abs(float(top[keep].mean() - hit[keep].mean())) / n
    assert out["ece10"] == pytest.approx(ece, abs=1e-7)
    assert out["ce"] == pytest.approx(nll.mean().item())
    assert out["entropy"] == pytest.approx(h.mean().item())
    assert out["accuracy"] == pytest.approx(hit.mean().item())
    assert out["confidence"] == pytest.approx(top.mean().item())
    assert out["brier"] == pytest.approx(brier.mean().item())
    assert out["ess_fraction"] == pytest.approx(1 / w.square().mean().item())
    assert out["squared_logit_grad_ratio"] == pytest.approx(
        float((brier * w.square()).sum() / brier.sum())
    )
    for name, membership in (("context", bins[ids[:-1]]), ("frequency", bins[ids[1:]])):
        for i in range(3):
            keep = membership == i
            part = out[name][i]
            if keep.any():
                assert part == pytest.approx(
                    [int(keep.sum()), float(nll[keep].mean()), float(w[keep].mean())]
                )
            else:
                assert part == [0, None, None]


def test_brier_preserves_small_nonzero_residual_and_saturated_confidence():
    logits = torch.tensor([[10.0, 0.0], [0.0, 1000.0]])
    bins = torch.tensor([0, 1])
    out = study.evaluate(_Lookup(logits), torch.tensor([0, 0, 0]), bins, "CE")
    expected = 2 / (1 + math.exp(10)) ** 2
    assert out["brier"] == pytest.approx(expected, rel=1e-3, abs=0)
    assert out["squared_logit_grad_ratio"] == pytest.approx(1)
    perfect = study.evaluate(_Lookup(logits), torch.tensor([1, 1]), bins, "CE")
    assert perfect["squared_logit_grad_ratio"] is None
    wrong = study.evaluate(_Lookup(logits), torch.tensor([1, 0]), bins, "CE")
    assert wrong["ece10"] == 1 and wrong["brier"] == 2
