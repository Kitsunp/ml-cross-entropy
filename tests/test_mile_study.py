"""Independent CPU checks for the detached rules and held-out byte diagnostics."""

import math
import sys

import pytest
import torch
import torch.nn.functional as F

from benchmark import mile_text, mile_variants

RULES = "CE M05 M1 M16 E16 I05 I1 C1 R1 R2 P1 Q1 Q2 S1 F05 F1 F2 D2 L2 R4 H1".split()


def _raw(rule, h, loss, vocab):
    h = min(math.log(vocab), max(0, h))
    c = 1 - h / math.log(vocab)
    q = math.exp(-loss)
    r = 1 - q
    return {
        "CE": 1,
        "M05": math.sqrt(1 + h),
        "M1": 1 + h,
        "M16": (1 + h) ** 16,
        "E16": (1 + h) ** 16,
        "I05": 1 / math.sqrt(1 + h),
        "I1": 1 / (1 + h),
        "C1": 1 + c,
        "R1": 1 + c * r,
        "R2": 1 + 2 * c * r,
        "P1": 1 + 4 * q * r,
        "Q1": 1 + q,
        "Q2": 1 + 2 * q,
        "S1": 1 + c * h / (1 + h),
        "F05": 1 + r / 2,
        "F1": 1 + r,
        "F2": 1 + 2 * r,
        "D2": 1 + 2 * r / (1 + h),
        "L2": 1 + 2 * r / (1 + loss),
        "R4": 1 + 4 * c * r,
        "H1": 1 + c * r**2,
    }[rule]


def _reference(rule, entropy, nll, vocab):
    raw = [_raw(rule, h, loss, vocab) for h, loss in zip(entropy.tolist(), nll.tolist())]
    w = torch.tensor(raw, dtype=torch.float64) * (len(raw) / math.fsum(raw))
    if rule == "E16":
        # Find the largest feasible interpolation by ESS itself, independently of variance.
        lo, hi = 0.0, 1.0
        for _ in range(55):
            alpha = (lo + hi) / 2
            test = 1 + alpha * (w - 1)
            if test.sum() ** 2 >= 0.8 * len(raw) * test.square().sum():
                lo = alpha
            else:
                hi = alpha
        w = 1 + lo * (w - 1)
    return w


@pytest.mark.parametrize("rule", RULES)
def test_scores_match_scalar_definition_and_ess_bounds(rule):
    assert rule in mile_variants.RECIPES
    vocab = 256
    h = torch.tensor([-1e-6, 0, 0.3, 1, 1.2, 5.55], dtype=torch.float64, requires_grad=True)
    nll = torch.tensor([0, 1e-8, 0.3, 1.2, 4, 1000], dtype=torch.float64, requires_grad=True)
    w = mile_variants.weights(rule, h, nll, vocab)
    torch.testing.assert_close(w, _reference(rule, h, nll, vocab), rtol=1e-12, atol=1e-14)
    assert not w.requires_grad and (w > 0).all() and w.mean() == pytest.approx(1)
    assert mile_variants.weights(rule, h[:1], nll[:1], vocab).item() == pytest.approx(1)
    exponent = {"M05": 0.5, "M1": 1, "M16": 16, "E16": 16, "I05": 0.5, "I1": 1}
    limits = {"CE": 1, "F05": 1.5, "R2": 3, "Q2": 3, "F2": 3, "D2": 3, "L2": 3, "R4": 5}
    ratio = (1 + math.log(vocab)) ** exponent[rule] if rule in exponent else limits.get(rule, 2)
    assert w.max() / w.min() <= ratio * (1 + 1e-12)
    ess = w.mean().square() / w.square().mean()
    assert ess >= max(1 / len(w), 4 * ratio / (1 + ratio) ** 2) - 1e-12
    if rule == "E16":
        assert ess == pytest.approx(0.8)


@pytest.mark.parametrize("rule", ["F2", "R2"])
def test_residual_ess_lower_bound_is_tight(rule):
    loss = torch.tensor([0.0, 0.0, 0.0, 100.0])
    w = mile_variants.weights(rule, torch.zeros_like(loss), loss, 256)
    assert (1 / w.square().mean()).item() == pytest.approx(0.75)


@pytest.mark.parametrize("rule", RULES)
def test_dense_value_and_detached_gradient(rule):
    gen = torch.Generator().manual_seed(53)
    x = torch.randn((2, 9, 4), generator=gen) * torch.tensor([0.2, 1.0, 2.0, 4.0])
    logits = x.transpose(1, 2).requires_grad_()
    targets = torch.randint(9, (2, 4), generator=gen)
    loss = mile_variants.dense_loss(logits, targets, rule)
    (grad,) = torch.autograd.grad(loss, logits)
    p = logits.detach().double().reshape(-1, 9).softmax(-1)
    y = targets.flatten()
    nll = -p[torch.arange(len(y)), y].log()
    h = -torch.special.xlogy(p, p).sum(-1)
    w = _reference(rule, h, nll, 9)
    expected = (p - F.one_hot(y, 9)) * w[:, None] / len(y)
    assert loss.item() == pytest.approx((nll * w).mean().item(), rel=5e-6)
    torch.testing.assert_close(grad.double().reshape(-1, 9), expected, rtol=5e-6, atol=1e-7)


@pytest.fixture
def study(monkeypatch):
    # The CLI imports adjacent benchmark modules by their short names.
    monkeypatch.setitem(sys.modules, "mile_text", mile_text)
    monkeypatch.setitem(sys.modules, "mile_variants", mile_variants)
    from benchmark import mile_study

    return mile_study


def test_training_bins_use_prior_mass_stable_ties_and_conditional_entropy(study):
    freq, _ = study.groups(torch.tensor([0] * 14 + [9] * 2 + [2] * 2 + [7, 1]))
    # Prior masses for these IDs are 0%, 70%, 80%, 90%, 95% and 100% (unseen).
    assert freq[[0, 2, 9, 1, 7, 3]].tolist() == [0, 0, 1, 1, 2, 2]
    # Uniform successor counts straddle both entropy thresholds, 2.3 and 2.6 nats.
    pairs = [(240 + i, j) for i, size in enumerate((9, 10, 13, 14)) for j in range(size)]
    _, context = study.groups(torch.tensor(pairs).flatten())
    assert context[240:244].tolist() == [0, 1, 1, 2]


@pytest.mark.parametrize("sizes", [(1,), (4,), (8,), (8, 1), (8, 4), (8, 4, 3)])
def test_diagnostics_cover_targets_once_and_normalize_per_window(study, monkeypatch, sizes):
    monkeypatch.setattr(study, "B", 2)
    monkeypatch.setattr(study, "T", 4)
    monkeypatch.setattr(study, "V", 7)
    calls = []
    table = torch.randn((7, 7), generator=torch.Generator().manual_seed(17))

    class Lookup(torch.nn.Module):
        head = torch.nn.Identity()

        def forward(self, x):
            assert not self.training and not torch.is_grad_enabled()
            calls.append(x.flatten())
            return table[x]

    n = sum(sizes)
    data = (torch.arange(n + 1) * 3 + 1) % 7
    freq, context = torch.arange(7) % 3, (torch.arange(7) + 1) % 3
    model = Lookup()
    out = study.diagnostics(model, data, (freq, context), "R2")
    assert model.training and out["n"] == n
    assert tuple(map(len, calls)) == sizes
    torch.testing.assert_close(torch.cat(calls), data[:-1])
    p = table[data[:-1]].double().softmax(-1)
    y = data[1:]
    nll = -p[torch.arange(n), y].log()
    h = -torch.special.xlogy(p, p).sum(-1)
    blocks = zip(h.split(sizes), nll.split(sizes))
    w = torch.cat([_reference("R2", ent, loss, 7) for ent, loss in blocks])
    sq = (p - F.one_hot(y, 7)).square().sum(-1)
    assert out["ce"] == pytest.approx(nll.mean().item())
    assert out["entropy"] == pytest.approx(h.mean().item())
    assert out["accuracy"] == pytest.approx((p.argmax(1) == y).double().mean().item())
    assert out["confidence"] == pytest.approx(p.amax(1).mean().item())
    assert out["ess_fraction"] == pytest.approx(1 / w.square().mean().item())
    ratio = (sq * w.square()).sum() / sq.sum()
    assert out["squared_logit_grad_ratio"] == pytest.approx(ratio.item())
    for key, ids in (("frequency", freq[y]), ("context", context[data[:-1]])):
        assert len(out[key]) == 3
        for i, part in enumerate(out[key]):
            mask = ids == i
            if not mask.any():
                assert part == [0, None, None]
            else:
                assert part[0] == mask.sum().item()
                assert part[1] == pytest.approx(nll[mask].mean().item())
                assert part[2] == pytest.approx(w[mask].mean().item())


@pytest.mark.parametrize("arm,coefficient", [("B01", 0.05), ("B1", 0.5), ("PB2", -1 / 3)])
def test_proper_controls_use_the_full_gradient(arm, coefficient):
    x = torch.randn(3, 4, 7, generator=torch.Generator().manual_seed(53), requires_grad=True)
    y = torch.arange(12).reshape(3, 4) % 7
    loss = mile_variants.dense_loss(x, y, arm)
    p = x.double().softmax(-1)
    diff = p - F.one_hot(y, 7)
    ref = F.cross_entropy(x.double().flatten(0, 1), y.flatten()) + (
        coefficient * diff.square().sum(-1).mean()
    )
    torch.testing.assert_close(loss, ref.float())
    torch.testing.assert_close(torch.autograd.grad(loss, x), torch.autograd.grad(ref, x))


@pytest.mark.parametrize("arm", ["CE", "PB2"])
def test_saturated_probabilities_keep_json_finite(study, monkeypatch, arm):
    import json

    monkeypatch.setattr(study, "V", 3)
    monkeypatch.setattr(study, "T", 2)

    class Saturated(torch.nn.Module):
        head = torch.nn.Identity()

        def forward(self, x):
            return 500 * F.one_hot(x, 3).float()

    data = torch.zeros(5, dtype=torch.long)
    stats = study.diagnostics(Saturated(), data, study.groups(data), arm)
    assert stats["squared_logit_grad_ratio"] is None
    assert (stats["ess_fraction"] is None) == (arm == "PB2")
    json.dumps(stats, allow_nan=False)
