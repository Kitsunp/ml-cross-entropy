"""CPU checks for the dense causal transfer and proper entropy score."""

import math
import sys

import pytest
import torch
import torch.nn.functional as F

from benchmark import mile_text
from benchmark import mile_variants as variants
from scripts import summarize_mile_study as registry

ALTERNATIVES = ("CA05", "CR05", "CU1", "PC1")


def _transfers(loss, width, vocab, sign):
    """Debit the second successor and credit the first, one event at a time."""
    out = torch.ones_like(loss)
    for start in range(0, len(loss), width):
        end = min(start + width, len(loss))
        for i in range(start, end - 2):
            amount = sign * 0.5 * loss[i] / (loss[i] + math.log(vocab))
            out[i + 1] += amount
            out[i + 2] -= amount
    return out


def test_registry_covers_dense_only_scores():
    assert set(ALTERNATIVES) <= set(variants.RECIPES) - set(variants.NATIVE)
    assert set(variants.PROPER) == registry.PROPER
    assert registry.ARMS | registry.PROPER == {*variants.RECIPES, "A2"}


@pytest.mark.parametrize("width", [1, 2, 3, 5, 128])
def test_causal_transfer_mass_direction_and_ess(width):
    loss = torch.tensor([0.0, 1000.0, 0.7, 5.0] * width, dtype=torch.float64)
    a, b = [
        variants.weights(name, None, loss.requires_grad_(), 7, window_size=width)
        for name in ("CA05", "CR05")
    ]
    assert not a.requires_grad and not b.requires_grad
    torch.testing.assert_close(a, _transfers(loss.detach(), width, 7, 1))
    torch.testing.assert_close(a + b, torch.full_like(a, 2))
    for w in (a, b):
        rows = w.reshape(-1, width)
        assert w.min() >= 0.5 and w.max() <= 1.5
        torch.testing.assert_close(rows.mean(1), torch.ones_like(rows[:, 0]))
        assert (rows.square().mean(1).reciprocal() >= 0.8 - 1e-14).all()
    torch.testing.assert_close(a.square().sum(), b.square().sum())


@pytest.mark.parametrize("name", ["CA05", "CR05"])
def test_weights_use_only_visible_targets_in_the_same_window(name):
    loss = torch.arange(12, dtype=torch.float64)
    before = variants.weights(name, None, loss, 5, window_size=6)
    loss[2:] += 20
    after = variants.weights(name, None, loss, 5, window_size=6)
    torch.testing.assert_close(before[:3], after[:3])
    assert before[3] != after[3]
    torch.testing.assert_close(after[6:], variants.weights(name, None, loss[6:], 5, window_size=6))
    loss[4:6] = 0
    torch.testing.assert_close(after, variants.weights(name, None, loss, 5, window_size=6))


@pytest.mark.parametrize("width", [None, 0, -1, True, 2.5, 4])
def test_causal_weights_require_complete_windows(width):
    with pytest.raises(ValueError, match="window_size"):
        variants.weights("CA05", None, torch.zeros(6), 7, window_size=width)


@pytest.mark.parametrize("name", ALTERNATIVES)
def test_value_and_logit_gradient_against_analytic_form(name):
    gen = torch.Generator().manual_seed(277)
    x = torch.randn(2, 7, 5, generator=gen).transpose(1, 2).requires_grad_()
    y = torch.randint(7, (2, 6), generator=gen)[:, 1:]
    actual = variants.dense_loss(x, y, name)
    (grad,) = torch.autograd.grad(actual, x)

    p = x.detach().double().reshape(-1, 7).softmax(-1)
    target = F.one_hot(y.reshape(-1), 7)
    nll = -(target * p.log()).sum(-1)
    h = -torch.special.xlogy(p, p).sum(-1)
    log_v = math.log(7)
    if name in ("CA05", "CR05"):
        w = _transfers(nll, 5, 7, 1 if name == "CA05" else -1)
    else:
        w = 2 - h / log_v
    expected = nll * w
    derivative = w[:, None] * (p - target)
    if name == "PC1":
        expected += h.square() / (2 * log_v)
        derivative += ((nll - h) / log_v)[:, None] * p * (p.log() + h[:, None])
    assert actual.item() == pytest.approx(expected.mean().item(), rel=2e-6)
    torch.testing.assert_close(
        grad.double().reshape(-1, 7), derivative / y.numel(), rtol=2e-5, atol=5e-8
    )


@pytest.mark.parametrize("name", ALTERNATIVES)
def test_single_class_reduces_to_ce(name):
    x = torch.randn(2, 4, 1, requires_grad=True)
    y = torch.zeros(2, 4, dtype=torch.long)
    loss = variants.dense_loss(x, y, name)
    assert loss.item() == 0
    torch.testing.assert_close(torch.autograd.grad(loss, x)[0], torch.zeros_like(x))


def test_pc1_regret_equals_weighted_kl_plus_entropy_gap():
    eta = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    p = torch.tensor([0.1, 0.2, 0.7], dtype=torch.float64)

    def risk(distribution):
        logits = distribution.log().reshape(1, 1, -1)
        scores = [variants.dense_loss(logits, torch.tensor([[i]]), "PC1") for i in range(3)]
        return eta @ torch.stack(scores).double()

    h = -p @ p.log()
    true_h = -eta @ eta.log()
    gap = risk(p) - risk(eta)
    kl = eta @ (eta.log() - p.log())
    expected = (2 - h / math.log(3)) * kl + (h - true_h).square() / (2 * math.log(3))
    assert gap.item() == pytest.approx(expected.item()) and gap > 0


@pytest.mark.parametrize("name", ALTERNATIVES)
def test_diagnostics_include_short_final_window_and_raw_scale(monkeypatch, name):
    monkeypatch.setitem(sys.modules, "mile_text", mile_text)
    monkeypatch.setitem(sys.modules, "mile_variants", variants)
    from benchmark import mile_study as study

    monkeypatch.setattr(study, "B", 2)
    monkeypatch.setattr(study, "T", 5)
    monkeypatch.setattr(study, "V", 7)
    table = torch.randn(7, 7, generator=torch.Generator().manual_seed(19)) * 2

    class Lookup(torch.nn.Module):
        head = torch.nn.Identity()

        def forward(self, tokens):
            return table[tokens]

    # One full two-window batch, one complete window, then a three-target tail.
    data = torch.arange(19) % 7
    bins = torch.arange(7) % 3
    result = study.diagnostics(Lookup(), data, (bins, bins), name)
    registry._validate_score(result, name in registry.PROPER)
    p = table[data[:-1]].double().softmax(-1)
    nll = -p[torch.arange(18), data[1:]].log()
    assert result["n"] == 18 and result["ce"] == pytest.approx(nll.mean().item())
    if name == "PC1":
        assert result["ess_fraction"] is None and result["squared_logit_grad_ratio"] is None
        for group in ("frequency", "context"):
            assert all(row[2] is None for row in result[group])
        return
    if name == "CU1":
        h = -torch.special.xlogy(p, p).sum(-1)
        w = 2 - h / math.log(7)
        assert w.mean() > 1
        assert not variants.weights(name, h.requires_grad_(), nll, 7).requires_grad
    else:
        w = _transfers(nll, 5, 7, 1 if name == "CA05" else -1)
    norm = (p - F.one_hot(data[1:], 7)).square().sum(-1)
    assert result["ess_fraction"] == pytest.approx(float(w.sum().square() / (18 * w.dot(w))))
    assert result["squared_logit_grad_ratio"] == pytest.approx(
        float(norm @ w.square() / norm.sum())
    )
    for group, ids in (("frequency", data[1:]), ("context", data[:-1])):
        for i, row in enumerate(result[group]):
            assert row[2] == pytest.approx(w[bins[ids] == i].mean().item())
