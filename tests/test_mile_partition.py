"""Independent checks for event, identity and repetition in protocol 4."""

import math

import pytest
import torch
import torch.nn.functional as F

from benchmark.mile_partition import (
    ARMS,
    SEEDS,
    B,
    T,
    V,
    components,
    entry_mask,
    evaluate,
    prepare,
    score,
    window_order,
)
from benchmark.mile_tail import entry_weights

IDS = torch.tensor([[1, 0, 1, 2, 1, 3], [0, 1, 0, 3, 2, 0]])
TAIL = torch.tensor([False, True, True, False])


def test_schedules_have_the_same_budget_and_exhaust_all_quarters():
    union = []
    for i, seed in enumerate(SEEDS):
        broad, neg = window_order(64, "broad", seed)
        repeat, idx = window_order(64, "repeat", seed)
        assert neg == -1 and idx == i
        assert torch.equal(broad.sort().values, torch.arange(64))
        assert len(broad) == len(repeat)
        retained = repeat[:16].sort().values
        union.append(retained)
        assert all(torch.equal(group.sort().values, retained) for group in repeat.chunk(4))
        assert torch.equal(window_order(64, "repeat", seed)[0], repeat)
    assert torch.equal(torch.cat(union).sort().values, torch.arange(64))


def test_excluded_bytes_cannot_affect_repeat_lookup_or_entry_rate():
    n = B * 8
    ids, _ = window_order(n, "repeat", SEEDS[1])
    x = torch.arange(n * T + 1) % V
    y = x.clone()
    selected = torch.zeros(n, dtype=torch.bool)
    selected[ids] = True
    y[1:].reshape(n, T)[~selected, :-1] = 197
    for schedule in ("repeat", "broad"):
        a, ta, plan_a = prepare(x, schedule, SEEDS[1], steps=8)
        b, tb, plan_b = prepare(y, schedule, SEEDS[1], steps=8)
        if schedule == "repeat":
            assert torch.equal(a, b) and torch.equal(ta, tb) and plan_a == plan_b
            entered = entry_mask(a.flatten(0, 1)[:, :-1], ta)
            assert not entered[:, 0].any()
            assert plan_a["rho"] == entered[:, 1:].double().mean()
        else:
            assert not torch.equal(a, b)


@pytest.mark.parametrize("arm", ARMS)
def test_all_scores_have_a_finite_derivative(arm):
    z = torch.randn(2, 5, 4, requires_grad=True)
    loss = score(arm, z, IDS, TAIL, 0.3)
    g = torch.autograd.grad(loss, z)[0]
    assert torch.isfinite(loss) and torch.isfinite(g).all()
    torch.testing.assert_close(g.sum(-1), torch.zeros(2, 5), atol=1e-6, rtol=0)


@pytest.mark.parametrize("arm", ["ET05", "CW05", "MG1", "MGN05", "SA05"])
def test_scores_and_gradients_match_direct_expressions(arm):
    gen = torch.Generator().manual_seed(949)
    z = torch.randn(2, 5, 4, dtype=torch.float64, generator=gen, requires_grad=True)
    y = IDS[:, 1:]
    result = score(arm, z, IDS, TAIL, 0.18)
    ce = F.cross_entropy(z.transpose(1, 2), y, reduction="none")
    if arm == "ET05":
        pt = score("PT05", z, IDS, TAIL, 0.18)
        ct = score("CT05", z, IDS, TAIL, 0.18)
        expected = ce.mean() + (pt - ct)
    elif arm == "SA05":
        w = entry_weights(IDS[:, :-1], TAIL, 0.18, dtype=z.dtype)
        expected = (ce * w.flip(0)).mean()
    elif arm == "CW05":
        expected = (ce * (1 + TAIL[y].double() * 0.5)).mean()
    else:
        shift = math.log(2) * (1 if arm == "MG1" else -1)
        adjusted = z + shift * F.one_hot(y, 4).double()
        expected = F.cross_entropy(adjusted.transpose(1, 2), y)
    torch.testing.assert_close(result, expected, atol=1e-13, rtol=1e-13)
    actual_g = torch.autograd.grad(result, z)[0]
    expected_g = torch.autograd.grad(expected, z)[0]
    torch.testing.assert_close(actual_g, expected_g, atol=1e-13, rtol=1e-13)


def test_event_is_stable_for_rare_targets_and_preserves_f2_inverse():
    z = torch.tensor([10.0, -1500.0, -1501.0, -0.1]).expand(2, 5, 4)
    rows, masks = components(z, IDS, TAIL, True)
    assert torch.isfinite(rows).all() and masks[:, :2].sum() == 10
    assert torch.equal(masks[:, 2].view(2, 5), entry_mask(IDS[:, :-1], TAIL))
    torch.testing.assert_close(rows[:, 0], rows[:, 1] + rows[:, 2])
    lp = z.log_softmax(-1)
    inverse_z = z - torch.log(3 - 2 * lp.exp())
    expected = F.cross_entropy(inverse_z.reshape(-1, 4), IDS[:, 1:].reshape(-1))
    torch.testing.assert_close(rows[:, 6].mean(), expected)


def test_partial_window_is_included_once_and_context_restarts():
    class Model(torch.nn.Module):
        def forward(self, x):
            return F.one_hot(x, 4).float()

        def head(self, x):
            return x

    data = IDS.flatten().repeat(24)
    metrics = evaluate(Model(), data, TAIL, True, chunk=1)
    reference = F.cross_entropy(F.one_hot(data[:-1], 4).float(), data[1:])
    assert metrics["n"] == len(data) - 1
    assert metrics["ce"] == pytest.approx(reference.item())
    assert metrics["ce"] == pytest.approx(metrics["event"] + metrics["within"])
    bins = metrics["bins"]
    assert bins["head"]["n"] + bins["tail"]["n"] == len(data) - 1
    expected = sum(int(entry_mask(x[None], TAIL).sum()) for x in data[:-1].split(T))
    assert bins["entry"]["n"] == expected
