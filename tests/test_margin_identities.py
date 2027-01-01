"""CPU checks for the algebra in docs/research/target-margin.md."""

import math

import pytest
import torch

from benchmark.mile_partition import components, score

# Enumerate every possible label at a fixed context with a nonuniform posterior.
P = torch.tensor([0.70, 0.19, 0.10, 0.01], dtype=torch.float64)
BATCH = torch.tensor([[3, 0, 1, 2, 3]])
TAIL = torch.tensor([False, False, True, True])


@pytest.mark.parametrize(("arm", "b"), [("MG1", 1.0), ("MGN05", -0.5)])
def test_margin_gradient_from_one_normalizer_and_posterior_link(arm, b):
    n = len(P)
    z = P.log().expand(1, n, n).clone().requires_grad_()
    loss = score(arm, z, BATCH, TAIL, 0.0)
    grad = torch.autograd.grad(loss, z)[0][0] * n
    labels = torch.eye(n, dtype=P.dtype)
    expected = (P - labels) / (1 + b * P[:, None])
    torch.testing.assert_close(grad, expected, atol=1e-14, rtol=0)

    # Only D, raw logits and target locations are available to this backward.
    raw = z.detach()[0]
    d = (raw + math.log1p(b) * labels).logsumexp(-1)
    folded = (raw - d[:, None]).exp() * (1 + b * labels) - labels
    torch.testing.assert_close(folded, grad, atol=1e-14, rtol=0)

    truth = P * (1 + b * P)
    truth /= truth.sum()
    torch.testing.assert_close(truth @ grad, torch.zeros_like(P), atol=1e-14, rtol=0)
    assert (P @ grad).abs().max() > 0.01
    assert torch.equal(truth.argsort(), P.argsort())


def test_detached_group_mean_changes_the_raw_margin_optimum():
    # Enumerate all pairs at p=(4/5,1/5) with true first-class probability 6/7.
    p = torch.tensor([0.8, 0.2], dtype=torch.float64)
    truth = torch.tensor([6 / 7, 1 / 7], dtype=p.dtype)
    y = torch.cartesian_prod(torch.arange(2), torch.arange(2))
    probability = truth[y].prod(-1)
    a = (1 + p[y]).reciprocal()
    raw = a * (p[0] - (y == 0).double())
    torch.testing.assert_close(probability @ raw.mean(-1), p.new_zeros(()), atol=1e-14, rtol=0)
    normalized = probability @ (raw.mean(-1) / a.mean(-1))
    assert normalized.item() == pytest.approx(-8 / 245)


def test_inv2_is_the_stationary_link_for_raw_f2_only():
    z = P.log().expand(1, len(P), len(P))
    metrics, _ = components(z, BATCH, TAIL, inverse=True)
    linked = (-metrics[:, 6]).exp()
    a = 3 - 2 * P
    torch.testing.assert_close(linked, (P / a) / (P / a).sum(), atol=1e-14, rtol=0)
    raw = a[:, None] * (P - torch.eye(len(P), dtype=P.dtype))
    torch.testing.assert_close(linked @ raw, torch.zeros_like(P), atol=1e-14, rtol=0)

    # A one-row F2 group divides by its own weight, yielding the ordinary CE gradient.
    single = z[:, :1].float().clone().requires_grad_()
    loss = score("F2", single, BATCH[:, :2], TAIL, 0.0)
    grad = torch.autograd.grad(loss, single)[0][0, 0]
    torch.testing.assert_close(grad, P.float() - torch.tensor([1.0, 0.0, 0.0, 0.0]))
    assert (linked - P).abs().max() > 0.01


def test_f2_fold_collision_survives_group_normalization():
    # Both outcomes produce the same target-lane observation even if G is known.
    q = torch.tensor([0.6, 0.9], dtype=torch.float64)
    a = 3 - 2 * q
    s = q * a
    torch.testing.assert_close(s, s.flip(0), atol=1e-14, rtol=0)
    torch.testing.assert_close(s - a, q.new_tensor([-0.72, -0.12]))
    assert (s - a).diff().item() / a.mean().item() == pytest.approx(0.4)


def _ft23_weight(q):
    return torch.where(q <= 2 / 3, 3 - 2 * q, 1 / 3 + 8 / (9 * q.clamp_min(2 / 3)))


def _recover(s):
    # Clamp the inactive expressions too. Both are evaluated before torch.where.
    left = (3 + (9 - 8 * s).clamp_min(0).sqrt()) / 2
    right = s / (3 * (s - 8 / 9).clamp_min(2 / 9))
    return torch.where(s <= 10 / 9, left, right)


@pytest.mark.parametrize(("dtype", "atol"), [(torch.float64, 3e-15), (torch.float32, 2e-6)])
def test_ft23_inverse_and_target_gradient_including_join(dtype, atol):
    t = torch.tensor(2 / 3, dtype=dtype)
    neighbors = t.nextafter(t.new_tensor([0, 1]))
    q = torch.cat([torch.linspace(0, 1, 4097, dtype=dtype), t[None], neighbors])
    a = _ft23_weight(q)
    s = q * a
    torch.testing.assert_close(_recover(s), a, atol=atol, rtol=0)
    torch.testing.assert_close(s - _recover(s), (q - 1) * a, atol=atol, rtol=0)


def test_ft23_raw_potential_and_maximum_sensitivity_at_join():
    t = 2 / 3
    q = torch.tensor([0.001, 0.25, t, 0.75, 0.999], dtype=torch.float64, requires_grad=True)
    high = -q.log() / 3 + (8 / 9) * (q.reciprocal() - 1)
    at_t = -math.log(t) / 3 + (8 / 9) * (1 / t - 1)
    low = at_t + 3 * (math.log(t) - q.log()) - 2 * (t - q)
    potential = torch.where(q <= t, low, high)
    (derivative,) = torch.autograd.grad(potential.sum(), q)
    torch.testing.assert_close(-q * derivative, _ft23_weight(q), atol=1e-14, rtol=0)
    s = torch.tensor([10 / 9 - 1e-9, 10 / 9 + 1e-9], dtype=q.dtype, requires_grad=True)
    (slope,) = torch.autograd.grad((s - _recover(s)).sum(), s)
    torch.testing.assert_close(slope, torch.full_like(s, 7), atol=3e-7, rtol=0)


def test_ft23_absolute_fp32_normalizer_loses_precision_under_common_offset():
    # Hold q=2/3 fixed. Compute the ideal normalizer in FP64, then store one FP32 scalar.
    z = torch.tensor([0.0, 65536.0], dtype=torch.float64)
    d = (z - math.log(10 / 9)).float()
    s = (z.float() - d).exp()
    error = (s - _recover(s) + 5 / 9).abs()
    assert error[0] < 2e-6 and error[1] > 1e-4
