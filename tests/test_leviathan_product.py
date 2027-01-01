"""First-order CPU checks for the three Leviathan product rules."""

import json
import math

import pytest
import torch

from benchmark.leviathan_product import (
    audit,
    lp0,
    lp1_forward,
    lp1_vjp,
    lp2_forward,
    lp2_vjp,
    precision_probe,
)
from cut_cross_entropy.leviathan import LeviathanConfig
from cut_cross_entropy.leviathan.backward_impl import _bspline, _sign_parity_product

RULES = [
    pytest.param(lp1_forward, lp1_vjp, id="LP1"),
    pytest.param(lp2_forward, lp2_vjp, id="LP2"),
]


@pytest.mark.parametrize("forward,vjp", RULES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_signed_128_coordinate_modes_and_vjps_against_fp64(forward, vjp, dtype):
    """Test independent tokens and ranks, including zero counts 0, 1, 2 and 3."""
    rng = torch.Generator().manual_seed(1729)
    phi = 1 + 0.1 * torch.randn(32, 128, 4, generator=rng, dtype=dtype)
    upstream = torch.randn(32, 4, dtype=dtype, generator=rng)
    phi[:8, 19, 0] = 0
    phi[:3, 12, 0] = -0.0
    phi[0, 16, 0] = 0
    phi[8:, 37, 1] *= -1
    phi[8:, [12, 42], 2] *= -1
    upstream[3, 0] = 0
    reference = phi.double().requires_grad_()
    expected = reference.prod(1)
    (gradient,) = torch.autograd.grad(expected, reference, grad_outputs=upstream.double())
    mode, state = forward(phi)
    actual = vjp(phi, upstream, state)
    rtol = 3e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(mode.double(), expected, rtol=rtol, atol=0)
    torch.testing.assert_close(actual.double(), gradient, rtol=rtol, atol=0)
    assert all(t.shape == mode.shape and not t.requires_grad for t in state)
    assert state.zeros[0, 0].item() == (3 if forward is lp1_forward else 2)
    if dtype == torch.float32:
        stride = 12 if forward is lp1_forward else 6
        assert sum(t.nbytes for t in state) == stride * mode.numel()
    # A recomputed summary gives the same answer without a saved mode.
    torch.testing.assert_close(vjp(phi, upstream, forward(phi)[1]), actual, atol=0, rtol=0)


@pytest.mark.parametrize("forward,vjp", RULES)
def test_exact_zero_of_a_normalized_spline_recovers_the_slope(forward, vjp):
    x = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)
    basis = _bspline(x, LeviathanConfig(generator_num_knots=3))[0]
    response = basis[..., 2] - basis[..., 0]
    phi = torch.stack((response, torch.ones_like(response)), dim=1)
    upstream = torch.ones_like(response)
    mode, state = forward(phi)
    new_grad = vjp(phi, upstream, state)
    old_mode, old_grad = lp0(phi, upstream)
    old_slope = torch.autograd.grad(phi, x, old_grad, retain_graph=True)[0]
    new_slope = torch.autograd.grad(phi, x, new_grad)[0]
    assert old_mode.item() > 0 and old_slope.item() == 0
    assert mode.item() == 0 and new_slope.item() == 2


def test_historical_rule_matches_its_own_autograd_away_from_overflow():
    phi = torch.tensor(
        [[[-2.0, 0.0, 0.25], [1e-12, -2.0, -3.0]]], dtype=torch.float64, requires_grad=True
    )
    upstream = phi.new_tensor([[2.0, -0.5, 0.0]])
    expected = _sign_parity_product(phi)
    gradient = torch.autograd.grad(expected, phi, upstream)[0]
    mode, actual = lp0(phi, upstream)
    torch.testing.assert_close(mode, expected)
    torch.testing.assert_close(actual, gradient, rtol=1e-14, atol=0)


@pytest.mark.parametrize("forward,vjp", RULES)
@pytest.mark.parametrize("power", [-800, 800])
def test_dividing_the_rounded_mode_loses_representable_gradients(forward, vjp, power):
    phi = torch.full((1, 2, 1), 2.0**power, dtype=torch.float64)
    mode, state = forward(phi)
    assert mode.item() == (0.0 if power < 0 else math.inf)
    assert (mode[:, None] / phi != phi).all()
    actual = vjp(phi, torch.ones_like(mode), state)
    torch.testing.assert_close(actual, phi, rtol=1e-13, atol=0)
    assert vjp(phi, torch.zeros_like(mode), state).count_nonzero() == 0


@pytest.mark.parametrize("forward,vjp", RULES)
def test_bf16_checkpoint_rounding_is_avoidable(forward, vjp):
    phi = torch.tensor([[[1.001], [1.0]]], dtype=torch.float64)
    mode, state = forward(phi)
    rounded = mode.bfloat16().double()
    assert rounded.item() == 1.0
    assert (rounded[:, None] / phi - phi.flip(1)).abs().max() > 9e-4
    torch.testing.assert_close(
        vjp(phi, torch.ones_like(mode), state), phi.flip(1), rtol=1e-14, atol=0
    )


@pytest.mark.parametrize("forward,vjp", RULES)
def test_nonrepresentable_derivative_and_zero_upstream(forward, vjp):
    big = 2.0**800
    phi = torch.tensor([[[big], [0.0], [-big]]], dtype=torch.float64)
    mode, state = forward(phi)
    assert mode.item() == 0
    assert vjp(phi, torch.ones_like(mode), state).flatten().tolist() == [0.0, -math.inf, 0.0]
    assert vjp(phi, torch.zeros_like(mode), state).count_nonzero() == 0


def test_rational_oracle_zero_sign_range_and_relative_error():
    results = audit()
    json.dumps(results, allow_nan=False)
    assert results["zero"]["LP0"]["vjp_max_abs_error"] == 6.0
    assert results["zero"]["LP0"]["mode_abs_error"] == pytest.approx(6e-9, abs=1e-16)
    assert results["two_zeros"]["LP0"]["mode"] != 0
    assert results["near_left"]["LP0"]["mode_rel_error"] > 999
    for name in ("LP1", "LP2"):
        assert results["near_left"][name]["mode"] > 0 > results["near_right"][name]["mode"]
        for case in results.values():
            expected = torch.tensor([float(v) for v in case["oracle"]], dtype=torch.float64)
            values = [case[name]["mode"], *case[name]["vjp"]]
            actual = torch.tensor([float(v) for v in values], dtype=torch.float64)
            torch.testing.assert_close(actual, expected, rtol=2e-13, atol=0)
        assert results["two_zeros_huge_q"][name]["vjp"] == [0.0] * 4
        assert results["overflow"][name]["mode_abs_error"] is None


def test_precision_probe_reports_rounding_and_the_fp32_range_edge():
    result = precision_probe()
    json.dumps(result, allow_nan=False)
    for name in ("LP1", "LP2"):
        for dtype, tolerance in (("torch.float32", 3e-6), ("torch.float64", 1e-13)):
            row = result[dtype][name]
            assert row["mode_rel_l2"] < tolerance and row["vjp_rel_l2"] < tolerance
            assert row["bf16_mode_rel_l2"] > 1e-4
    assert result["fp32_max_finite"]["LP1"]
    assert result["fp32_max_finite"]["LP2"] == result["fp32_max_finite"]["LP0"]
