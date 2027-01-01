"""A successful compiler probe must exercise the spline, not just the residual."""

import math
import sys

import pytest
import torch
from torch import nn

from benchmark import leviathan_jtok_integration as integration
from benchmark.jtok_fixture import gradient_health


def test_signal_is_default_and_legacy_is_selectable(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["probe"])
    assert integration._parse_args().fixture == "signal"
    monkeypatch.setattr(sys, "argv", ["probe", "--fixture", "legacy"])
    assert integration._parse_args().fixture == "legacy"


@pytest.mark.parametrize("fixture, expected", [("legacy", 0.6), ("signal", 0.2)])
def test_balance_scales_with_depth_only_in_the_historical_fixture(fixture, expected):
    class Auxiliary(nn.Module):
        variant = "jtokm"
        aux_weight = 0.2
        experts = 2
        top_k = 1

        def forward(self, p, mask):
            stats = dict(
                p_sum=p,
                f_sum=torch.tensor([1, 1]),
                valid_tokens=torch.tensor(2),
            )
            return p.new_zeros((1, 2, 4)), (stats,) * 3

    model = Auxiliary()
    model.fixture = fixture
    p = torch.ones(2, requires_grad=True)
    loss = integration.LossWrapper(model)(p, torch.ones(2, dtype=torch.bool))
    torch.testing.assert_close(loss, torch.tensor(expected))
    torch.testing.assert_close(torch.autograd.grad(loss, p)[0], p.new_full((2,), expected / 2))


@pytest.mark.parametrize("variant", ["jtok", "jtokm"])
@pytest.mark.parametrize("fixture", ["legacy", "signal"])
def test_128_factor_surface_reaches_output_and_parameters(variant, fixture):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1729)
        dtype = torch.bfloat16
        h, d = 64, 128
        layer = integration.IntegrationLayer(
            hidden=h,
            d_seed=d,
            knots=16,
            modes=4,
            experts=5,
            top_k=2,
            variant=variant,
            backend="torch",
            dtype=dtype,
            residual_scale=1 / math.sqrt(24),
            fixture=fixture,
        )
        stack = nn.Module()
        stack.layers = nn.ModuleList([layer])
        bridge = integration.SeedCoordinate(d, dtype)
        ids = torch.arange(16).reshape(2, 8)
        g = integration.LeviathanGenerator(
            integration.LeviathanConfig(
                vocab_size=4096, hidden_size=h, generator_d_seed=d, dtype=dtype
            )
        )
        digits = g._base_k_decompose(ids)
        z = bridge(sum(g.codebooks[i, digits[..., i]] for i in range(g.k)))
        hidden = torch.randn(2, 8, h, dtype=dtype)
        valid = torch.ones_like(ids, dtype=torch.bool)
        y, _ = layer(hidden, z, valid, compute_aux=False)
        y.backward(torch.randn_like(y))
        assert torch.isfinite(y).all() and layer.W_res.grad.count_nonzero()
        health = gradient_health(stack, valid)
        with torch.no_grad():
            layer.W_out.zero_()
            ablated, _ = layer(hidden, z, valid, compute_aux=False)
        if fixture == "legacy":
            assert health["status"] == "dead_surface"
            assert torch.equal(y, ablated)
        else:
            assert health["status"] == "active"
            assert not torch.equal(y, ablated)
