"""Constrain the gradient in the direction of one global logit scale."""

import math

import pytest
import torch

from benchmark.mile_variants import PROJECTED, dense_loss, weights


@pytest.mark.parametrize("name", sorted(PROJECTED))
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_projection_preserves_mean_and_direction(name, dtype):
    gen = torch.Generator().manual_seed(711)
    scores = torch.randn(193, 29, dtype=dtype, generator=gen, requires_grad=True)
    lp = scores.log_softmax(-1)
    y = torch.randint(29, (193,), generator=gen)
    nll = -lp[torch.arange(len(y)), y]
    h = -(lp.exp() * lp).sum(-1)
    w = weights(name, h, nll, 29)
    tol = 2e-6 if dtype == torch.float32 else 2e-14
    assert w.shape == nll.shape and not w.requires_grad
    assert 0.5 <= float(w.min()) < 1 < float(w.max()) <= 1.5
    assert w.mean().item() == pytest.approx(1, abs=tol)
    assert (w.mean() ** 2 / w.square().mean()).item() >= 0.8
    delta = torch.autograd.grad(((w - 1) * nll).mean(), scores)[0]
    assert (delta * scores).sum().abs().item() < tol
    assert delta.abs().max() > tol


@pytest.mark.parametrize("name", sorted(PROJECTED))
def test_projected_training_direction_includes_every_position(name):
    gen = torch.Generator().manual_seed(221)
    z = torch.randn(8, 9, 19, generator=gen)
    y = torch.randint(19, (8, 9), generator=gen)
    scale = torch.ones((), requires_grad=True)
    projected = torch.autograd.grad(dense_loss(z * scale, y, name), scale)[0]
    control = torch.autograd.grad(dense_loss(z * scale, y, "CE"), scale)[0]
    torch.testing.assert_close(projected, control, atol=1e-6, rtol=1e-6)


def test_reversing_the_projection_preserves_ess():
    losses = torch.tensor([0.1, 1.0, 1.3, 25, 0.3])
    h = torch.tensor([0.1, 0.9, 2, 0.2, 0.2])
    forward, reverse = (weights(rule, h, losses, 40) for rule in ("OR05", "ORN05"))
    torch.testing.assert_close(forward + reverse, torch.full_like(h, 2))
    torch.testing.assert_close(forward.square().sum(), reverse.square().sum())


@pytest.mark.parametrize("name", sorted(PROJECTED))
def test_uniform_singleton_and_constant_scale_derivatives(name):
    for terms, vocab in [([0.0], 1), ([0.0, 0.0], 1), ([math.log(4)] * 4, 4), ([0.5, 1, 2], 8)]:
        h = torch.tensor(terms)
        got = weights(name, h, h, vocab)
        assert torch.equal(got, torch.ones_like(h))
    assert weights(name, torch.tensor([1.0]), torch.tensor([0.03]), 16).item() == 1.0
