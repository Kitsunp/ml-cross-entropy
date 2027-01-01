"""CPU checks for shared JTok metadata and routing statistics."""

import pytest
import torch

from cut_cross_entropy.leviathan.jtok import (
    jtok_apply,
    jtokm_apply,
    jtokm_auxiliary_loss,
    jtokm_routing_stats,
)


@pytest.mark.parametrize("mixture", [False, True])
@pytest.mark.parametrize("backend", ["torch", "triton"])
@pytest.mark.parametrize("width", [1, 4])
def test_seed_width_is_checked_before_projection_or_dispatch(mixture, backend, width):
    # A singleton seed can broadcast silently in the Torch contractions.
    # Triton addresses rows with the seed stride from the coefficient table.
    delta = torch.zeros(2, 4)
    z = torch.ones(2, width)
    experts = 2 if mixture else 1
    coeff = torch.ones(experts, 2, 3, 4)
    out = torch.ones(experts, 2, 4)
    residual = torch.ones(experts, 3, 4)
    scale = torch.ones(4)
    grid = torch.linspace(0, 1, 4)
    with pytest.raises(ValueError, match="z_tilde.*3"):
        if mixture:
            jtokm_apply(
                delta, z, delta, coeff, out, residual, scale, torch.ones(2, 4),
                grid, top_k=1, backend=backend,
            )
        else:
            jtok_apply(delta, z, coeff, out, residual, scale, grid, backend=backend)


@pytest.mark.parametrize("mask,expected", [([], 0.0), ([False], 1.0), ([True, False], 0.5)])
def test_invalid_fraction_handles_empty_and_fully_masked_batches(mask, expected):
    logits = torch.zeros(len(mask), 2, requires_grad=True)
    indices = torch.zeros(len(mask), 1, dtype=torch.long)
    stats = jtokm_routing_stats(logits, indices, torch.tensor(mask, dtype=torch.bool))
    assert all(torch.isfinite(value).all() for value in stats.values())
    assert not stats["invalid_fraction"].requires_grad
    torch.testing.assert_close(stats["invalid_fraction"], torch.tensor(expected))
    aux = jtokm_auxiliary_loss(stats, num_experts=2, top_k=1, weight=1.0)
    aux.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()
    if not any(mask):
        assert aux.item() == 0.0
        assert logits.grad.count_nonzero() == 0
