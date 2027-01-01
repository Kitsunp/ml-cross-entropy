"""CPU oracles for the three frequency-partitioned dense scores."""

import pytest
import torch
import torch.nn.functional as F

from benchmark.mile_tail import TAIL_ARMS, entry_rate, entry_weights, tail_loss

TAIL = torch.tensor([False, True, True, False, True])
SEQ = torch.tensor([[0, 2, 1, 0, 2, 4], [4, 1, 0, 0, 3, 0]])


@pytest.mark.parametrize("arm", TAIL_ARMS)
def test_score_and_gradient_from_probabilities(arm):
    # The target and input slices are deliberately non-contiguous.
    x, y = SEQ[:, :-1], SEQ[:, 1:]
    rng = torch.Generator().manual_seed(245)
    z = torch.randn(2, 5, 5, generator=rng, dtype=torch.float64).transpose(1, 2).requires_grad_()
    rho = torch.tensor(0.2, dtype=z.dtype, requires_grad=True)
    score = tail_loss(arm, z, y, TAIL, inputs=x, rho=rho)
    grad, d_rate = torch.autograd.grad(score, (z, rho), allow_unused=True)
    assert d_rate is None

    p = z.detach().softmax(-1)
    labels = F.one_hot(y, 5)
    q = (p * labels).sum(-1)
    loss, g = -q.log(), p - labels
    if arm == "PT05":
        a = torch.tensor([1, 1.5, 1.5, 1, 1.5], dtype=p.dtype)
        tilted = p * a / (p @ a).unsqueeze(-1)
        loss = -a[y] * (tilted * labels).sum(-1).log()
        g = a[y].unsqueeze(-1) * (tilted - labels)
    elif arm == "CT05":
        m = p[..., TAIL].sum(-1)
        extra = 0.5 * TAIL[y].double()
        loss = loss - extra * (q / m).log()
        g = g + extra.unsqueeze(-1) * (p * TAIL / m.unsqueeze(-1) - labels)
        assert torch.count_nonzero((grad * y.numel() - (p - labels))[..., ~TAIL].abs() > 1e-14) == 0
    else:
        w = torch.tensor([[1, 1.4, 0.9, 0.9, 1.4], [1, 0.9, 0.9, 0.9, 0.9]], dtype=p.dtype)
        loss, g = loss * w, g * w.unsqueeze(-1)
    torch.testing.assert_close(score, loss.mean(), atol=1e-14, rtol=1e-14)
    torch.testing.assert_close(grad, g / y.numel(), atol=1e-14, rtol=1e-14)


def test_conditional_and_shifted_scores_differ_only_on_tail_event():
    # Enumerate all possible labels at a single context, including an unlikely tail target.
    p = torch.tensor([0.7, 0.001, 0.019, 0.1, 0.18], dtype=torch.float64)
    y = torch.arange(5)[None, :]
    z = p.log().expand(1, 5, 5).clone().requires_grad_()
    g = {}
    for arm in ("PT05", "CT05"):
        (grad,) = torch.autograd.grad(tail_loss(arm, z, y, TAIL), z)
        g[arm] = grad[0] * y.numel()
        torch.testing.assert_close(p @ g[arm], torch.zeros_like(p), atol=1e-14, rtol=0)
    m = p[TAIL].sum()
    direction = p * TAIL / m - p * (~TAIL) / (1 - m)
    delta = 0.5 * (1 - m) / (1 + 0.5 * m) * (m - TAIL.double())[:, None] * direction
    torch.testing.assert_close(g["PT05"] - g["CT05"], delta, atol=1e-14, rtol=0)


def test_conditional_gradient_survives_zero_global_tail_mass():
    z = torch.tensor([[[1000.0, -1000.0, -1001.0]]], dtype=torch.float64, requires_grad=True)
    tail = torch.tensor([False, True, True])
    assert z.softmax(-1)[..., 1:].sum() == 0
    score = tail_loss("CT05", z, torch.tensor([[1]]), tail)
    (grad,) = torch.autograd.grad(score, z)
    expected = torch.tensor([[[1.0, -1.0, 0.0]]], dtype=z.dtype)
    expected[..., 1:] += 0.5 * (
        torch.tensor([0.0, -1.0], dtype=z.dtype).softmax(0)
        - torch.tensor([1.0, 0.0], dtype=z.dtype)
    )
    assert torch.isfinite(score)
    torch.testing.assert_close(grad, expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize("arm", TAIL_ARMS)
@pytest.mark.parametrize("full", [False, True])
def test_uniform_group_and_single_token_window(arm, full):
    z = torch.tensor([[[1.0, 3.0]]], dtype=torch.bfloat16, requires_grad=True)
    y = torch.tensor([[0]])
    tail = torch.full((2,), full)
    loss = tail_loss(arm, z, y, tail, inputs=y, rho=0.1)
    scale = 1.5 if full and arm != "RA05" else 1.0
    assert loss.dtype == torch.float32
    torch.testing.assert_close(loss, scale * F.cross_entropy(z.float().flatten(0, 1), y.ravel()))
    (grad,) = torch.autograd.grad(loss, z)
    assert torch.isfinite(grad).all()


def test_entry_rate_counts_eligible_prefixes_only_and_resets_by_window():
    # The final 0 -> 2 transition has no following target.
    ids = torch.tensor([0, 1, 1, 0, 2])
    rho = entry_rate(ids, TAIL)
    torch.testing.assert_close(rho, torch.tensor(1 / 3, dtype=torch.float64))
    x = SEQ[:, :-1]
    w = entry_weights(x, TAIL, rho, dtype=torch.float64)
    torch.testing.assert_close(w[:, 0], torch.ones(2, dtype=torch.float64))
    for t in range(1, x.shape[1]):
        changed = x.clone()
        changed[:, t:] = (x[:, t:] + 1) % len(TAIL)
        assert torch.equal(entry_weights(changed, TAIL, rho, dtype=w.dtype)[:, :t], w[:, :t])


@pytest.mark.parametrize("arm", TAIL_ARMS)
def test_shapes_do_not_depend_on_token_values(arm):
    # Meta execution rejects item(), dynamic nonzero and other data-dependent shapes.
    z = torch.empty(2, 3, 5, device="meta", requires_grad=True)
    y = torch.empty(2, 3, dtype=torch.long, device="meta")
    score = tail_loss(arm, z, y, TAIL.to("meta"), inputs=y, rho=torch.empty((), device="meta"))
    assert score.shape == ()
    assert torch.autograd.grad(score, z)[0].shape == z.shape


def test_invalid_calls():
    z, y = torch.zeros(2, 6, 5), SEQ
    with pytest.raises(ValueError, match="Unknown"):
        tail_loss("CE", z, y, TAIL)
    with pytest.raises(ValueError, match="boolean"):
        tail_loss("CT05", z, y, TAIL.long())
    with pytest.raises(ValueError, match="logits"):
        tail_loss("PT05", z.flatten(0, 1), y, TAIL)
    with pytest.raises(ValueError, match="RA05"):
        tail_loss("RA05", z, y, TAIL)
    with pytest.raises(ValueError, match="rho"):
        entry_weights(y, TAIL, torch.ones(1))
    with pytest.raises(ValueError, match="three"):
        entry_rate(y[0, :2], TAIL)
