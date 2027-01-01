"""Independent CPU checks for frozen prefix metadata, scores and gradients."""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import pytest
import torch

from benchmark.mile_prefix import PREFIX_ARMS, fit_prefix, prefix_loss, prefix_weights


def test_fit_threshold_excludes_unobserved_and_terminal_ids():
    # log(13) < 2.6 < log(14). Each final ID is only a target.
    train = torch.tensor([[0, y] for y in range(2, 16)] + [[1, y] for y in range(2, 15)])
    high, pi = fit_prefix(train.byte(), block_rows=4)
    assert high.nonzero().flatten().tolist() == [0]
    assert pi == 14 / 27
    w = prefix_weights("HX125", train[:, :-1], high, pi, dtype=torch.float64)
    assert w.mean().item() == pytest.approx(1)
    assert 1 / w.square().mean().item() >= 256 / 257
    # A sampled minibatch need not have unit mean.
    assert float(w[:14].mean()) == pytest.approx(1 + (1 - pi) / 8)


def test_fit_counts_only_aligned_pairs_across_blocks_and_repeated_windows():
    data = torch.tensor([[0, y, 1, 123] for y in range(10, 30)] + [[0, 10, 1, 123]] * 2)
    train = data.T.contiguous().T
    assert not train.is_contiguous()
    counts = defaultdict(Counter)
    for row in train.tolist():
        for x, y in zip(row, row[1:]):
            counts[x][y] += 1
    high = set()
    for x, successors in counts.items():
        n = sum(successors.values())
        if -sum(k / n * math.log(k / n) for k in successors.values()) >= 2.6:
            high.add(x)
    assert high == {0}
    for size in (1, 7, 64):
        mask, pi = fit_prefix(train, block_rows=size)
        assert set(mask.nonzero().flatten().tolist()) == high
        assert pi == 1 / 3


@pytest.mark.parametrize("arm", PREFIX_ARMS)
def test_reference_loss_and_gradient_with_strided_shift(arm):
    batch = torch.tensor([[7, 0, 7, 3, 4, 0, 6, 7, 1], [1, 0, 2, 2, 3, 5, 6, 4, 7]])
    x, y = batch[:, :-1], batch[:, 1:]
    high = torch.arange(256) == 7
    z = torch.randn(2, 8, 256, generator=torch.Generator().manual_seed(13), dtype=torch.float64)
    z.requires_grad_()
    sign = -1 if "N" in arm else 1
    if arm.startswith("H"):
        w = 1 + sign * ((x == 7).double() - 0.3) / 8
    else:
        w = 1 + sign * torch.tensor([[-1, -1, 0, 0, 0, 0, 1, 1]], dtype=z.dtype) / 4
        w = w.expand_as(x)
    loss = prefix_loss(arm, z, y, inputs=x, high=high, pi=0.3)
    p = z.detach().softmax(-1)
    expected = -(p.gather(-1, y[..., None]).squeeze(-1).log() * w).mean()
    torch.testing.assert_close(loss, expected)
    (grad,) = torch.autograd.grad(loss, z)
    expected_grad = (p - torch.nn.functional.one_hot(y, 256)) * w[..., None] / y.numel()
    torch.testing.assert_close(grad, expected_grad)


@pytest.mark.parametrize("positive,negative", [("HX125", "HXN125"), ("PX25", "PXN25")])
def test_sign_controls_preserve_ce_and_ignore_future_inputs(positive, negative):
    x = torch.arange(256).view(2, 128)
    mask = torch.arange(256) % 3 == 0
    args = (mask, 0.25)
    w = prefix_weights(positive, x, *args)
    inv = prefix_weights(negative, x, *args)
    torch.testing.assert_close(w + inv, torch.full_like(w, 2.0))
    other = x.clone()
    other[0, 65:] = 0
    other[1] = 0
    torch.testing.assert_close(prefix_weights(positive, other, *args)[0, :65], w[0, :65])
    if positive == "PX25":
        assert float(w.mean()) == 1
        assert 1 / w.square().mean().item() == 32 / 33
        assert w.stride(0) == 0
    else:
        assert w.min() >= 7 / 8 and w.max() <= 9 / 8


def test_px_nonbyte_vocab_bfloat16_and_uniform_logits():
    ids = torch.zeros(1, 4, dtype=torch.long)
    z = torch.zeros(1, 4, 37, dtype=torch.bfloat16, requires_grad=True)
    loss = prefix_loss("PX25", z, ids, inputs=ids)
    assert loss.dtype == torch.float32
    assert loss.item() == pytest.approx(math.log(37))
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_invalid_metadata_and_shapes():
    x = torch.zeros(2, 4, dtype=torch.long)
    mask = torch.ones(256, dtype=torch.bool)
    for bad in (x.float(), x[0], x[:, :1], x[:0], x - 1, x + 256):
        with pytest.raises(ValueError):
            fit_prefix(bad)
    with pytest.raises(ValueError, match="256"):
        fit_prefix(x, 8192)
    with pytest.raises(ValueError, match="block_rows"):
        fit_prefix(x, block_rows=0)
    with pytest.raises(ValueError, match="Unknown"):
        prefix_weights("M1", x)
    with pytest.raises(ValueError, match="divisible"):
        prefix_weights("PX25", x[:, :-1])
    for bad_pi in (None, -0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="pi"):
            prefix_weights("HX125", x, mask, bad_pi)
    with pytest.raises(ValueError, match="boolean"):
        prefix_weights("HX125", x, mask.long(), 0.5)
    with pytest.raises(ValueError, match="V=256"):
        prefix_loss("HX125", torch.ones(2, 4, 8), x, inputs=x, high=mask, pi=1.0)
    with pytest.raises(ValueError, match="logits"):
        prefix_loss("PX25", torch.ones(2, 3, 8), x, inputs=x)
    with pytest.raises(ValueError, match="targets"):
        prefix_loss("PX25", torch.ones(2, 4, 8), x[:, :3], inputs=x)
