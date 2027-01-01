"""The F2/R2 epilogue consumes row statistics, including compact shifted inputs."""

import math

import pytest
import torch

from cut_cross_entropy.cce_mile import cce_residual_forward_kernel
from cut_cross_entropy.utils import _build_flat_valids

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def _check(lse, mean, neg, vocab, groups, reduction, return_ce):
    nll = (lse.double() + neg.double()).clamp_min(0)
    residual = -torch.expm1(-nll)
    if vocab == 1:
        residual.zero_()
    elif mean is not None:
        h = (lse.double() - mean.double()).clamp(0, math.log(vocab))
        residual *= 1 - h / math.log(vocab)
    raw = 1 + 2 * residual
    if groups is None:
        weight = raw / raw.mean()
    else:
        weight = torch.empty_like(raw)
        for population in (groups, ~groups):
            subset = raw[population]
            if subset.numel():
                weight[population] = subset / subset.mean()
    expected = weight * nll
    if reduction != "none":
        expected = expected.mean() if reduction == "mean" else expected.sum()

    loss, actual, ce = cce_residual_forward_kernel(
        lse,
        mean,
        neg,
        vocab_size=vocab,
        group_mask=groups,
        reduction=reduction,
        return_ce=return_ce,
    )
    assert actual is neg
    torch.testing.assert_close(actual, weight.float(), rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(loss, expected.float(), rtol=3e-6, atol=1e-7)
    if return_ce:
        torch.testing.assert_close(ce, nll.mean().float(), rtol=2e-6, atol=1e-7)
    else:
        assert ce is None


@requires_cuda
@pytest.mark.parametrize("n", [257, 16384, 16385])
@pytest.mark.parametrize("entropy", [False, True])
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("grouped", [False, True])
def test_residual_kernel(n, entropy, reduction, grouped):
    rows = torch.arange(n, device="cuda")
    lse = torch.linspace(0.2, 8.0, n, device="cuda")
    # Include entropy roundoff beyond either bound, confident rows and high NLL.
    mean = lse - (rows % 23 - 1).float() if entropy else None
    neg = (rows % 20).float().square() - lse - 0.01
    groups = rows % 7 < 2 if grouped else None
    _check(lse, mean, neg, 64007, groups, reduction, reduction == "mean")


@requires_cuda
@pytest.mark.parametrize("n", [1, 23, 16385, 131077, 1048577])
def test_residual_handles_rare_and_empty_populations(n):
    lse = torch.zeros(n, device="cuda")
    rows = torch.arange(n, device="cuda")
    for group in (rows == n - 1, rows != n - 1, rows < n, rows == n):
        neg = torch.where(rows == n - 1, 0.0, 10.0)
        _check(lse, None, neg, 17, group, "mean", False)


@requires_cuda
@pytest.mark.parametrize("n", [3, 16385])
def test_residual_handles_single_class_and_large_finite_means(n):
    lse = torch.full((n,), 0.5, device="cuda")
    _check(lse, lse, -lse, 1, None, "mean", True)
    huge = torch.full_like(lse, 0.9 * torch.finfo(torch.float32).max)
    _check(lse, None, huge, 4, None, "mean", True)


@requires_cuda
def test_residual_rare_group_survives_fp32_count_boundary():
    # An FP32 subtraction would round N to 2**24 and erase the last row.
    n = 2**24 + 1
    lse = torch.zeros(n, device="cuda")
    neg = torch.full_like(lse, 3.0)
    group = torch.ones_like(lse, dtype=torch.bool)
    group[-1] = False
    neg[-1] = 0.0
    _, weights, _ = cce_residual_forward_kernel(lse, None, neg, vocab_size=7, group_mask=group)
    torch.testing.assert_close(weights[-1], lse.new_ones(()))


@requires_cuda
@pytest.mark.parametrize("n", [7, 16385])
def test_residual_preserves_nonfinite_input(n):
    lse = torch.zeros(n, device="cuda")
    neg = lse.clone()
    neg[-1] = torch.nan
    groups = torch.arange(n, device="cuda") == n - 1
    loss, weights, ce = cce_residual_forward_kernel(
        lse, None, neg, vocab_size=7, group_mask=groups, return_ce=True
    )
    assert loss.isnan() and ce.isnan() and weights[-1].isnan()
    torch.testing.assert_close(weights[:-1], torch.ones_like(weights[:-1]))


@requires_cuda
@pytest.mark.parametrize("entropy", [False, True])
def test_residual_uses_shifted_input_groups(entropy):
    y = torch.tensor([[0, 4, 5, 1, -100], [4, 3, -7, 0, 2]], device="cuda")
    mask = torch.tensor([[1, 0, 1, 0, 1], [0, 1, 0, 1, 0]], device="cuda", dtype=torch.bool)
    valids = _build_flat_valids(y, -100, 1, 5)
    logits = torch.arange(50, device="cuda").reshape(10, 5).float().sin()[valids]
    lse = logits.logsumexp(-1)
    mean = (logits * logits.softmax(-1)).sum(-1) if entropy else None
    neg = -logits.gather(1, y.flatten()[valids + 1, None]).squeeze(1)
    _check(lse, mean, neg, 5, mask.flatten()[valids], "mean", True)


@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
def test_residual_empty_rows(reduction):
    empty = torch.empty(0)
    loss, weights, ce = cce_residual_forward_kernel(
        empty, None, empty.clone(), vocab_size=1, reduction=reduction, return_ce=reduction == "mean"
    )
    assert weights.numel() == 0
    assert loss.numel() == 0 if reduction == "none" else loss.item() == 0.0
    assert (ce is not None and ce.item() == 0.0) if reduction == "mean" else ce is None


def test_residual_rejects_invalid_metadata():
    x = torch.zeros(3)
    with pytest.raises(ValueError, match="positive"):
        cce_residual_forward_kernel(x, None, x.clone(), vocab_size=0)
    with pytest.raises(ValueError, match="compact"):
        cce_residual_forward_kernel(x, None, x.clone(), vocab_size=3, group_mask=x[:1])
    with pytest.raises(TypeError, match="boolean"):
        cce_residual_forward_kernel(x, None, x.clone(), vocab_size=3, group_mask=x)
    with pytest.raises(TypeError, match="float32"):
        cce_residual_forward_kernel(x, x.half(), x.clone(), vocab_size=3)
    with pytest.raises(ValueError, match="return_ce"):
        cce_residual_forward_kernel(
            x, None, x.clone(), vocab_size=3, reduction="sum", return_ce=True
        )
