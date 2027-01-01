"""Independent dense and algebraic checks of population-aware MiLe."""

import math

import pytest
import torch

from cut_cross_entropy import LinearCrossEntropy, linear_cross_entropy, linear_mile_loss

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("with_bias", [False, True])
def test_chunked_autocast_recomputes_in_forward_precision(with_bias):
    torch.manual_seed(134)
    e = torch.randn(7, 5, requires_grad=True)
    c = torch.randn(11, 5, requires_grad=True)
    b = torch.randn(11, requires_grad=True) if with_bias else None
    y = torch.arange(7)
    parameters = (e, c, b) if with_bias else (e, c)
    ref = linear_mile_loss(e, c, y, b, chunk_size=4)
    expected = torch.autograd.grad(ref, parameters)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = linear_mile_loss(e, c, y, b, chunk_size=4)
        got = torch.autograd.grad(loss, parameters)
    torch.testing.assert_close(loss, ref, atol=0, rtol=0)
    torch.testing.assert_close(got, expected, atol=0, rtol=0)


def _oracle(entropy, gamma, mask, rho):
    # Independently solve for the largest feasible contrast by bisection.
    result = torch.empty_like(entropy, dtype=torch.float64)
    for members in [mask, ~mask] if mask is not None else [torch.ones_like(result).bool()]:
        values = entropy[members].double()
        if values.numel() == 0:
            continue
        raw = torch.softmax(gamma * values.log1p(), dim=0) * values.numel()
        low, high = 0.0, 1.0
        for _ in range(48):
            scale = (low + high) * 0.5
            w = 1 + scale * (raw - 1)
            if rho * w.square().mean() <= 1.0:
                low = scale
            else:
                high = scale
        result[members] = 1.0 + low * (raw - 1.0)
    return result


@pytest.mark.parametrize("chunk", [1, 3, 7])
@pytest.mark.parametrize("rho", [0.0, 0.85, 1.0])
def test_centered_chunked_loss_and_vjp(chunk, rho):
    # Integer logits keep their differences exactly representable at this offset.
    e = torch.tensor([[0.0], [4.0], [1.0], [-2.0], [0.0], [3.0], [1.0]], requires_grad=True)
    c = torch.arange(-3.0, 4.0).view(-1, 1).requires_grad_()
    b = torch.full((7,), float(2**21), requires_grad=True)
    targets = torch.tensor([0, 2, 3, -100, 1, 4, 5], dtype=torch.int32)
    groups = torch.tensor([True, False, True, True, False, True, False])
    got = linear_mile_loss(
        e,
        c,
        targets,
        b,
        gamma=120.0,
        group_mask=groups,
        min_ess_fraction=rho,
        shift=True,
        chunk_size=chunk,
    )
    keep = targets[1:] != -100
    logits = e[:-1][keep].double() @ c.double().T + b.double()
    lp = logits.log_softmax(-1)
    weights = _oracle(-(lp.exp() * lp).sum(-1).detach(), 120.0, groups[:-1][keep], rho)
    want = -(weights * lp.gather(1, targets[1:][keep, None].long()).squeeze(1)).mean()
    torch.testing.assert_close(got, want.float(), atol=3e-5, rtol=3e-5)
    for a, ref in zip(torch.autograd.grad(got, (e, c, b)), torch.autograd.grad(want, (e, c, b))):
        torch.testing.assert_close(a, ref, atol=3e-5, rtol=3e-5)


def test_representable_mean_with_overflowing_gap():
    e = torch.tensor([[1.0], [0.0]])
    c = torch.tensor([[2.0**127], [-(2.0**127)]])
    got = linear_mile_loss(e, c, torch.tensor([1, 0]), chunk_size=1)
    expected = (2.0**128 + (1 + math.log(2)) * math.log(2)) / (2 + math.log(2))
    torch.testing.assert_close(got, torch.tensor(expected))


def test_offset_invariance_uniform_extreme_gamma_and_no_valid_targets():
    e = torch.zeros(2, 2, requires_grad=True)
    c = torch.zeros(5, 2, requires_grad=True)
    for offset in (0.0, 2.0**24):
        b = torch.full((5,), offset, requires_grad=True)
        got = linear_mile_loss(e, c, torch.tensor([0, 1]), b, gamma=500.0, chunk_size=2)
        torch.testing.assert_close(got, torch.tensor(math.log(5.0)))
        torch.testing.assert_close(
            torch.autograd.grad(got, b)[0], torch.tensor([-0.3, -0.3, 0.2, 0.2, 0.2])
        )
    empty = linear_mile_loss(e, c, torch.tensor([-2, 5]), group_mask=torch.tensor([True, False]))
    assert empty.item() == 0.0
    empty.backward()
    assert e.grad.count_nonzero() == c.grad.count_nonzero() == 0


@pytest.mark.parametrize("rho", [1.1, -0.01, float("nan")])
def test_validation(rho):
    args = torch.zeros(2, 2), torch.zeros(3, 2), torch.tensor([0, 1])
    with pytest.raises(ValueError, match="min_ess_fraction"):
        linear_mile_loss(*args, min_ess_fraction=rho)
    with pytest.raises(ValueError, match="mile_min_ess_fraction"):
        linear_cross_entropy(*args, mile_enabled=True, mile_min_ess_fraction=rho)


def test_require_token_mile():
    e, c, t = torch.zeros(2, 2), torch.zeros(3, 2), torch.tensor([0, 1])
    with pytest.raises(ValueError, match="mile_min_ess_fraction"):
        linear_cross_entropy(e, c, t, mile_min_ess_fraction=0.5)
    with pytest.raises(ValueError, match="mile_min_ess_fraction"):
        linear_cross_entropy(
            e,
            c,
            t[:, None],
            mile_enabled=True,
            patch_training_enabled=True,
            mile_min_ess_fraction=0.5,
        )
    with pytest.raises(TypeError, match="boolean"):
        linear_mile_loss(e, c, t, group_mask=t)
    with pytest.raises(ValueError, match="float32"):
        linear_mile_loss(e, c, t, gamma=1e40)
    with pytest.raises(ValueError, match="float32"):
        linear_cross_entropy(e, c, t, mile_enabled=True, mile_gamma=1e40)


@cuda
@pytest.mark.parametrize("rows", [2, 129])
def test_patch_general_power_excludes_empty_rows(rows):
    from cut_cross_entropy.cce_patch import patch_loss_forward

    x = torch.linspace(1.0, 5.0, rows, device="cuda")
    x[0] = 9.0
    labels = torch.zeros(rows, 2, device="cuda", dtype=torch.long)
    labels[0] = -100
    labels[-1, 1] = -100
    n = (labels >= 0).sum(1)
    w = torch.softmax((80 * x.double().log1p()).masked_fill(n == 0, -torch.inf), 0)
    got, ce, dense, sparse = patch_loss_forward(
        x, x * 0, torch.zeros_like(labels, dtype=x.dtype), labels, 10000, 80.0, True
    )
    expected = (w * x * n).sum() / (w * n).sum()
    torch.testing.assert_close(got, expected.float())
    torch.testing.assert_close(ce, (x * n).sum() / n.sum())
    torch.testing.assert_close(dense, (w * n * rows / (w * n).sum()).float(), rtol=4e-5, atol=2e-5)
    assert sparse.isfinite().all()


@cuda
def test_large_count_preserves_singleton_complement():
    from cut_cross_entropy.cce_mile import (
        _MULTI_BLOCK_TOKENS,
        _mile_normalize_loss_kernel,
        _mile_weight_sum_kernel,
    )

    # Launch only block zero. All other blocks have already contributed
    # (n - block) unit weights to the true group. Only this block has a
    # false member. FP32 would round the full n down to the true count.
    n, block = 2**24 + 1, _MULTI_BLOCK_TOKENS
    sums = torch.tensor([0.0, n - block, 0.0], device="cuda")
    sums.view(torch.int32)[2] = n - block
    group = torch.arange(block, device="cuda") != 0
    zeros = torch.zeros(block, device="cuda")
    weights = torch.empty_like(zeros)
    losses = torch.empty_like(zeros)
    _mile_weight_sum_kernel[(1,)](
        zeros,
        zeros,
        weights,
        group,
        sums,
        zeros,
        1.0,
        10.0,
        n,
        GAMMA_MODE=1,
        HAS_GROUP_MASK=True,
        USE_ESS=False,
        BLOCK_B=block,
    )
    _mile_normalize_loss_kernel[(1,)](
        zeros,
        weights,
        group,
        sums,
        losses,
        zeros,
        n,
        1.0,
        1.0,
        RETURN_METRICS=False,
        HAS_GROUP_MASK=True,
        MIN_ESS=0.0,
        BLOCK_B=block,
    )
    torch.testing.assert_close(weights, torch.ones_like(weights), rtol=0, atol=0)


@cuda
@pytest.mark.parametrize("n", [2, 16384, 16385, 32704])
@pytest.mark.parametrize("gamma", [8.0, 80.0])
def test_disjoint_populations_do_not_erase_the_minority(n, gamma):
    from cut_cross_entropy.cce_mile import cce_mile_forward_kernel, normalize_mile_weight_groups

    group = torch.arange(n, device="cuda") != 0
    h = group.float() * 9.0
    nll = torch.ones_like(h)
    w, losses, _ = cce_mile_forward_kernel(
        h, h * 0, nll, gamma, group_mask=group, max_entropy=10.0, mean_reduction=True
    )
    torch.testing.assert_close(w, nll)
    torch.testing.assert_close(losses.sum(), h.new_tensor(1.0))
    raw = torch.where(group, 1.0, 1e-8)
    normalized, _ = normalize_mile_weight_groups(raw, nll, group, mean_reduction=True)
    torch.testing.assert_close(normalized, nll)


@cuda
@pytest.mark.parametrize("size", [257, 16385])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("gamma,rho", [(0.0, 0.95), (1.0, 0.5), (7.0, 0.8), (42.0, 1.0)])
def test_projected_weights_match_independent_solution(size, grouped, gamma, rho):
    from cut_cross_entropy.cce_mile import cce_mile_forward_kernel

    index = torch.arange(size)
    h = ((index % 113).float() / 112).pow(3) * 9
    groups = (index % 7 == 0) if grouped else None
    expected = _oracle(h, gamma, groups, rho)
    h = h.cuda()
    nll = 0.5 + h / 4
    group = groups.cuda() if grouped else None
    weight, loss, mean = cce_mile_forward_kernel(
        h,
        torch.zeros_like(h),
        nll,
        gamma,
        group_mask=group,
        min_ess_fraction=rho,
        max_entropy=10.0,
        mean_reduction=True,
        return_unweighted_nll_mean=True,
    )
    torch.testing.assert_close(weight.cpu(), expected.float(), atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(mean, nll.mean())
    torch.testing.assert_close(loss, weight * nll / size)
    for members in [group, ~group] if grouped else [slice(None)]:
        w = weight[members].double()
        assert abs(float(w.mean()) - 1.0) < 2e-5
        assert float(w.mean().square() / w.square().mean()) >= rho - 2e-5


@cuda
@pytest.mark.parametrize("compile_model", [False, True])
def test_projected_module_gradient_metrics_and_compiler(compile_model):
    torch.manual_seed(931)
    dtype = torch.bfloat16
    e = torch.randn(2, 32, 64, device="cuda", dtype=dtype).requires_grad_()
    c = (torch.randn(257, 64, device="cuda", dtype=dtype) * 0.4).requires_grad_()
    y = torch.randint(0, 257, (2, 32), device="cuda")
    y[0, 4:9] = -100
    mask = torch.arange(64, device="cuda").reshape(2, 32) % 3 == 0
    module = LinearCrossEntropy(
        impl="cce_exact",
        shift=1,
        mile_enabled=True,
        mile_gamma=6.0,
        mile_min_ess_fraction=0.85,
        return_loss_metrics=True,
    )
    if compile_model:
        module = torch.compile(module, fullgraph=True, backend="aot_eager")
    got, metrics = module(e, c, y, mile_group_mask=mask)
    ref = linear_mile_loss(e, c, y, gamma=6.0, min_ess_fraction=0.85, group_mask=mask, shift=1)
    torch.testing.assert_close(got, ref, rtol=2e-3, atol=2e-3)
    torch.testing.assert_close(sum(metrics.values()), got.detach())
    for grad, expected in zip(torch.autograd.grad(got, (e, c)), torch.autograd.grad(ref, (e, c))):
        assert (grad.float() - expected.float()).norm() / expected.float().norm() < 0.03
