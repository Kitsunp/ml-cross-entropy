"""Independent CPU checks of the research oracle. Library dispatch is unchanged."""

import pytest
import torch

from benchmark.polynorm_extremes import scaled_polynorm


def _unscaled_double(x, weight, bias, eps):
    # Direct powers are safe in FP64 over the chosen comparison range.
    values = [x.pow(k) for k in (3, 2, 1)]
    branches = [z / (z.square().mean(-1, keepdim=True) + eps).sqrt() for z in values]
    return bias + sum(w * y for w, y in zip(weight, branches))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("eps", [1e-12, 1e-6, 0.5, 64.0])
def test_scaled_branches_and_vjps_against_direct_double(dtype, eps):
    pattern = torch.linspace(-1, 0.8, 37, dtype=dtype)
    scales = torch.tensor([0, 1e-5, 0.3, 1, 2, 1e5, 1e7, 1e13, 1e30], dtype=dtype)
    x = scales[:, None] * pattern
    args = (
        x.requires_grad_(),
        x.new_tensor([0.37, -0.21, 0.58], requires_grad=True),
        x.new_tensor([0.13], requires_grad=True),
    )
    direct = tuple(t.detach().double().requires_grad_() for t in args)
    upstream = torch.cos(x.detach() * 0.3)
    actual = scaled_polynorm(*args, eps=eps)
    expected = _unscaled_double(*direct, eps)
    grads = torch.autograd.grad(actual, args, upstream)
    reference = torch.autograd.grad(expected, direct, upstream.double())
    tol = 2e-5 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(actual.double(), expected, rtol=tol, atol=tol)
    # Absolute tolerances alone can miss a completely zero VJP on a large row.
    unit = scales.double().clamp_min(1)[:, None]
    torch.testing.assert_close(grads[0].double() * unit, reference[0] * unit, rtol=tol, atol=tol)
    for actual_grad, expected_grad in zip(grads[1:], reference[1:]):
        torch.testing.assert_close(actual_grad.double(), expected_grad, rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cubic_constant_rows_to_largest_finite_magnitude(dtype):
    magnitudes = torch.tensor([1e5, 1e7, 1e13, torch.finfo(dtype).max], dtype=dtype)
    x = magnitudes[:, None].expand(-1, 1536).requires_grad_()
    upstream = torch.linspace(-1, 2, 1536, dtype=dtype).expand_as(x)
    y = scaled_polynorm(x, x.new_tensor([1, 0, 0]), x.new_zeros(1))
    (g,) = torch.autograd.grad(y, x, upstream)
    # Epsilon is negligible here. For constant positive rows x * J^T u is 3(u - mean u).
    exact = 3 * (upstream - upstream.mean(-1, keepdim=True))
    tol = 3e-6 if dtype == torch.float32 else 1e-13
    torch.testing.assert_close(y, torch.ones_like(y), rtol=tol, atol=tol)
    torch.testing.assert_close(x * g, exact, rtol=tol, atol=tol)


def test_scaled_reference_rejects_invalid_epsilon():
    with pytest.raises(ValueError, match="epsilon"):
        scaled_polynorm(torch.ones(2, 3), torch.ones(3), torch.zeros(1), eps=0)
