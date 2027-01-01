"""A loss cotangent may be a transpose, an expanded tensor, or a slice."""

import pytest
import torch

from cut_cross_entropy import linear_cross_entropy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("source", ["loss", "lse"])
@pytest.mark.parametrize("layout", ["transpose", "expand", "step"])
def test_vjp_accepts_non_contiguous_cotangents(source, layout):
    gen = torch.Generator(device="cuda").manual_seed(16)
    e = torch.randn((2, 3, 32), device="cuda", generator=gen, requires_grad=True)
    c = torch.randn((43, 32), device="cuda", generator=gen, requires_grad=True)
    labels = torch.tensor([[35, 9, 22], [1, 22, 9]], device="cuda")
    loss, lse = linear_cross_entropy(
        e, c, labels, return_lse=True, reduction="none", impl="cce_exact"
    )
    dst = loss if source == "loss" else lse
    cotangent = {
        "transpose": torch.arange(6.0, device="cuda").view(3, 2).T,
        "expand": torch.tensor([[1.0], [2.0]], device="cuda").expand(2, 3),
        "step": torch.arange(12.0, device="cuda").view(2, 6)[:, ::2],
    }[layout]
    assert not cotangent.is_contiguous()
    ref = torch.autograd.grad(dst, (e, c), cotangent.contiguous(), retain_graph=True)
    actual = torch.autograd.grad(dst, (e, c), cotangent)
    torch.testing.assert_close(actual, ref, atol=3e-6, rtol=3e-6)
