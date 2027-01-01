"""A negligible cross-entropy derivative does not imply a negligible LSE derivative."""

import pytest
import torch
import torch.nn.functional as F

from cut_cross_entropy import linear_cross_entropy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("impl", ["cce", "cce_kahan_full_c", "cce_kahan_full_e", "cce_exact"])
def test_confident_predictions_preserve_lse_gradient(impl: str) -> None:
    if not torch.cuda.is_bf16_supported():
        pytest.skip("Requires BF16 support")

    # All rows have p[0] ~= 1. The CE gradient p - one_hot(0) is tiny,
    # while differentiating sum(LSE) adds p, including a full unit at 0.
    e = torch.full((32, 64), 0.125, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c = torch.full_like(e, 0.125, requires_grad=True)
    bias = torch.full((32,), -30.0, device=e.device, dtype=e.dtype)
    bias[0] = 30.0
    bias.requires_grad_()
    targets = torch.zeros(32, device=e.device, dtype=torch.long)

    logits = F.linear(e.float(), c.float(), bias.float())
    reference = F.cross_entropy(logits, targets) + torch.logsumexp(logits, dim=-1).sum()
    expected = torch.autograd.grad(reference, (e, c, bias))
    loss, lse = linear_cross_entropy(e, c, targets, bias=bias, return_lse=True, impl=impl)
    actual = torch.autograd.grad(loss + lse.sum(), (e, c, bias))
    for gradient, dense in zip(actual, expected):
        torch.testing.assert_close(gradient, dense)
