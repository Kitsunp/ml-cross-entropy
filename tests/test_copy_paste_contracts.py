"""Regression checks for fractional MiLe metadata and Copy-Paste ranking."""

import math

import pytest
import torch

from cut_cross_entropy.copy_paste import _copy_paste_fractional_weights, copy_paste_loss


def test_fractional_metadata_validation_before_dispatch():
    h = torch.zeros(1, 2, 16)
    ids = torch.zeros(1, 2, dtype=torch.long)
    gate = torch.zeros(1, 2)
    args = (h, torch.zeros(8, 16), None, h, h, ids, ids.bool(), ids[..., None], gate, gate)
    with pytest.raises(TypeError, match="floating point"):
        copy_paste_loss(*args, use_mile=True, group_fraction=ids)
    with pytest.raises(ValueError, match="detached"):
        copy_paste_loss(*args, use_mile=True, group_fraction=gate.clone().requires_grad_())
    with pytest.raises(ValueError, match="float32"):
        copy_paste_loss(*args, use_mile=True, mile_gamma=1e40)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.01, 1.01])
def test_invalid_fraction_only_affects_supervised_rows(bad):
    n = torch.tensor([[2.0, 1.0, 0.0]])
    h = torch.tensor([[0.2, 1.5, 0.0]])
    f = torch.tensor([[0.25, 0.75, bad]])
    w = _copy_paste_fractional_weights(h.log1p(), n, n > 0, f, 2.0)
    raw = (1 + h[0, :2].double()).square()
    expected = torch.zeros_like(raw)
    for members in (f[0, :2], 1 - f[0, :2]):
        count = members * n[0, :2]
        expected += members * raw * count.sum() / (count * raw).sum()
    torch.testing.assert_close(w[0, :2], expected.float())
    assert w[0, 2] == 0
    f[0, 0] = bad
    invalid = _copy_paste_fractional_weights(h.log1p(), n, n > 0, f, 2.0)
    assert not torch.isfinite((n * invalid).sum())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_repeated_copy_target_cannot_outrank_itself(dtype):
    # Uniform vocabulary, two copies of one ID. ID 0 is in the base top three
    # and ID 3 is outside. Both are unique winners in the final mixture.
    h = torch.zeros(2, 2, 16, device="cuda", dtype=dtype)
    c = torch.zeros(8, 16, device="cuda", dtype=dtype)
    ids = torch.tensor([[0, 0], [3, 3]], device="cuda")
    gate = torch.full((2, 2), math.log(8), device="cuda")
    # With pointer scores of 32, summing normalized masses can exceed
    # exp(logsumexp(matches) - logsumexp(all)) by a few FP32 ulps.
    loss, ce, _, _, counts = copy_paste_loss(
        h,
        c,
        None,
        torch.full_like(h, 4.0),
        torch.full_like(h, 2.0),
        ids,
        torch.ones_like(ids, dtype=torch.bool),
        ids[..., None],
        gate,
        torch.full_like(gate, -20.0),
        need_topk=True,
    )
    torch.testing.assert_close(counts, gate.new_tensor([4.0, 4.0, 0.0, 4.0, 0.0]))
    torch.testing.assert_close(ce, gate.new_tensor(-math.log(0.5625)))
    torch.testing.assert_close(loss, ce)
