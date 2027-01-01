"""Regression for the [tokens, heads, rank] checkpoint when tokens == heads."""

import pytest
import torch

from cut_cross_entropy.leviathan import (
    LeviathanConfig,
    LeviathanGenerator,
    leviathan_backward,
    leviathan_forward_ref,
)


@torch.no_grad()
def test_reference_backward_preserves_shared_square_checkpoint():
    torch.manual_seed(1729)
    cfg = LeviathanConfig(
        vocab_size=64,
        hidden_size=8,
        generator_num_modes=2,
        generator_d_seed=4,
        generator_num_knots=4,
        generator_krank=3,
        dtype=torch.float32,
    )
    params = dict(LeviathanGenerator(cfg).named_parameters())
    ids = torch.tensor([1, 27])
    out, saved = leviathan_forward_ref(ids, params, cfg, save_intermediates=True, save_full=True)
    original = saved["modes_por_head"]
    assert not torch.equal(original[0, 1], original[1, 0])
    upstream = torch.randn_like(out)
    grads = leviathan_backward(upstream, params, cfg, saved, ids)
    assert saved["modes_por_head"] is original
    expected = torch.einsum("hnr,nd->hrd", original, upstream)
    torch.testing.assert_close(grads["head_out_weight"], expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("tokens", [8, 9])
@torch.no_grad()
def test_native_modes_keep_token_order_in_projection_vjp(monkeypatch, tokens, compact):
    from cut_cross_entropy.leviathan.backward_kernels import leviathan_backward_triton
    from cut_cross_entropy.leviathan.forward_impl import leviathan_forward

    if compact and torch.cuda.get_device_capability() < (12, 0):
        pytest.skip("compact requires compute capability 12.0 or later")
    monkeypatch.setenv("LEV_COMPACT_SPLINE", str(int(compact)))
    torch.manual_seed(1729)
    cfg = LeviathanConfig(generator_num_modes=8)
    generator = LeviathanGenerator(cfg).cuda()
    params = dict(generator.named_parameters())
    params["knot_grid"] = torch.linspace(0, 1, cfg.generator_num_knots, device="cuda")
    ids = torch.arange(tokens, device="cuda")
    out, saved = leviathan_forward(ids, params, cfg, save_intermediates=True)
    modes = saved["modes_por_head"]
    assert modes.shape == (tokens, cfg.generator_num_modes, cfg.generator_krank)
    assert not torch.equal(modes[0, 1], modes[1, 0])

    # dE[n,j] = 1[n == j] copies each token's modes into column j of dW.
    # This identity is exact even with BF16 inputs. No FP32 model is needed.
    grad = torch.eye(tokens, cfg.hidden_size, device=out.device).to(out.dtype)
    expected = torch.zeros_like(generator.head_out_weight)
    expected[:, :, :tokens] = modes.permute(1, 2, 0)
    result = leviathan_backward_triton(grad, params, cfg, saved, ids)
    assert result is not None
    torch.testing.assert_close(result["head_out_weight"], expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_square_full_reference_modes_remain_head_first():
    from cut_cross_entropy.leviathan.backward_kernels import leviathan_backward_triton

    torch.manual_seed(1729)
    cfg = LeviathanConfig()
    generator = LeviathanGenerator(cfg).cuda()
    params = dict(generator.named_parameters())
    ids = torch.arange(cfg.generator_num_modes, device="cuda")
    out, saved = leviathan_forward_ref(ids, params, cfg, save_intermediates=True, save_full=True)
    modes = saved["modes_por_head"]
    grad = torch.eye(ids.numel(), cfg.hidden_size, device=out.device).to(out.dtype)
    expected = torch.zeros_like(generator.head_out_weight)
    expected[:, :, : ids.numel()] = modes.transpose(1, 2)
    result = leviathan_backward_triton(grad, params, cfg, saved, ids)
    assert result is not None
    torch.testing.assert_close(result["head_out_weight"], expected, rtol=0, atol=0)
