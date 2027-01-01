"""Run with TRITON_INTERPRET=1 on CPU or with native Triton on a BF16 GPU."""

import os
from contextlib import nullcontext

import pytest
import torch

pytest.importorskip("triton")

from benchmark import leviathan_product_triton as probe
from benchmark.leviathan_product import lp0


@pytest.fixture(scope="module")
def device():
    if os.environ.get("TRITON_INTERPRET") == "1":
        return "cpu"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "cuda"
    pytest.skip("Use TRITON_INTERPRET=1 for interpreted CPU kernels")


def _strict_math(device):
    if device == "cpu":
        # The Triton interpreter evaluates both tl.where branches in NumPy.
        # Fail even if a masked log(0) or division by zero is hidden later.
        import numpy

        return numpy.errstate(divide="raise", invalid="raise", over="raise")
    return nullcontext()


def test_controlled_modes_and_near_zero_gradients(device):
    phi, g = probe.examples()
    mode, expected = probe.reference(phi, g)
    assert mode[0].item() == 0 and expected[0, 17].item() == -6
    assert expected[0].count_nonzero() == 1 and expected[1].count_nonzero() == 0

    with _strict_math(device):
        saved, grad = probe.run(phi.to(device), g.to(device), "LP2")
    assert saved.dtype == torch.bfloat16 and grad.dtype == torch.float32
    torch.testing.assert_close(saved.cpu().double(), mode, atol=0, rtol=0.008)
    torch.testing.assert_close(grad.cpu().double(), expected, atol=0, rtol=1e-5)
    assert grad[0].count_nonzero() == 1 and grad[1].count_nonzero() == 0
    assert saved[2] > 0 > saved[3]
    assert not grad[-1].count_nonzero()

    with _strict_math(device):
        old, old_grad = probe.run(phi.to(device), g.to(device), "LP0")
    old_oracle, _ = lp0(phi.double().unsqueeze(-1), g.double().unsqueeze(-1))
    torch.testing.assert_close(old.cpu().double(), old_oracle[:, 0], atol=0, rtol=0.008)
    from_checkpoint = (g * old.cpu().float())[:, None] * phi.sign() / (phi.abs() + 1e-9)
    torch.testing.assert_close(old_grad.cpu(), from_checkpoint, atol=0, rtol=2e-6)
    assert old[0].item() != 0 and old_grad[0, 17].item() == 0
    assert old_grad[0].count_nonzero() == 127


def test_lp2_recomputes_without_reading_saved_bf16_modes(device):
    phi, g = probe.examples()
    expected = probe.reference(phi, g)[1]
    poisoned = torch.full_like(g, torch.nan, dtype=torch.bfloat16, device=device)
    grad = torch.empty_like(phi, device=device)
    with _strict_math(device):
        probe._backward[(len(g),)](
            phi.to(device), g.to(device), poisoned, grad, probe.WIDTH, True, num_warps=1
        )
    torch.testing.assert_close(grad.cpu().double(), expected, atol=0, rtol=1e-5)


def test_unrepresentable_mode_can_have_finite_nonzero_derivatives(device):
    phi = torch.ones(1, probe.WIDTH, dtype=torch.float32, device=device)
    phi[0, :2] = 2.0**-80
    with _strict_math(device):
        mode, grad = probe.run(phi, torch.ones(1, device=device), "LP2")
    assert mode.item() == 0
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad[:, :2], phi[:, :2], atol=0, rtol=1e-5)


def test_random_modes_and_vjps_against_fp64(device):
    phi, g = probe.random_inputs()
    assert phi.shape == (4096, 128)
    expected, grad = probe.reference(phi, g)
    # Cross-check the independent oracle with autograd on a few signed rows.
    direct = phi[:8].double().requires_grad_()
    product = direct.prod(1)
    torch.testing.assert_close(expected[:8], product)
    torch.testing.assert_close(grad[:8], torch.autograd.grad(product, direct, g[:8].double())[0])
    errors = {}
    for rule in probe.RULES:
        mode, actual = probe.run(phi.to(device), g.to(device), rule)
        assert mode.nbytes == 8192 and actual.nbytes == 2 * 1024**2
        assert actual.count_nonzero().item() == phi.numel()
        assert probe._relative_error(mode, expected) < 0.008
        errors[rule] = probe._relative_error(actual, grad)
    assert errors["LP2"] < 4e-6
    assert 1e-4 < errors["LP0"] < 0.008


def test_geometry_and_dtype_rejected_before_launch():
    phi, g = probe.examples()
    with pytest.raises(ValueError, match="128"):
        probe.run(phi[:, :-1], g, "LP2")
    with pytest.raises(ValueError, match="4096"):
        probe.run(phi[:1].expand(4097, -1), g, "LP2")
    with pytest.raises(ValueError, match="upstream"):
        probe.run(phi, g[:-1], "LP0")
    with pytest.raises(ValueError, match="contiguous"):
        probe.run(phi.T.contiguous().T, g, "LP0")
    with pytest.raises(ValueError, match="FP32"):
        probe.run(phi.bfloat16(), g, "LP2")
    with pytest.raises(ValueError, match="LP0"):
        probe.run(phi, g, "LP1")
