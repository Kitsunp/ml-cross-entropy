"""JTok cotangents may be views or an expanded scalar from Tensor.sum()."""

import pytest
import torch

from cut_cross_entropy.leviathan import jtok


def _cotangent(layout, rows, width, device, dtype):
    def ramp(n):
        return (torch.arange(n, device=device, dtype=torch.float32) / n - 0.4).to(dtype)

    if layout == "transpose":
        return ramp(rows * width).reshape(width, rows).t()
    if layout == "slice":
        return ramp(rows * width * 2).reshape(rows, 2 * width)[:, 1::2]
    return torch.ones((), device=device, dtype=dtype).expand(rows, width)


@pytest.mark.skipif(not jtok._TRITON_AVAILABLE, reason="Triton required for launch metadata")
@pytest.mark.parametrize("width,readers", [(32, 1), (512, 1), (513, 2)])
@pytest.mark.parametrize("layout", ["transpose", "slice", "sum"])
def test_backward_passes_cotangent_strides_without_materializing(
    monkeypatch, width, readers, layout
):
    """Inspect narrow, wide and multi-tile launcher metadata without running CUDA."""
    rows = 3
    upstream = _cotangent(layout, rows, width, "cpu", torch.float32)
    observed = []

    class Capture:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                if any(arg is upstream for arg in args):
                    observed.append((kwargs["GRAD_ROW_STRIDE"], kwargs["GRAD_COL_STRIDE"]))

            return launch

    monkeypatch.setattr(jtok, "_check_common_kernel_inputs", lambda *args: (1, 2, 4, 5, width))
    monkeypatch.setattr(jtok, "_jtok_wrap_kernel", lambda kernel: Capture())
    for flag in (
        "JTOK_COMPACT_SPLINE_VJP",
        "JTOK_SPARSE_COEFF_UPDATES",
        "JTOK_PROJECTION_SPLIT",
        "JTOK_ROUTE_VJP_FACTOR",
    ):
        monkeypatch.delenv(flag, raising=False)
    jtok._run_jtok_backward_triton(
        upstream,
        torch.ones(rows, width),
        torch.zeros(rows, 4),
        torch.ones(1, 2, 4, 5),
        torch.ones(1, 2, width),
        torch.ones(1, 4, width),
        torch.ones(width),
        torch.zeros(rows, 1, dtype=torch.long),
        torch.ones(rows, 1),
        torch.linspace(0, 1, 5),
        torch.tensor([True, False, True]),
        torch.ones(rows, 1, 2),
        norm_eps=1e-6,
        residual_scale=1.0,
        mixture=False,
    )
    assert observed == [upstream.stride()] * readers


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mixture", [False, True])
@pytest.mark.parametrize("width", [32, 512, 513])
@pytest.mark.parametrize("layout", ["transpose", "slice", "sum"])
def test_triton_noncontiguous_vjp_matches_contiguous(mixture, width, layout):
    rows, experts, seed, modes, knots = 3, (3 if mixture else 1), 4, 2, 5
    generator = torch.Generator().manual_seed(137)

    def value(*shape, scale=1.0, offset=0.0):
        data = offset + scale * torch.rand(shape, generator=generator)
        return data.to(device="cuda", dtype=torch.bfloat16).requires_grad_()

    delta = value(rows, width)
    z = value(rows, seed)
    params = (
        value(experts, modes, seed, knots, scale=0.05, offset=1.0),
        value(experts, modes, width),
        value(experts, seed, width, scale=0.1),
        value(width, scale=0.3, offset=0.2),
    )
    grid = torch.linspace(0, 1, knots, device=delta.device)
    mask = torch.tensor([True, False, True], device=delta.device)
    inputs = (delta, z, *params)
    if mixture:
        state = value(rows, width)
        router = value(experts, width, scale=2.0 / width, offset=-1.0 / width)
        inputs += (state, router)
        y, _ = jtok.jtokm_apply(
            delta, z, state, *params, router, grid, top_k=2, valid_mask=mask, backend="triton"
        )
    else:
        y = jtok.jtok_apply(delta, z, *params, grid, valid_mask=mask, backend="triton")

    cotangent = _cotangent(layout, rows, width, y.device, y.dtype)
    assert not cotangent.is_contiguous()
    expected = torch.autograd.grad(y, inputs, cotangent.contiguous(), retain_graph=True)
    if layout == "sum":
        actual = torch.autograd.grad(y.sum(), inputs)
    else:
        actual = torch.autograd.grad(y, inputs, cotangent)
    # Masked rows must carry every incoming bit, even in the early exit.
    torch.testing.assert_close(actual[0][1], cotangent[1], rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0.015, atol=2e-4)
