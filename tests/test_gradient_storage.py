"""A consumed FP16 buffer must have exactly the old BF16 output bits."""

import pytest
import torch
import triton
import triton.language as tl

from cut_cross_entropy.cce_backward import (
    _finalize_scaled_gradient,
    _finalize_scaled_gradient_with_mu,
    _gradient_cast_offsets,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@triton.jit
def _probe_tile(Out, base, WIDE: tl.constexpr):
    offsets = _gradient_cast_offsets(base + tl.program_id(0), 256, WIDE)
    tl.store(Out + tl.arange(0, 256), offsets)


@pytest.mark.parametrize("pid", [0, (1 << 23) - 1, 1 << 23, 1 << 24])
def test_large_gradient_offsets_without_allocating_the_full_classifier(pid):
    result = torch.empty(256, device="cuda", dtype=torch.int64)
    _probe_tile[(1,)](result, pid, WIDE=pid >= 2**23)
    assert torch.equal(result, torch.arange(256, device="cuda") + pid * 256)


@pytest.mark.parametrize("scale", [1.0, 16.0, 1024.0])
@pytest.mark.parametrize("with_mu", [False, True])
@pytest.mark.parametrize("width", [1, 257])
def test_reuse_matches_original_cast(scale, with_mu, width):
    # All finite bit patterns plus signed zeros, infinities, subnormals and NaNs.
    raw = torch.arange(-32768, 32768, dtype=torch.int32, device="cuda").short().view(torch.float16)
    if width > 1:
        raw = torch.cat((raw, raw[: width - raw.numel() % width]))
    source = raw.view(-1, width)
    original = source.clone()
    mu = torch.linspace(-0.25, 0.25, width, device="cuda")
    n = torch.tensor(source.size(0), device="cuda", dtype=torch.int32)
    do = torch.tensor(-1.75, device="cuda")

    def call(x, **kwargs):
        if with_mu:
            return _finalize_scaled_gradient_with_mu(
                x, torch.bfloat16, scale, mu, n, do, 0.003, **kwargs
            )
        return _finalize_scaled_gradient(x, torch.bfloat16, scale, **kwargs)

    separate = call(source)
    assert separate.dtype == torch.bfloat16 and separate.data_ptr() != source.data_ptr()
    assert torch.equal(original.view(torch.int16), source.view(torch.int16))
    current = call(source, consume=True)
    assert current.data_ptr() == source.data_ptr() and current.dtype == torch.bfloat16
    assert torch.equal(current.view(torch.int16), separate.view(torch.int16))


@pytest.mark.parametrize(
    "dtype, out",
    [
        (torch.float32, torch.bfloat16),
        (torch.float16, torch.float32),
        (torch.bfloat16, torch.float16),
    ],
)
def test_other_casts_are_still_out_of_place(dtype, out):
    x = torch.randn((5, 655), device="cuda", dtype=dtype)
    before = x.clone()
    result = _finalize_scaled_gradient(x, out, 8.0, consume=True)
    assert result.data_ptr() != x.data_ptr()
    assert torch.equal(before, x)
    assert torch.equal(result, (before.float() / 8).to(out))


def test_cuda_graph_replay_consumes_only_the_private_intermediate():
    source = torch.randn((129, 513), device="cuda", dtype=torch.float16)

    def run():
        return _finalize_scaled_gradient(source.clone(), torch.bfloat16, 64.0, consume=True)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run()
    for offset in (0.0, -0.5, 1.0):
        source.add_(offset)
        graph.replay()
        assert result.data_ptr() != source.data_ptr()
        assert torch.equal(result, (source.float() / 64).to(torch.bfloat16))
