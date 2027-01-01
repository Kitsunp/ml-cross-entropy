"""Optional memory labels describe existing allocations on both JTok projection paths."""

import pytest
import torch

from cut_cross_entropy.leviathan import jtok


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("width", [64, 512])
@pytest.mark.parametrize("mixture", [False, True])
def test_projection_memory_annotations_identify_live_tensors(monkeypatch, width, mixture):
    recorded = {}

    def capture(name, **tensors):
        assert name == ("jtok.mixture" if mixture else "jtok.forward")
        recorded.update(tensors)

    monkeypatch.setattr(jtok, "annotate_tensors", capture)
    monkeypatch.setattr(jtok, "TORCH_2_14_MEMORY_ANNOTATIONS", True)
    n, m, d, g, experts = 3, 4, 8, 8, 2 if mixture else 1

    def ones(*shape):
        return torch.ones(shape, device="cuda", dtype=torch.bfloat16)

    result, modes = jtok._run_jtok_triton(
        ones(n, width),
        ones(n, d) * 0.5,
        ones(experts, m, d, g) * 0.1,
        ones(experts, m, width),
        ones(experts, d, width),
        ones(width),
        torch.linspace(0, 1, g, device="cuda"),
        torch.arange(experts, device="cuda").repeat(n, 1),
        torch.full((n, experts), 1.0 / experts, device="cuda"),
        torch.empty(0, device="cuda", dtype=torch.bool),
        norm_eps=1e-6,
        residual_scale=0.5,
        mixture=mixture,
    )
    assert recorded["modes"] is modes and recorded["output"] is result
    assert ("surface" in recorded) == (width >= jtok._SINGLE_TILE_HIDDEN_LIMIT)
    assert torch.isfinite(result).all() and torch.isfinite(modes).all()
