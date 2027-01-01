"""Fullgraph mask transitions and CUDA runtime evidence without requiring a GPU."""

import pytest

from benchmark.leviathan_replay import _runtime_events, run_case


@pytest.mark.parametrize(("name", "gradients"), [("leviathan", 7), ("jtok", 6), ("jtokm", 8)])
def test_compiled_mask_transitions(name, gradients):
    result = run_case(name)
    assert result["valid_rows"] == [16, 32, 0, 16]
    assert result["gradients"] == gradients
    assert result["graphs"] == 1
    assert result["new_graphs_after_warmup"] == 0
    assert result["cuda_graphs"]["status"] == "not_applicable"


def test_only_graph_launch_events_count_as_replay():
    ordinary = [
        "cudaGraphInstantiate",
        "cudaLaunchKernel",
        "_lev_bwd_chain_kernel",
        "cudaGraphLaunchKernel",
    ]
    assert _runtime_events(ordinary) == {
        "status": "not_observed",
        "launches": {},
        "leviathan_backward_kernels": 1,
    }
    replay = _runtime_events(
        [*ordinary, "cudaGraphLaunch", "cudaGraphLaunch", "cuGraphLaunch_ptsz"]
    )
    assert replay["status"] == "observed"
    assert replay["launches"] == {"cudaGraphLaunch": 2, "cuGraphLaunch_ptsz": 1}
