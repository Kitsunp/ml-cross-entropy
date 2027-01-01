"""CPU checks for direct spline inputs and post-measurement reporting."""

from __future__ import annotations

import json
import sys

import pytest
import torch

from benchmark import leviathan_jtok as bench
from benchmark.jtok_fixture import direct_coefficients, gradient_health


def _case(variant="jtok", dtype=torch.bfloat16, fixture="signal"):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1729)
        model = bench.JTokStack(
            layers=2,
            hidden=64,
            d_seed=128,
            knots=16,
            modes=4,
            experts=5,
            top_k=2,
            variant=variant,
            backend="torch",
            dtype=dtype,
            fixture=fixture,
        )
        x = 0.02 * torch.randn(1, 8, 64, dtype=dtype)
        z = torch.randn(1, 8, 128, dtype=dtype).sigmoid()
    return model, (x, z, torch.ones(1, 8, dtype=torch.bool))


@pytest.mark.parametrize("variant", ["jtok", "jtokm"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_only_spline_initialization_changes_and_both_surface_gradients_recover(variant, dtype):
    old, original = _case(variant, dtype, "legacy")
    new, current = _case(variant, dtype)
    assert all(torch.equal(a, b) for a, b in zip(original, current))
    previous = dict(old.named_parameters())
    for name, parameter in new.named_parameters():
        assert parameter.dtype == dtype
        assert torch.equal(parameter, previous[name]) == (not name.endswith("spline_coeff"))

    # Replay the first layer's historical random draws independently.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1729)
        torch.nn.Linear(64, 64, bias=False, dtype=dtype)
        noise = torch.randn_like(old.layers[0].spline_coeff)
    assert torch.equal(old.layers[0].spline_coeff, noise * 0.15)
    assert torch.equal(new.layers[0].spline_coeff, 1 + 0.1 * noise)

    for model, status in [(old, "dead_surface"), (new, "active")]:
        loss, _ = bench._step(
            model,
            model,
            current,
            training=True,
            aux_weight=1e-4,
            experts=5,
            top_k=2,
            optimizer=None,
        )
        assert torch.isfinite(loss)
        assert all(layer.W_res.grad.count_nonzero() for layer in model.layers)
        health = gradient_health(model, current[2])
        assert health["status"] == status
        assert health["valid_tokens"] == 8
        assert len(health["layers"]) == 2
        for metrics in health["layers"]:
            for name in ("spline_coeff", "W_out"):
                assert metrics[name]["nonfinite"] == 0
                assert (metrics[name]["nonzero"] > 0) == (model is new)
                assert (metrics[name]["max_abs"] > 0) == (model is new)


def test_missing_invalid_and_partial_gradients_are_distinguishable():
    model, (_, _, mask) = _case()
    assert gradient_health(model, mask)["status"] == "missing_gradient"
    for block in model.layers:
        for parameter in (block.spline_coeff, block.W_out):
            parameter.grad = torch.ones_like(parameter)
    assert gradient_health(model, ~mask)["status"] == "no_valid_tokens"
    model.layers[0].W_out.grad.zero_()
    assert gradient_health(model, mask)["status"] == "partial_signal"
    model.layers[0].W_out.grad.view(-1)[0] = torch.nan
    health = gradient_health(model, mask)
    assert health["status"] == "nonfinite"
    assert health["layers"][0]["W_out"]["nonfinite"] == 1
    json.dumps(health, allow_nan=False)
    assert gradient_health(model.eval(), mask)["status"] == "not_measured"
    model.train().layers = torch.nn.ModuleList()
    assert gradient_health(model, mask)["status"] == "not_measured"


def test_fixture_selection(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["probe", "--fixture", "legacy"])
    assert bench._parse_args().fixture == "legacy"
    with pytest.raises(ValueError, match="signal or legacy"):
        direct_coefficients(1, 2, 3, 4, torch.float32, "unknown")


def test_dead_signal_is_diagnostic_and_profile_does_not_change_peaks(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["probe", "--profile", "--steps", "1", "--warmup", "0"])
    args = bench._parse_args()
    model, inputs = _case(args.variant)
    monkeypatch.setattr(bench, "_make_model", lambda *_: model)
    monkeypatch.setattr(bench, "_make_inputs", lambda *_: inputs)
    monkeypatch.setattr(bench, "_seed_everything", lambda _: None)
    monkeypatch.setattr(torch._dynamo, "reset", lambda: None)
    monkeypatch.setattr(torch._dynamo.utils, "counters", {})
    peak = 130
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "mock")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (0, 0))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 100)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 120)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: peak)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: peak + 30)

    def measure(*_, **kwargs):
        nonlocal peak
        peak = 150
        for layer in model.layers:
            for parameter in (layer.spline_coeff, layer.W_out):
                parameter.grad.zero_()
        return 1.0, 2.0, 3.0, torch.tensor(0.1), None

    def inspect(model, mask):
        nonlocal peak
        peak = 888
        return gradient_health(model, mask)

    def profile(*_, **kwargs):
        nonlocal peak
        peak = 999
        model.layers[0].W_out.grad.fill_(1)
        return {"trace": "mock"}

    monkeypatch.setattr(bench, "_measure_step", measure)
    monkeypatch.setattr(bench, "gradient_health", inspect)
    monkeypatch.setattr(bench, "_profile_once", profile)
    report = bench._run_backend(args, "torch")
    assert report["fixture"] == "signal"
    assert report["gradient_health"]["status"] == "dead_surface"
    assert report["timing_scope"] == "diagnostic_only"
    assert report["profile"] == {"trace": "mock"}
    assert report["memory"] == {
        "baseline_allocated_bytes": 100,
        "baseline_reserved_bytes": 120,
        "cold_peak_allocated_bytes": 130,
        "cold_peak_reserved_bytes": 160,
        "peak_allocated_bytes": 150,
        "peak_reserved_bytes": 180,
        "incremental_peak_allocated_bytes": 50,
        "incremental_peak_reserved_bytes": 60,
    }
