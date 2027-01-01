"""Startup reports must explain active departures without entering training graphs."""

import logging

import pytest
import torch

from cut_cross_entropy import (
    LinearCrossEntropy,
    PatchTrainingSchedule,
    linear_cross_entropy,
    linear_mile_loss,
    meap_mask_inputs,
    report_training_configuration,
)
from cut_cross_entropy import training_notices as notices
from cut_cross_entropy.leviathan.core import LeviathanConfig, LeviathanGenerator


@pytest.fixture(autouse=True)
def capture(caplog, monkeypatch):
    saved = notices._REPORTED.copy()
    notices._REPORTED.clear()
    notices._log_once.cache_clear()
    monkeypatch.setenv("RANK", "0")
    caplog.set_level(logging.WARNING, logger="cut_cross_entropy.training")
    yield
    notices._REPORTED.clear()
    notices._REPORTED.update(saved)
    notices._log_once.cache_clear()


def messages(caplog):
    return "\n".join(r.getMessage() for r in caplog.records if r.name == notices._LOG.name)


def test_reporting_is_explicit_and_idempotent(caplog):
    assert report_training_configuration() == ()
    with pytest.raises(ValueError, match="Unknown training feature"):
        report_training_configuration("leviathan", "typo")
    assert not messages(caplog)
    got = report_training_configuration("leviathan", "leviathan", "jtokm")
    assert len(got) == 2 and "G - 1" in got[0] and "1/sqrt(2L)" in got[1]
    report_training_configuration("jtokm", "leviathan")
    assert messages(caplog).count("[CCE/leviathan]") == 1
    assert messages(caplog).count("[CCE/jtokm]") == 1


def test_nonprimary_does_not_log_or_touch_cuda(monkeypatch, caplog):
    monkeypatch.setenv("RANK", "3")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: pytest.fail("unexpected device sync"))
    assert len(report_training_configuration("leviathan", "target_residual")) == 2
    assert not messages(caplog)


def test_process_group_precedes_launcher_rank(monkeypatch, caplog):
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 1)
    report_training_configuration("jtok")
    assert not messages(caplog)


def reference_inputs():
    e = torch.randn(4, 3, requires_grad=True)
    c = torch.randn(5, 3, requires_grad=True)
    y = torch.arange(4)
    return e, c, y


def test_reference_reports_active_options_and_no_disabled_extras(caplog):
    args = reference_inputs()
    with torch.no_grad():
        linear_mile_loss(*args, rule="confidence_residual")
    linear_mile_loss(*args, gamma=0, min_ess_fraction=0.8)
    assert not messages(caplog)
    for _ in range(3):
        linear_mile_loss(
            *args, gamma=16, min_ess_fraction=0.8, group_mask=args[-1].remainder(2).bool()
        ).backward()
    for name in ("mile", "mile_high_gamma", "mile_ess", "mile_groups"):
        assert messages(caplog).count(f"[CCE/{name}]") == 1
    assert "confidence_residual" not in messages(caplog)
    linear_mile_loss(*args, rule="confidence_residual")
    assert "confident errors" in messages(caplog)


def test_patch_schedule_uses_completed_updates(caplog):
    PatchTrainingSchedule(0, 4)
    PatchTrainingSchedule(10, 1)
    assert not messages(caplog)
    assert PatchTrainingSchedule(5, 4).phase(5) == "token"
    assert "optimizer updates" in messages(caplog)


def test_meap_silent_when_disabled_or_inactive(caplog):
    ids = torch.arange(16).view(2, 8)
    meap_mask_inputs(ids, 22, enabled=False)
    meap_mask_inputs(ids, 22, mask_ratio=0.0)
    meap_mask_inputs(ids[:0], 22, implementation="torch")
    assert not messages(caplog)
    meap_mask_inputs(ids, 22, implementation="torch")
    assert messages(caplog).count("[CCE/meap]") == 1


def test_one_notice_at_capture_and_none_in_the_compiled_graph(caplog):
    graphs = []

    def inspect(model, _):
        graphs.append(model.graph)
        return model.forward

    def function(e):
        if torch.is_grad_enabled() and e.requires_grad:
            notices._announce("kahan")
            notices._announce_mile("entropy", 16, 0.8, True)
            notices._announce_mile("target_residual", 1, 0, False)
        return e.square().sum()

    call = torch.compile(function, backend=inspect, fullgraph=True)
    x = torch.randn(8, requires_grad=True)
    for _ in range(3):
        loss = call(x)
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], 2 * x)
    assert len(graphs) == 1
    assert "announce" not in str(graphs[0]) and "logging" not in str(graphs[0])
    for name in ("kahan", "mile", "mile_high_gamma", "mile_groups", "mile_ess", "target_residual"):
        assert messages(caplog).count(f"[CCE/{name}]") == 1


def test_leviathan_inference_then_eager_and_compiled_training(caplog):
    cfg = LeviathanConfig(
        vocab_size=64,
        hidden_size=8,
        generator_num_modes=2,
        generator_d_seed=4,
        generator_num_knots=4,
        generator_krank=2,
        dtype=torch.float32,
    )
    model = LeviathanGenerator(cfg)
    ids = torch.tensor([1, 27])
    model.eval()
    model(ids)
    model.train()
    with torch.no_grad():
        model(ids)
    assert not messages(caplog)
    compiled = torch.compile(model, backend="eager", fullgraph=True)
    outputs = compiled(ids)
    outputs.sum().backward()
    assert "zero derivative" in messages(caplog)
    torch.testing.assert_close(outputs, model(ids))
    assert messages(caplog).count("[CCE/leviathan]") == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("compiled", [True, False])
def test_default_ce_silent_then_residual_on_device(caplog, compiled):
    e = torch.randn(2, 8, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    c = torch.randn(41, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.randint(41, (2, 8), device="cuda")
    linear_cross_entropy(e, c, y, shift=1).backward()
    module = LinearCrossEntropy(
        shift=1, mile_rule="confidence_residual", mile_enabled=True, impl="cce_kahan_full_c"
    )
    if compiled:
        module = torch.compile(module, backend="aot_eager", fullgraph=True)
    with torch.no_grad():
        module(e, c, y)
    assert not messages(caplog)
    for _ in range(2):
        module(e, c, y).backward()
    for key in ("kahan", "confidence_residual"):
        assert messages(caplog).count(f"[CCE/{key}]") == 1
