"""CPU checks for paired workload construction and checkout identity."""

import argparse
import inspect
import sys

import pytest
import torch

from benchmark import compare_mile_population as compare
from benchmark import mile_population as runner


def _options(monkeypatch, *args, paired=True):
    monkeypatch.setattr(sys, "argv", ["benchmark", *args])
    parser = argparse.ArgumentParser()
    parser.add_argument("--ess", type=float, default=0.0)
    parser.set_defaults(warmup=2, steps=4)
    return compare._study_options(parser, paired=paired)


def test_legacy_defaults_and_target_mask(monkeypatch):
    args = _options(monkeypatch)
    assert args.cases == ["ce", "mile_mu", "group", "group8", "patch", "reference", "train"]
    assert args.impl == "cce_kahan_full_c" and args.mu is None
    for case in args.cases:
        flags = runner._flags(case, 0.0, None, args.impl, args.mu)
        assert flags["mu_loss_enabled"] == (case != "ce")
        assert "mile_rule" not in flags

    y = torch.zeros(64, 512, dtype=torch.long)
    expected = y.clone()
    expected[:, 1:85] = -100
    expected[:18, 85] = -100
    runner._mask_targets(y, 27310)
    torch.testing.assert_close(y, expected)


@pytest.mark.parametrize("base", ["ce", "m1"])
@pytest.mark.parametrize("candidate", ["f2", "r2"])
@pytest.mark.parametrize("mu", [True, False])
def test_controls_match_between_workers(monkeypatch, base, candidate, mu):
    args = _options(
        monkeypatch,
        "--base-rule",
        base,
        "--candidate-rule",
        candidate,
        "--impl",
        "cce_exact",
        "--mu" if mu else "--no-mu",
        "--shape",
        "4",
        "129",
        "256",
        "16384",
        "--valid",
        "511",
    )
    assert args.cases == ["head", "group"]
    a, b = [compare._request(args, "group", key) for key in ("base", "candidate")]
    assert a.pop("rule") == base and b.pop("rule") == candidate
    assert a == b and a["mu"] is mu and a["seed"] == 2027 and a["valid"] == 511
    for rule in (base, candidate):
        flags = runner._flags("group", a["ess"], rule, a["impl"], a["mu"])
        assert flags["mu_loss_enabled"] is mu
        assert flags["impl"] == "cce_exact" and flags["shift"] == 1
        assert flags.get("mile_enabled", False) == (rule != "ce")
        assert flags.get("mile_rule") == {"f2": "target_residual", "r2": "confidence_residual"}.get(
            rule
        )
        assert flags.get("mile_gamma", 1) == 1 and not flags.get("mile_min_ess_fraction")
        inspect.signature(runner.cce.linear_cross_entropy).bind(None, None, None, **flags)


def test_same_seed_reuses_head_inputs_and_population_mask(monkeypatch):
    def on_cpu(fn):
        return lambda *a, **kw: fn(*a, **dict(kw, device="cpu"))

    observed = []

    def capture(e, c, y, **flags):
        observed.append((e.detach(), c.detach(), y, flags.get("mile_group_mask")))
        return e.sum() + c.sum()

    monkeypatch.setattr(torch, "randn", on_cpu(torch.randn))
    monkeypatch.setattr(torch, "randint", on_cpu(torch.randint))
    monkeypatch.setattr(runner.cce, "linear_cross_entropy", capture)
    for rule in ("ce", "m1", "f2", "r2"):
        torch.manual_seed(2027)
        flags = runner._flags("group", 0, rule, "cce", False)
        step, _ = runner._head("group", flags, (3, 17, 8, 32), 41)
        step()
    assert observed[0][-1] is None
    assert observed[1][-1].dtype == torch.bool
    for e, c, y, group in observed[1:]:
        torch.testing.assert_close((e, c, y), observed[0][:3])
        torch.testing.assert_close(group, observed[1][-1])
        assert (y[:, 1:] >= 0).sum() == 41


def test_balanced_order_and_wrong_checkout(monkeypatch, tmp_path):
    ab, ba = ("base", "candidate"), ("candidate", "base")
    assert compare._pair_orders(4, None) == [ab, ba, ab, ba]
    orders = compare._pair_orders(12, 27)
    assert orders == compare._pair_orders(12, 27)
    assert orders.count(ab) == orders.count(ba) == 6
    monkeypatch.chdir(tmp_path)
    with pytest.raises(RuntimeError, match="checkout"):
        runner._source(gpu=False)


def test_explicit_modes_and_errors(monkeypatch):
    args = _options(monkeypatch, "--rule", "F2", paired=False)
    assert args.rule == "f2" and args.mu is False
    with pytest.raises(SystemExit):
        _options(monkeypatch, "--base-rule", "ce")
    with pytest.raises(SystemExit):
        _options(monkeypatch, "--rule", "f2", "--ess", "0.1", paired=False)
    with pytest.raises(SystemExit):
        _options(monkeypatch, "--rule", "r2", "--cases", "patch", paired=False)
    with pytest.raises(SystemExit):
        _options(monkeypatch, "--shape", "2", "5", "16", "18", "--valid", "9")
