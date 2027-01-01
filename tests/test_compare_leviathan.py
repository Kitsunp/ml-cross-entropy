"""Offline checks of paired scheduling, input fingerprints, parity and timing boundaries."""

import weakref

import numpy as np
import pytest
import torch

from benchmark import compare_leviathan as bench


def test_ab_ba_and_paired_ratios_include_raw_memory_peaks():
    assert bench._pair_orders(4, None) == [
        ("base", "candidate"),
        ("candidate", "base"),
        ("base", "candidate"),
        ("candidate", "base"),
    ]

    def block(ms):
        return dict(
            wall_ms=ms,
            event_ms=ms,
            submit_ms=ms,
            wait_ms=0,
            sync_each_ms=ms,
            peak_B=1000 + ms,
            extra_B=ms,
            retained_B=0,
        )

    pairs = [dict(base=block(1), candidate=block(2)), dict(base=block(100), candidate=block(90))]
    result = bench._summary(pairs)
    assert result["wall_ms"]["base"] == 50.5
    assert result["wall_ms"]["candidate"] == 46
    # Median of paired changes +100% and -10%, independent of the ratio of medians.
    assert result["wall_ms"]["paired_pct"] == pytest.approx(45)
    assert result["wall_ms"]["range_pct"] == pytest.approx([-10, 100])
    assert result["wait_ms"]["paired_pct"] is None
    assert result["peak_B"] == {"base": 1100, "candidate": 1090}
    assert result["extra_B"] == {"base": 100, "candidate": 90}


@pytest.mark.parametrize("n", [8, 9, 4096])
def test_fixtures_replay_identical_cpu_parameters_without_advancing_rng(n):
    rng = torch.random.get_rng_state()
    model, ids, upstream, key = bench._fixture(n, 1729, "default")
    assert ids.shape == (n,) and ids.device.type == "cpu"
    assert len(upstream) == 1 and upstream[0].shape == (n, 512)
    assert len(dict(model.named_parameters())) == 6
    assert key == bench._fixture(n, 1729, "default")[-1]
    _, others, cotangents, shared = bench._fixture(n, 1729, "seed")
    assert shared != key and torch.equal(ids, others)
    assert torch.equal(upstream[0], cotangents[0])
    assert cotangents[1].shape == (n, 128)
    assert torch.equal(rng, torch.random.get_rng_state())


def test_source_and_reference_fallback_fail_closed(tmp_path):
    with pytest.raises(RuntimeError, match="checkout"):
        bench._source(tmp_path)
    with pytest.raises(RuntimeError, match="reference fallback"):
        bench._reject()


def test_numeric_comparison_preserves_codebook_repeat_noise(tmp_path):
    for label, offset in (("base", 0), ("candidate", 1)):
        for i in range(2):
            np.savez(
                tmp_path / f"{label}{i}.npz",
                embedding=np.array([3.0, 4.0]),
                codebooks=np.array([3.0 + i + 2 * offset, 4.0]),
            )
    report = bench._parity(tmp_path)
    assert report["deterministic_mismatches"] == []
    assert report["base_repeat"]["codebooks"]["relative_l2"] == pytest.approx(0.2)
    assert report["candidate_repeat"]["codebooks"]["max_abs"] == 1
    assert report["cross"]["codebooks"] == dict(exact=False, relative_l2=0.4, max_abs=2)
    np.savez(tmp_path / "candidate1.npz", embedding=np.array([3.0, 4.001]), codebooks=np.ones(2))
    assert bench._parity(tmp_path)["deterministic_mismatches"] == ["embedding"]


def test_comparison_rejects_nonfinite_or_incompatible_tensors_and_reports_zero_base():
    a = {"x": np.zeros(2)}
    assert bench._errors(a, a)["x"]["relative_l2"] == 0
    assert bench._errors(a, {"x": np.ones(2)})["x"]["relative_l2"] is None
    for b in ({"x": np.array([np.nan, 1.0])}, {"x": np.ones(1)}, {"y": np.ones(2)}):
        with pytest.raises(ValueError):
            bench._errors(a, b)


def test_block_fences_once_then_per_step_and_releases_every_result(monkeypatch):
    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def synchronize(self):
            fences.append("event")

        def elapsed_time(self, other):
            return 14

    class Result:
        pass

    refs, fences = [], []

    def step():
        assert all(ref() is None for ref in refs)
        output, grad = Result(), Result()
        refs.extend((weakref.ref(output), weakref.ref(grad)))
        return output, grad

    ticks = iter([0.0, 0.012, 0.018, 0.025, 0.051])
    monkeypatch.setattr(bench.time, "perf_counter", lambda: next(ticks))
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: fences.append("device"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: fences.append("reset"))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 100)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 160)
    row = bench._block(step, steps=4, warmup=2)
    assert fences == ["device", "reset", "event"] + ["device"] * 4
    assert len(refs) == 20 and all(ref() is None for ref in refs)
    assert row == pytest.approx(
        dict(
            event_ms=3.5,
            submit_ms=3,
            wait_ms=1.5,
            wall_ms=4.5,
            sync_each_ms=6.5,
            resident_B=100,
            peak_B=160,
            extra_B=60,
            retained_B=0,
        )
    )
