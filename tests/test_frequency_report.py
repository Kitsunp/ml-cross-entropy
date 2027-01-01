"""Synthetic byte records make conditional and whole-text CE changes distinct."""

import csv
import hashlib
import itertools
import json
import math

import pytest

from scripts import summarize_mile_frequency as report


def _trial(root, corpus, arm, seed):
    _, train, counts = report.CORPORA[corpus]
    n = sum(counts)
    design = dict(report.DESIGN, corpus=corpus, train_bytes=train, arm=arm, seed=seed)
    key = hashlib.sha256(
        json.dumps(design, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    env = dict(source=report.SOURCE, torch="2", gpu="test", cuda="13")
    scores = {}
    for step in (220, 880, 1760, 3520, 7040, 10560, 14080):
        base = 3 + seed / 1000 + step / 1e5
        gap = (1 if seed <= 227 else -1) if arm == "F2" else 0
        # Head and tail changes exactly cancel per seed; interval widths cannot be added.
        delta = 0.125 if arm == "R2" else 0.0
        offsets = (gap * (n - counts[0]) / counts[0], -gap, -gap)
        bins = [[k, base + delta + offset, 1] for k, offset in zip(counts, offsets)]
        scores[str(step)] = dict(
            n=n,
            ce=base + delta,
            entropy=2,
            ess_fraction=1,
            squared_logit_grad_ratio=1,
            accuracy=(n // 2 + int(arm == "R2")) / n,
            confidence=0.625 + delta,
            frequency=bins,
            context=[[n, base + delta, 1], [0, None, None], [0, None, None]],
        )
    path = root / (key + ".json")
    root.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(dict(key=key, design=design, env=env, scores=scores)))
    return path


@pytest.fixture
def archive(tmp_path):
    raw = tmp_path / "raw"
    for args in itertools.product(report.CORPORA, report.ARMS, report.SEEDS):
        _trial(raw, *args)
    return raw


def _read(out, name):
    with (out / f"frequency_{name}.csv").open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def test_paired_breakdown_recombines_before_resampling(archive, tmp_path):
    _trial(archive / "duplicate", next(iter(report.CORPORA)), "F2", 109)
    out = tmp_path / "tables"
    report.summarize(archive, out)
    summary, bins = _read(out, "summary"), _read(out, "bins")
    assert len(summary) == 56 and len(bins) == 168
    assert {r["dataset"] for r in summary} == {"stories", "shakespeare"}
    assert sum(r["endpoint"] == "primary" for r in summary) == 8
    for i, s in enumerate(summary):
        subset = bins[3 * i : 3 * i + 3]
        assert [b["training_mass_pct"] for b in subset] == ["0-80", "80-95", "95-100"]
        assert all(
            b["dataset"] == s["dataset"] and b["arm"] == s["arm"] and b["step"] == s["step"]
            for b in subset
        )
        assert s["seeds"] == "109 163 227 281 347 419" and s["n_seeds"] == "6"
        assert sum(float(b["contribution"]) for b in subset) == pytest.approx(float(s["delta_ce"]))
        assert sum(float(b["share"]) for b in subset) == pytest.approx(1)
        for b in subset:
            assert float(b["contribution"]) == pytest.approx(
                float(b["share"]) * float(b["delta_ce"])
            )
        tail = int(s["tail_n"]) / int(s["n"])
        if s["arm"] == "F2":
            assert float(s["sd_head_contribution"]) == pytest.approx(tail * math.sqrt(6 / 5))
            assert float(s["tail_contribution_low"]) == pytest.approx(-tail * 2 / 3)
            assert float(s["tail_delta_ce_high"]) == pytest.approx(2 / 3)
            assert float(s["sd_delta_ce"]) == float(s["delta_ce_high"]) == 0
            assert s["ties"] == "6"
        elif s["arm"] == "R2":
            assert float(s["tail_contribution"]) == pytest.approx(0.125 * tail)
            assert float(s["head_break_even_delta_ce"]) == pytest.approx(-0.125 * tail / (1 - tail))
            assert float(s["delta_confidence"]) == pytest.approx(0.125)
            assert float(s["delta_gap"]) == pytest.approx(0.125 - 1 / int(s["n"]))
            assert float(s["delta_accuracy"]) == pytest.approx(1 / int(s["n"]))
            assert float(s["delta_ce_low"]) == pytest.approx(0.125)
        assert "accuracy" not in subset[0] and "mean_confidence" not in subset[0]


@pytest.mark.parametrize(
    "issue", ["missing", "duplicate", "counts", "source", "checkpoint", "key", "mass"]
)
def test_broken_confirmation_fails_before_writing(archive, tmp_path, issue):
    path = next(archive.glob("*.json"))
    row = json.loads(path.read_bytes())
    s = row["scores"]["7040"]
    if issue == "missing":
        path.unlink()
    else:
        if issue == "duplicate":
            path = archive / "dup" / path.name
            path.parent.mkdir()
            s["confidence"] = 0.3
        elif issue == "counts":
            s["frequency"][0][0] += 1
            s["frequency"][1][0] -= 1
        elif issue == "source":
            row["env"]["source"] = "f" * 64
        elif issue == "checkpoint":
            del row["scores"]["7040"]
        elif issue == "key":
            row["key"] = "0" * 64
        else:
            s["frequency"][0][2] = 0.1
        path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        report.summarize(archive, tmp_path / "tables")
    assert not (tmp_path / "tables").exists()


def test_each_seed_is_checked_even_if_errors_would_cancel_in_the_mean():
    ref = dict(n=3, ce=1.0, frequency=[[1, 1.0, 1]] * 3)
    for sign in (-1, 1):
        with pytest.raises(ValueError, match="reconstruct"):
            report._contributions(dict(ref, ce=1 + sign * 1e-10), ref)
