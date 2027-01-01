"""Pure CPU checks for the frozen subword register and paired seed uncertainty."""

import csv
import hashlib
import json
import math

import pytest

from scripts import summarize_mile_subwords as report

SEEDS = (487, 541, 607, 661, 719, 787)
STEPS = (880, 3520, 7040, 14080, 21120, 28160)


def _trial(raw, arm="CE", seed=487, **changes):
    design = dict(
        protocol=2,
        corpus="b215155d0845b2499f534a285474023102b39ca70a586b69b51849f64f04316f",
        train_bytes=269630498,
        train_subwords=67703203,
        shape=[4, 256, 256, 8192],
        engine="cce",
        impl="cce_kahan_full_c",
        steps=28160,
        lr=0.0006,
        optimizer="AdamW-fused-0.1-warmup440-cosine10pct",
        model="SubwordLM-v1",
        precision="bf16",
        context_binning="previous frequency mass 80/95",
        arm=arm,
        seed=seed,
    )
    design.update(changes)
    key = hashlib.sha256(
        json.dumps(design, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    env = dict(source=report.SOURCE, torch="2", cuda="13", numpy="2", gpu="mock")
    scores, training = {}, {}
    start = 129
    for i, step in enumerate(STEPS):
        delta = (-0.125 if seed <= 607 else 0.125) if arm == "F2" else 0
        ce = 6 + seed / 100 - i / 2 + delta
        score = dict(
            n=282810,
            ce=ce,
            entropy=3,
            accuracy=0.5,
            confidence=0.55,
            ece10=0.1,
            brier=0.6 + delta,
            ess_fraction=1,
            squared_logit_grad_ratio=1,
        )
        for group, offset in (("frequency", 0.25), ("context", -0.125)):
            score[group] = [[141405, ce + offset, 1], [141405, ce - offset, 1], [0, None, None]]
        scores[str(step)] = score
        training[str(step)] = dict(
            start=start,
            end=step,
            seconds=2.5,
            peak_allocated_bytes=12345,
            tokens_per_second=(step - start + 1) * 1024 / 2.5,
            last_training_loss=ce,
        )
        start = step + 1
    path = raw / arm / (key + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(dict(design=design, key=key, env=env, scores=scores, training=training))
    )
    return path


def _read(out, name):
    with (out / f"subword_{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_complete_paired_register_and_bin_views(tmp_path, capsys):
    for seed in SEEDS:
        for arm in ("CE", "F2", "M1", "R2"):
            _trial(tmp_path, arm, seed)
    out = tmp_path / "tables"
    report.summarize(tmp_path, out, complete=True)
    assert (
        "24 unique trials, 4 arms, 6 seeds, 6 checkpoints, 144 observations"
        in capsys.readouterr().out
    )
    points, summary, bins = (_read(out, name) for name in ("seeds", "summary", "bins"))
    assert (len(points), len(summary), len(bins)) == (144, 24, 144)
    assert len([r for r in summary if r["endpoint"] == "primary"]) == 4
    for row in points:
        key = next(p["key"] for p in points if p["seed"] == row["seed"] and p["arm"] == "CE")
        assert row["ce_key"] == key
        assert row["sha256"] == hashlib.sha256((tmp_path / row["path"]).read_bytes()).hexdigest()
        assert int(row["train_targets"]) == int(row["step"]) * 1024
    final = next(r for r in summary if r["arm"] == "F2" and r["step"] == "28160")
    assert final["n_seeds"] == "6" and final["wins"] == "3" and final["ties"] == "0"
    assert float(final["delta_ce"]) == pytest.approx(0, abs=1e-14)
    assert float(final["sd_delta_ce"]) == pytest.approx(0.125 * math.sqrt(6 / 5))
    assert float(final["delta_ce_low"]) == pytest.approx(-1 / 12)
    assert float(final["delta_ce_high"]) == pytest.approx(1 / 12)
    assert "descriptive" in final["uncertainty"]
    assert float(final["mean_gap"]) == pytest.approx(0.05)
    assert {row["by"] for row in bins} == {"target", "previous"}
    for row in bins:
        if row["n"] == "0":
            assert row["delta_ce"] == row["mean_ce"] == row["mean_weight"] == ""
        else:
            assert float(row["delta_ce"]) == pytest.approx(0, abs=1e-14)


def test_exact_percentile_limits_for_all_ordered_resamples():
    # For three negative and three positive units the resample positive count
    # is Binomial(6, 1/2). Its equal-tail 95% nearest ranks are one and five.
    assert report._interval([-1, 1] * 3) == pytest.approx((-2 / 3, 2 / 3))
    assert report._interval([1, 4]) == (1, 4)
    assert report._interval([1]) == (None, None)


def test_deduplicate_exact_copies_and_reject_conflicts(tmp_path):
    _trial(tmp_path)
    path = _trial(tmp_path, "F2")
    copy = _trial(tmp_path / "duplicate", "F2")
    assert path.read_bytes() == copy.read_bytes()
    out = tmp_path / "out"
    report.summarize(tmp_path, out)
    assert len(_read(out, "seeds")) == 12
    assert all(p["copies"] == "2" for p in _read(out, "seeds") if p["arm"] == "F2")
    assert all(p["delta_ce_low"] == "" for p in _read(out, "summary"))
    before = {p: p.read_bytes() for p in out.glob("*.csv")}
    report.summarize(tmp_path, out)
    assert all(p.read_bytes() == data for p, data in before.items())
    changed = json.loads(copy.read_bytes())
    changed["scores"]["880"]["brier"] = 0.25
    copy.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="Conflicting copies"):
        report.summarize(tmp_path, out)
    assert all(p.read_bytes() == data for p, data in before.items())


def test_only_pairs_with_matching_ce_and_complete_checks_the_grid(tmp_path):
    _trial(tmp_path)
    _trial(tmp_path, "M1", 541)
    with pytest.raises(ValueError, match="Missing paired CE"):
        report.summarize(tmp_path, tmp_path / "out")
    _trial(tmp_path, seed=541)
    with pytest.raises(ValueError, match="4 arms x 6 seeds"):
        report.summarize(tmp_path, tmp_path / "out", complete=True)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "override",
    [
        {"corpus": "a" * 64},
        {"seed": 17},
        {"arm": "M16"},
        {"train_subwords": 512},
        {"context_binning": "conditional entropy"},
        {"lr": 0.001},
        {"protocol": 1},
    ],
)
def test_reject_even_self_consistently_rehashed_unregistered_trials(tmp_path, override):
    _trial(tmp_path, **override)
    with pytest.raises(ValueError, match="protocol 2"):
        report.summarize(tmp_path, tmp_path / "out")


@pytest.mark.parametrize(
    "field,value",
    [
        ("key", "a" * 64),
        ("env.source", "b" * 64),
        ("env.gpu", "other"),
        ("training.880.start", 128),
        ("training.880.seconds", 1),
        ("training.880.peak_allocated_bytes", -1),
        ("training.14080.last_training_loss", float("inf")),
        ("scores.880.ece10", 0.01),
        ("scores.880.brier", 2.1),
        ("scores.3520.n", 282811),
        ("scores.880.accuracy", 0.123456),
        ("scores.7040.squared_logit_grad_ratio", None),
        ("scores.21120.frequency", []),
        ("scores.14080", None),
        ("training.880", None),
    ],
)
def test_invalid_metrics_source_or_window_stop_before_writing(tmp_path, field, value):
    _trial(tmp_path)
    path = _trial(tmp_path, "M1")
    item = json.loads(path.read_bytes())
    keys = field.split(".")
    obj = item
    for key in keys[:-1]:
        obj = obj[key]
    obj[keys[-1]] = value
    path.write_text(json.dumps(item))
    with pytest.raises(ValueError):
        report.summarize(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_manifest_checksum_fails_closed(tmp_path, monkeypatch):
    meta = json.loads(report.MANIFEST.read_bytes())
    meta["train"]["tokens"] += 1
    path = tmp_path / "other.json"
    path.write_text(json.dumps(meta))
    monkeypatch.setattr(report, "MANIFEST", path)
    with pytest.raises(ValueError, match="manifest"):
        report._design()
