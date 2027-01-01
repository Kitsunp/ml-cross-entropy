"""Protocol 4 controls with artificial scores and changing validation partitions."""

import csv
import hashlib
import itertools
import json
from statistics import fmean

import pytest

from scripts import summarize_mile_partition as report

SEEDS = (911, 967, 1009, 1087)
ARMS = "CE M1 F2 CT05 PT05 ET05 CW05 RA05 SA05 MG1 MGN05".split()
N = 1048575


def _trial(root, schedule="broad", arm="CE", seed=911):
    design = dict(
        protocol=4,
        corpus="cbb5fd6e62dbcc02229fbe206b6dce49936f3ed32dd4c46762cf41b1fa59b802",
        train_bytes=9437184,
        engine="dense",
        impl="dense-autograd",
        shape=[16, 128, 128, 256],
        steps=4604,
        lr=0.001,
        optimizer="AdamW-fused-0.01",
        model="ByteLM-v1",
        precision="bf16",
        schedule=schedule,
        seed=seed,
        arm=arm,
    )
    key = hashlib.sha256(
        json.dumps(design, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    repeated = schedule == "repeat"
    i = SEEDS.index(seed)
    plan = dict(
        order=f"{seed + int(repeated):064x}",
        tail=f"{i + 1 if repeated else 0:064x}",
        quarter=i if repeated else -1,
        unique_windows=18416 if repeated else 73664,
        rho=0.1,
    )
    scores = {}
    for j, step in enumerate(("1151", "2302", "4604")):
        # A higher raw CE under repeat must disappear from a difference of paired deltas.
        base = 2 + int(repeated) + 0.1 * j
        delta = {"RA05": 0.02, "SA05": 0.05, "CT05": 0.03, "PT05": 0.12 if repeated else 0.09}.get(
            arm, 0
        )
        change = -0.1 * (i + 1) if arm == "F2" else 0
        tail = N // 5 + 2000 * i if repeated else N // 5
        head_ce, tail_ce = base + delta, base + 1 + delta + change
        ce = ((N - tail) * head_ce + tail * tail_ce) / N
        event = 0.25 + delta
        bins = {
            "head": dict(n=N - tail, ce=head_ce, event=event, within=head_ce - event),
            "tail": dict(n=tail, ce=tail_ce, event=event, within=tail_ce - event),
            "entry": dict(n=1, ce=8 + change, event=1, within=7 + change),
        }
        scores[step] = dict(
            n=N,
            ce=ce,
            event=event,
            within=ce - event,
            accuracy=0.3,
            confidence=0.4,
            p_tail=0.18,
            inv2_ce=ce + 0.01 if arm == "F2" else None,
            bins=bins,
        )
    env = dict(source=report.SOURCE, torch="2", cuda="13", gpu="mock")
    path = root / schedule / (key + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(key=key, design=design, env=env, plan=plan, scores=scores)))
    return path


def _read(out, name):
    with (out / f"partition_{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_frozen_grid_contains_every_endpoint_and_both_special_contrasts(tmp_path):
    raw, out = tmp_path / "raw", tmp_path / "tables"
    for args in itertools.product(("broad", "repeat"), ARMS, SEEDS):
        _trial(raw, *args)
    _trial(raw / "duplicate")
    report.summarize(raw, out, complete=True)
    points, summary, bins, schedules = (
        _read(out, k) for k in ("seeds", "summary", "bins", "schedules")
    )
    assert (len(points), len(summary), len(bins), len(schedules)) == (312, 78, 234, 39)
    assert sum(r["endpoint"] == "primary" for r in summary) == 26
    assert all(r["seeds"] == "911 967 1009 1087" for r in summary)
    for row in points:
        assert float(row["delta_ce"]) == pytest.approx(
            float(row["head_contribution_ce"]) + float(row["tail_contribution_ce"])
        )
        assert float(row["delta_ce"]) == pytest.approx(
            float(row["delta_event"]) + float(row["delta_within"])
        )
        assert bool(row["inv2_ce"]) == (row["arm"] == "F2")
        if row["arm"] == "F2":
            assert float(row["inv2_minus_ce"]) == pytest.approx(float(row["delta_ce"]) + 0.01)
        if row["control"] == "SA05":
            assert float(row["delta_ce"]) == pytest.approx(-0.03)
        if row["control"] == "CT05" and row["schedule"] == "repeat":
            assert float(row["repeat_minus_broad"]) == pytest.approx(0.03)
    for row in summary:
        assert float(row["mean_gap"]) == pytest.approx(0.1)
        if row["control"] == "CT05" and row["schedule"] == "broad":
            assert float(row["delta_event"]) == pytest.approx(0.06)
            assert float(row["delta_within"]) == pytest.approx(0)
    assert {r["control"] for r in schedules} == {"CE", "SA05", "CT05"}
    assert all(
        float(r["repeat_minus_broad"]) == pytest.approx(0.03)
        for r in schedules
        if r["control"] == "CT05"
    )
    selected = [r for r in bins if r["arm"] == "F2" and r["schedule"] == "repeat"]
    expected = fmean(-0.1 * (i + 1) * (N // 5 + 2000 * i) / N for i in range(4))
    for row in selected:
        if row["part"] == "tail":
            assert float(row["delta_ce"]) == pytest.approx(-0.25)
            assert float(row["contribution_ce"]) == pytest.approx(expected)
            assert float(row["contribution_ce"]) != pytest.approx(-0.25 * float(row["mean_n"]) / N)
        if row["part"] == "entry":
            assert row["additive"] == "False" and float(row["mean_n"]) == 1
            assert float(row["contribution_ce"]) == pytest.approx(-0.25 / N)
    previous = {f: f.read_bytes() for f in out.glob("*.csv")}
    report.summarize(raw, out, complete=True)
    assert all(p.read_bytes() == blob for p, blob in previous.items())


def test_schedule_difference_only_uses_the_intersection_of_seeds(tmp_path):
    for schedule, ids in (("broad", SEEDS[:2]), ("repeat", SEEDS[1:3])):
        for seed, arm in itertools.product(ids, ("CE", "F2")):
            _trial(tmp_path, schedule, arm, seed)
    out = tmp_path / "tables"
    report.summarize(tmp_path, out)
    rows = _read(out, "schedules")
    assert len(rows) == 6 and all(row["seeds"] == "967" for row in rows)
    for r in rows:
        if r["arm"] == "F2":
            assert float(r["repeat_minus_broad"]) == pytest.approx(-0.2 * 2000 / N)
            assert r["sd_repeat_minus_broad"] == ""
    with pytest.raises(ValueError, match="88 trials"):
        report.summarize(tmp_path, out, complete=True)


@pytest.mark.parametrize(
    "field,value",
    [
        ("key", "0" * 64),
        ("design.protocol", 0),
        ("env.gpu", "other"),
        ("env.source", "a" * 64),
        ("plan.rho", 0.2),
        ("plan.order", "1" * 64),
        ("plan.tail", "f" * 64),
        ("plan.quarter", 0),
        ("plan.unique_windows", 18416),
        ("scores.1151.within", 0),
        ("scores.2302.inv2_ce", 1),
        ("scores.2302.bins.head.n", 1),
        ("scores.1151.bins.entry.event", 0),
        ("scores.4604.confidence", 2),
        ("scores.4604.p_tail", float("nan")),
        ("scores.1151.bins.entry.n", 2),
        ("scores.2302", None),
    ],
)
def test_invalid_records_and_different_plans_fail_before_writing(tmp_path, field, value):
    _trial(tmp_path)
    path = _trial(tmp_path, arm="M1")
    obj = trial = json.loads(path.read_bytes())
    *keys, last = field.split(".")
    for key in keys:
        obj = obj[key]
    obj[last] = value
    path.write_text(json.dumps(trial))
    with pytest.raises(ValueError):
        report.summarize(tmp_path, tmp_path / "tables")
    assert not (tmp_path / "tables").exists()


def test_thresholds_and_f2_diagnostic(tmp_path):
    s = json.loads(_trial(tmp_path, arm="F2").read_bytes())["scores"]["4604"]
    s["within"] += 5e-7
    report._score(s, "F2")
    s["ce"] += 1e-8
    with pytest.raises(ValueError, match="reconstruct"):
        report._score(s, "F2")
    s["inv2_ce"] = None
    with pytest.raises(ValueError, match="INV2"):
        report._score(s, "F2")


def test_missing_baseline_and_conflicting_duplicate(tmp_path):
    _trial(tmp_path, arm="M1")
    with pytest.raises(ValueError, match="paired CE"):
        report.summarize(tmp_path, tmp_path / "tables")
    _trial(tmp_path)
    copy = _trial(tmp_path / "copy")
    item = json.loads(copy.read_bytes())
    item["scores"]["4604"]["confidence"] = 0.25
    copy.write_text(json.dumps(item))
    with pytest.raises(ValueError, match="Conflicting"):
        report.summarize(tmp_path, tmp_path / "tables")
