"""Offline protocol 3 audit using synthetic score records, no training stack."""

import csv
import hashlib
import json

import pytest

from scripts import summarize_mile_temperature as report


def _trial(
    root,
    arm="CE",
    *,
    corpus=report.PLAY,
    seed=17,
    train=None,
    source=report.SOURCE,
    folder="",
    **changes,
):
    start, held = report.SPLITS[corpus]
    cut = held // 4
    design = dict(
        protocol=3,
        model="ByteLM-v1",
        optimizer="AdamW-fused-0.01",
        precision="bf16",
        shape=[16, 128, 128, 256],
        engine="dense",
        impl="dense-autograd",
        lr=0.001,
        corpus=corpus,
        train_bytes=train or start,
        steps=14080,
        arm=arm,
        seed=seed,
        calibration_bytes=cut,
        validation_start=start,
    )
    design.update(changes)
    key = hashlib.sha256(
        json.dumps(design, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    scores = {}
    for step in ("7040", "14080"):
        n, n_eval = held - 1, held - cut - 1
        base = (2 if step == "7040" else 1.5) + seed / 1000
        diff = (0.125 if seed == 17 else -0.25) if arm != "CE" else 0
        bins = [[n, base + diff, 1], [0, None, None], [0, None, None]]
        t = dict(
            beta=0.5 if seed == 17 else 2,
            n_cal=cut - 1,
            n_eval=n_eval,
            nll_cal_raw=1.5,
            nll_cal_scaled=1.25,
            ce_raw=base + 2 * diff,
            ce_scaled=base - 0.1 - diff,
            accuracy=(n_eval // 2) / n_eval,
            confidence_raw=0.55 + diff / 10,
            confidence_scaled=0.48 if seed == 17 else 0.6,
            brier_raw=0.5 + diff,
            brier_scaled=0.5 - diff,
        )
        scores[step] = dict(
            n=n,
            ce=base + diff,
            entropy=1,
            accuracy=(n // 2) / n,
            confidence=0.65,
            frequency=bins,
            context=bins,
            ess_fraction=1,
            squared_logit_grad_ratio=1,
            temperature=t,
        )
    env = dict(source=source, torch="2", cuda="13", gpu="mock")
    path = root / folder / (key + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(design=design, key=key, scores=scores, env=env)))
    return path


def _read(out, name):
    with (out / f"temperature_{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_arm_minus_corresponding_ce_and_exact_rebuild(tmp_path):
    out = tmp_path / "tables"
    for arm in ("F2", "CE"):
        for seed in (17, 53):
            _trial(tmp_path, arm, seed=seed, folder=arm)
    report.summarize(tmp_path, out)
    rows = _read(out, "seeds")
    assert len(rows) == 8
    for row in rows:
        raw = tmp_path / row["path"]
        assert row["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
        ce = next(x for x in rows if x["seed"] == row["seed"] and x["arm"] == "CE")
        assert row["key"] == raw.stem and row["ce_key"] == ce["key"]
        assert int(row["n_cal"]) + int(row["n_eval"]) == int(row["n"]) - 1
        assert float(row["gap_raw"]) == pytest.approx(
            float(row["confidence_raw"]) - float(row["accuracy"])
        )
    results = [r for r in _read(out, "summary") if r["arm"] == "F2"]
    assert len(results) == 2
    for row in results:
        assert row["seeds"] == "17 53" and row["n_seeds"] == "2"
        assert row["beta_low"] == row["beta_high"] == "1"
        assert row["wins_ce"] == row["wins_ce_raw"] == row["wins_ce_scaled"] == "1"
        assert float(row["delta_ce"]) == pytest.approx(-0.0625)
        assert float(row["delta_ce_raw"]) == pytest.approx(-0.125)
        assert float(row["delta_ce_scaled"]) == pytest.approx(0.0625)
        assert float(row["delta_brier_scaled"]) == pytest.approx(0.0625)
        assert float(row["delta_gap_raw"]) == pytest.approx(-0.00625)
    previous = {p: p.read_bytes() for p in out.glob("*.csv")}
    report.summarize(tmp_path, out)
    assert all(p.read_bytes() == blob for p, blob in previous.items())


def test_complete_requires_exact_grid_including_seeds_and_prefixes(tmp_path, capsys):
    for corpus, train in report.SETTINGS:
        for seed in (17, 53, 91):
            for arm in "CE M1 F2 R2 OR05 ORN05 OH05 OB05".split():
                last = _trial(tmp_path, arm, corpus=corpus, seed=seed, train=train)
    out = tmp_path / "complete"
    report.summarize(tmp_path, out, complete=True)
    assert "72 trials, 3 settings, 8 arms, 3 seeds, 2 checkpoints" in capsys.readouterr().out
    assert len(_read(out, "seeds")) == 144 and len(_read(out, "summary")) == 48
    last.unlink()
    _trial(tmp_path, arm, corpus=corpus, seed=92, train=train)
    with pytest.raises(ValueError, match="missing 2, unexpected 2"):
        report.summarize(tmp_path, tmp_path / "bad", complete=True)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 53},
        {"source": "f" * 64},
        {"lr": 0.003},
        {"corpus": report.STORY},
        {"train": 10000},
        {"protocol": 1},
        {"arm": "M16"},
        {"validation_start": 3},
        {"calibration_bytes": 17},
    ],
)
def test_reject_incompatible_matches(tmp_path, change):
    _trial(tmp_path)
    _trial(tmp_path, **{"arm": "R2", **change})
    with pytest.raises(ValueError):
        report.summarize(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("beta", 0.49),
        ("beta", 2.01),
        ("beta", True),
        ("beta", 1.0),
        ("nll_cal_scaled", 1.51),
        ("ce_raw", float("nan")),
        ("n_eval", 83655),
        ("n_cal", 27885),
        ("brier_scaled", 2.1),
        ("accuracy", 0.123456),
        ("confidence_scaled", 0.58),
        ("confidence_raw", -1),
    ],
)
def test_invalid_calibration_data_never_reach_tables(tmp_path, field, value):
    path = _trial(tmp_path)
    trial = json.loads(path.read_bytes())
    trial["scores"]["7040"]["temperature"][field] = value
    path.write_text(json.dumps(trial))
    with pytest.raises(ValueError):
        report.summarize(tmp_path, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_duplicate_physical_or_json_records_and_bad_keys_are_rejected(tmp_path):
    path = _trial(tmp_path)
    blob = path.read_bytes()
    duplicate = _trial(tmp_path, folder="copy")
    with pytest.raises(ValueError, match="Duplicate trial"):
        report.summarize(tmp_path, tmp_path / "out")
    duplicate.unlink()
    path.write_bytes(blob.replace(b'"beta":', b'"beta": 0.5, "beta":', 1))
    with pytest.raises(ValueError, match="Duplicate JSON field"):
        report.summarize(tmp_path, tmp_path / "out")
    trial = json.loads(blob)
    trial["design"]["seed"] = 53
    path.write_text(json.dumps(trial))
    with pytest.raises(ValueError, match="design key"):
        report.summarize(tmp_path, tmp_path / "out")


@pytest.mark.parametrize("wrong_source", [True, False])
def test_complete_rejects_different_source_or_missing_early_checkpoint(tmp_path, wrong_source):
    path = _trial(tmp_path, source="a" * 64 if wrong_source else report.SOURCE)
    if not wrong_source:
        trial = json.loads(path.read_bytes())
        del trial["scores"]["7040"]
        path.write_text(json.dumps(trial))
    with pytest.raises(ValueError, match="frozen source"):
        report.summarize(tmp_path, tmp_path / "out", complete=True)
