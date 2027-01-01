"""Audit protocol 3 and rebuild paired calibration tables with the standard library.

    python scripts/summarize_mile_temperature.py RAW --out TABLES --complete

temperature_seeds.csv contains one observation per arm, seed and checkpoint.
temperature_summary.csv reports means over matched seeds, CE wins and ranges.
ce is the full held-out metric. ce_raw and ce_scaled share the evaluation suffix.
All delta_* columns are arm minus its matched CE control under the same scoring
rule, including fitting CE's own beta. Gaps are mean confidence minus accuracy.
The _global suffix denotes full-segment diagnostics. Accuracy without that
suffix is measured on the evaluation suffix and is invariant to positive beta.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

if __package__:
    from . import summarize_mile_study as registry
else:
    import summarize_mile_study as registry

ARMS = ("CE", "M1", "F2", "R2", "OR05", "ORN05", "OH05", "OB05")
SEEDS = (17, 53, 91)
STEPS = (7040, 14080)
# Dense source digest at ea66794, in the concatenation order of mile_study.py.
SOURCE = "520e13d6b0e01ae577adda3681da7c3483cf9c10c9ef88ad4e33d4c938e6f95d"
PLAY = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
STORY = "cbb5fd6e62dbcc02229fbe206b6dce49936f3ed32dd4c46762cf41b1fa59b802"
SPLITS = {PLAY: (1_003_854, 111_540), STORY: (9 << 20, 1 << 20)}
SETTINGS = {
    (PLAY, 1_003_854): "shakespeare",
    (STORY, 1_003_854): "stories-short",
    (STORY, 9 << 20): "stories-full",
}
DESIGN = dict(
    protocol=3,
    engine="dense",
    impl="dense-autograd",
    model="ByteLM-v1",
    precision="bf16",
    optimizer="AdamW-fused-0.01",
    shape=[16, 128, 128, 256],
)
LOSSES = ("ce", "ce_raw", "ce_scaled")
METRICS = (
    *LOSSES,
    "accuracy_global",
    "confidence_global",
    "gap_global",
    "accuracy",
    "confidence_raw",
    "confidence_scaled",
    "gap_raw",
    "gap_scaled",
    "brier_raw",
    "brier_scaled",
)
FIT = ("beta", "nll_cal_raw", "nll_cal_scaled")
COUNTS = ("n", "n_cal", "n_eval")
LIMITS = dict(
    nll_cal_raw=math.inf,
    nll_cal_scaled=math.inf,
    ce_raw=math.inf,
    ce_scaled=math.inf,
    confidence_raw=1,
    confidence_scaled=1,
    accuracy=1,
    brier_raw=2,
    brier_scaled=2,
)


def _values(d, score):
    t = score["temperature"]
    n, start, cut = score["n"], d["validation_start"], d["calibration_bytes"]
    held = n + 1
    if (
        type(start) is not int
        or type(cut) is not int
        or held < 8
        or not 128 < d["train_bytes"] <= start
        or start != 9 * (start + held) // 10
        or cut != held // 4
        or SPLITS.get(d["corpus"], (start, held)) != (start, held)
    ):
        raise ValueError("Invalid training, validation or calibration split")
    for k, expected in (("n_cal", cut - 1), ("n_eval", held - cut - 1)):
        if type(t[k]) is not int or t[k] != expected:
            raise ValueError(f"Invalid target count {k}")
    if set(t) != {*LIMITS, "beta", "n_cal", "n_eval"}:
        raise ValueError("Unexpected temperature fields")
    for k, high in LIMITS.items():
        if not registry._number(t[k], high):
            raise ValueError(f"Invalid temperature field {k}")
    if not registry._number(t["beta"], 2) or t["beta"] < 0.5:
        raise ValueError("Inverse temperature beta outside [0.5, 2]")
    if t["nll_cal_scaled"] > t["nll_cal_raw"] + 1e-10:
        raise ValueError("Calibration NLL increased on the fitting prefix")
    for hits in (score["accuracy"] * n, t["accuracy"] * t["n_eval"]):
        if abs(hits - round(hits)) > 1e-7:
            raise ValueError("Accuracy incompatible with target count")
    change = t["confidence_scaled"] - t["confidence_raw"]
    if (t["beta"] > 1 and change < -1e-10) or (t["beta"] < 1 and change > 1e-10):
        raise ValueError("Confidence moved against the positive logit scale")
    if t["beta"] == 1 and any(
        abs(t[k + "_raw"] - t[k + "_scaled"]) > 1e-10
        for k in ("ce", "brier", "confidence", "nll_cal")
    ):
        raise ValueError("Identity scaling changed the score")
    result = dict(
        n=n,
        n_cal=t["n_cal"],
        n_eval=t["n_eval"],
        ce=score["ce"],
        accuracy_global=score["accuracy"],
        confidence_global=score["confidence"],
        gap_global=score["confidence"] - score["accuracy"],
    )
    for scale in ("raw", "scaled"):
        result[f"gap_{scale}"] = t[f"confidence_{scale}"] - t["accuracy"]
    result.update({k: t[k] for k in (*FIT, *METRICS) if k not in result})
    return result


def _load(root, complete):
    keys, trials, populations, series = set(), {}, {}, {}
    for path in sorted(root.rglob("*.json")):
        try:
            row, group, sha = registry._read(path)
            d, env, scores = row["design"], row["env"], row["scores"]
            key, source = row["key"], env["source"]
            if key in keys:
                raise ValueError(f"Duplicate trial {key}")
            keys.add(key)
            if (
                set(d) != registry.DESIGN | {"validation_start", "calibration_bytes"}
                or any(d[k] != v for k, v in DESIGN.items())
                or d["arm"] not in ARMS
            ):
                raise ValueError("Expected the protocol 3 dense byte design")
            setting = d["corpus"], d["train_bytes"]
            if complete and (
                source != SOURCE
                or d["lr"] != 0.001
                or d["steps"] != STEPS[-1]
                or sorted(map(int, scores)) != list(STEPS)
            ):
                raise ValueError("Unexpected frozen source, learning rate, budget or checkpoints")
            signature = registry._key([group, source, d["steps"]])
            if series.setdefault(setting, signature) != signature:
                raise ValueError("Different source, runtime or design within one training setting")
            for checkpoint, score in scores.items():
                point = (*setting, int(checkpoint), d["arm"], d["seed"])
                values = _values(d, score)
                counts = tuple(values[k] for k in COUNTS) + tuple(
                    b[0] for name in ("frequency", "context") for b in score[name]
                )
                if populations.setdefault(setting, counts) != counts:
                    raise ValueError("Validation population changed within a setting")
                if point in trials:
                    raise ValueError(f"Duplicate observation {point}")
                trials[point] = dict(
                    **values,
                    source=source,
                    series=signature,
                    key=key,
                    sha256=sha,
                    path=path.relative_to(root).as_posix(),
                )
        except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not trials:
        raise ValueError(f"No protocol 3 trials in {root}")
    if complete:
        expected = {
            (*setting, step, arm, seed)
            for setting in SETTINGS
            for step in STEPS
            for arm in ARMS
            for seed in SEEDS
        }
        if trials.keys() != expected:
            raise ValueError(
                f"Expected {len(SETTINGS)} settings x {len(ARMS)} arms x {len(SEEDS)} seeds "
                f"x {len(STEPS)} checkpoints, missing {len(expected - trials.keys())}, "
                f"unexpected {len(trials.keys() - expected)}"
            )
    return trials


def _tables(trials):
    seeds, summary = [], []
    grouped = defaultdict(list)
    for (corpus, train, step, arm, seed), obs in sorted(trials.items()):
        ce = trials.get((corpus, train, step, "CE", seed))
        if ce is None:
            raise ValueError(f"Missing paired CE for {obs['key']} at step {step}")
        group = corpus, train, step, arm
        row = dict(
            dataset=SETTINGS.get((corpus, train), "other"),
            train_bytes=train,
            step=step,
            arm=arm,
            seed=seed,
            corpus=corpus,
            **obs,
            ce_key=ce["key"],
        )
        row.update({f"delta_{k}": obs[k] - ce[k] for k in METRICS})
        seeds.append(row)
        grouped[group].append(row)
    for pairs in grouped.values():
        first = pairs[0]
        common = ("dataset", "train_bytes", "step", "arm", "corpus", "source", "series", *COUNTS)
        row = {k: first[k] for k in common}
        row.update(
            seeds=" ".join(str(p["seed"]) for p in pairs),
            n_seeds=len(pairs),
            beta_low=sum(p["beta"] == 0.5 for p in pairs),
            beta_high=sum(p["beta"] == 2 for p in pairs),
        )
        for k in (*FIT, *METRICS):
            row[f"mean_{k}"] = fmean(p[k] for p in pairs)
        for k in METRICS:
            delta = [p[f"delta_{k}"] for p in pairs]
            row[f"delta_{k}"] = fmean(delta)
            if k in LOSSES:
                row[f"wins_{k}"] = sum(x < 0 for x in delta)
                row[f"min_delta_{k}"] = min(delta)
                row[f"max_delta_{k}"] = max(delta)
        summary.append(row)
    return seeds, summary


def summarize(root: Path, out: Path, complete: bool = False):
    """Validate the entire input before creating either table."""
    seeds, summary = _tables(_load(root, complete))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("seeds", seeds), ("summary", summary)):
        with (out / f"temperature_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(
        f"{len({r['key'] for r in seeds})} trials, {len({r['series'] for r in seeds})} settings, "
        f"{len({r['arm'] for r in seeds})} arms, {len({r['seed'] for r in seeds})} seeds, "
        f"{len({r['step'] for r in seeds})} checkpoints, {len(seeds)} observations"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--complete", action="store_true", help="Require the frozen 72 trials")
    args = parser.parse_args()
    try:
        summarize(args.raw, args.out, args.complete)
    except ValueError as exc:
        parser.error(str(exc))
