"""Audit paired protocol 4 scores, with all endpoints and no model selection.

    python scripts/summarize_mile_partition.py RAW --out TABLES --complete

partition_seeds.csv preserves the seed, sampling plan and both trial keys.
partition_summary.csv compares each rule with CE plus RA05-SA05 and PT05-CT05.
partition_bins.csv separates conditional changes from contributions to the full
mean. Only head and tail add. Entry can overlap either. partition_schedules.csv
subtracts the broad paired delta from the repeated-quarter delta within a seed.
The partition may change across seeds and schedules. All intervals describe
variation over seeds on this development text, separately at each checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

if __package__:
    from .summarize_mile_study import _key, _number, _unique
    from .summarize_mile_subwords import _interval
else:
    from summarize_mile_study import _key, _number, _unique
    from summarize_mile_subwords import _interval

SOURCE = "58d01d78ffb6d1b8540150478eab7fa7138c21dc9fdb2356e0437da5caf9e0a4"
ARMS = "CE M1 F2 CT05 PT05 ET05 CW05 RA05 SA05 MG1 MGN05".split()
EXTRA = {"RA05": "SA05", "PT05": "CT05"}
SEEDS = (911, 967, 1009, 1087)
STEPS = (1151, 2302, 4604)
SCHEDULES = ("broad", "repeat")
PARTS = ("head", "tail", "entry")
LOSSES = ("ce", "event", "within")
METRICS = (*LOSSES, "accuracy", "confidence", "gap", "p_tail", "tail_gap")
N = (1 << 20) - 1
DESIGN = dict(
    protocol=4,
    corpus="cbb5fd6e62dbcc02229fbe206b6dce49936f3ed32dd4c46762cf41b1fa59b802",
    train_bytes=9 << 20,
    engine="dense",
    impl="dense-autograd",
    shape=[16, 128, 128, 256],
    steps=4604,
    lr=0.001,
    optimizer="AdamW-fused-0.01",
    model="ByteLM-v1",
    precision="bf16",
)


def _score(s, arm):
    bins = s["bins"]
    if s["n"] != N or set(bins) != set(PARTS):
        raise ValueError("Unexpected validation population")
    for part in (s, *bins.values()):
        if type(part["n"]) is not int or not 1 <= part["n"] <= N:
            raise ValueError("Invalid target count")
        if (
            not all(_number(part[k]) for k in LOSSES)
            or abs(part["ce"] - part["event"] - part["within"]) > 1e-6
        ):
            raise ValueError("CE must equal the event and within-group components")
    if not all(_number(s[k], 1) for k in ("confidence", "accuracy", "p_tail")):
        raise ValueError("Invalid probability or accuracy")
    if not (_number(s["inv2_ce"]) if arm == "F2" else s["inv2_ce"] is None):
        raise ValueError("INV2 belongs only to the F2 diagnostic")
    head, tail = bins["head"], bins["tail"]
    if head["n"] + tail["n"] != N or any(
        abs((head["n"] * head[k] + tail["n"] * tail[k]) / N - s[k]) > (1e-9 if k == "ce" else 1e-6)
        for k in LOSSES
    ):
        raise ValueError("Head and tail must reconstruct full CE and its components")
    return tuple(bins[k]["n"] for k in PARTS)


def _load(root, complete):
    trials, plans, populations, runtimes = {}, {}, {}, set()
    for path in sorted(root.rglob("*.json")):
        try:
            raw = path.read_bytes()
            r = json.loads(raw, object_pairs_hook=_unique)
            d, env, plan = r["design"], r["env"], r["plan"]
            schedule, arm, seed = d["schedule"], d["arm"], d["seed"]
            slot = schedule, arm, seed
            if (
                schedule not in SCHEDULES
                or arm not in ARMS
                or type(seed) is not int
                or seed not in SEEDS
            ):
                raise ValueError("Unknown schedule, rule or seed")
            expected = _key(dict(DESIGN, schedule=schedule, arm=arm, seed=seed))
            if any(k != expected for k in (r["key"], path.stem, _key(d))):
                raise ValueError("Unexpected protocol 4 trial key or design")
            if not all(
                re.fullmatch("[0-9a-f]{64}", v)
                for v in (env["source"], plan["order"], plan["tail"])
            ):
                raise ValueError("Expected source, order and tail SHA-256 digests")
            runtimes.add(_key(env))
            if (
                env["source"] != SOURCE
                or len(runtimes) > 1
                or not all(isinstance(env[k], str) and env[k] for k in ("torch", "cuda", "gpu"))
            ):
                raise ValueError("Different source or runtime")
            windows, quarter = (73664, -1) if schedule == "broad" else (18416, SEEDS.index(seed))
            if (
                set(plan) != {"order", "tail", "rho", "unique_windows", "quarter"}
                or not _number(plan["rho"], 1)
                or type(plan["quarter"]) is not int
                or type(plan["unique_windows"]) is not int
                or (plan["unique_windows"], plan["quarter"]) != (windows, quarter)
            ):
                raise ValueError("Invalid sampling plan")
            if plans.setdefault((schedule, seed), plan) != plan:
                raise ValueError("Sampling plan differs across arms")
            if set(r["scores"]) != set(map(str, STEPS)):
                raise ValueError("Expected all three checkpoints")
            for s in r["scores"].values():
                counts = _score(s, arm)
                if populations.setdefault(plan["tail"], counts) != counts:
                    raise ValueError("Validation counts changed for a fixed partition")
            r["sha256"] = hashlib.sha256(raw).hexdigest()
            if trials.setdefault(slot, r)["sha256"] != r["sha256"]:
                raise ValueError("Conflicting copies of a trial")
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not trials:
        raise ValueError("No protocol 4 trials")
    missing = set(itertools.product(SCHEDULES, ARMS, SEEDS)) - trials.keys()
    if complete and missing:
        raise ValueError(f"Expected 88 trials, missing {sorted(missing)}")
    return trials


def _metrics(s):
    share = s["bins"]["tail"]["n"] / N
    return dict(
        s, gap=s["confidence"] - s["accuracy"], tail_share=share, tail_gap=s["p_tail"] - share
    )


def _observation(r, c, step):
    d = r["design"]
    s, ref = (_metrics(t["scores"][str(step)]) for t in (r, c))
    row = dict(
        schedule=d["schedule"],
        step=step,
        arm=d["arm"],
        control=c["design"]["arm"],
        seed=d["seed"],
        key=r["key"],
        control_key=c["key"],
        sha256=r["sha256"],
        source=r["env"]["source"],
        **r["plan"],
        n=N,
        control_ce=ref["ce"],
        tail_share=s["tail_share"],
        inv2_ce=s["inv2_ce"],
        inv2_minus_ce=s["inv2_ce"] - ref["ce"] if s["inv2_ce"] is not None else None,
    )
    for k in METRICS:
        row[k], row["delta_" + k] = s[k], s[k] - ref[k]
    for name in PARTS:
        a, b = s["bins"][name], ref["bins"][name]
        row[name + "_n"] = a["n"]
        for k in LOSSES:
            delta = a[k] - b[k]
            row[name + "_" + k] = a[k]
            row[name + "_delta_" + k] = delta
            row[name + "_contribution_" + k] = delta * a["n"] / N
    return row


def _effects(values, metric="delta_ce"):
    lo, hi = _interval(values)
    return dict(
        wins=sum(x < 0 for x in values),
        ties=sum(x == 0 for x in values),
        **{
            "sd_" + metric: stdev(values) if len(values) > 1 else None,
            metric + "_low": lo,
            metric + "_high": hi,
        },
        uncertainty="descriptive paired-seed percentile bootstrap 95%"
        if lo is not None
        else "one seed",
    )


def _tables(trials):
    seeds, summary, bins, schedules = [], [], [], []
    groups, matched = defaultdict(list), defaultdict(dict)
    for (schedule, arm, seed), r in sorted(trials.items()):
        if (schedule, "CE", seed) not in trials:
            raise ValueError(f"Missing paired CE for {r['key']}")
        controls = ["CE"]
        if arm in EXTRA and (schedule, EXTRA[arm], seed) in trials:
            controls.append(EXTRA[arm])
        for control, step in itertools.product(controls, STEPS):
            row = _observation(r, trials[schedule, control, seed], step)
            seeds.append(row)
            groups[schedule, step, arm, control].append(row)
            matched[step, arm, control][schedule, seed] = row["delta_ce"]
    for r in seeds:
        values = matched[r["step"], r["arm"], r["control"]]
        i = r["seed"]
        r["repeat_minus_broad"] = (
            r["delta_ce"] - values["broad", i]
            if r["schedule"] == "repeat" and ("broad", i) in values
            else None
        )
    for (schedule, step, arm, control), rows in sorted(groups.items()):
        common = dict(
            schedule=schedule,
            step=step,
            endpoint="primary" if step == STEPS[-1] else "intermediate",
            arm=arm,
            control=control,
            seeds=" ".join(str(r["seed"]) for r in rows),
            n_seeds=len(rows),
        )
        result = dict(**common, **_effects([r["delta_ce"] for r in rows]))
        for k in (*METRICS, "control_ce", "tail_share", "inv2_ce", "inv2_minus_ce"):
            result["mean_" + k] = fmean(r[k] for r in rows) if rows[0][k] is not None else None
        for k in METRICS:
            result["delta_" + k] = fmean(r["delta_" + k] for r in rows)
        for part in PARTS:
            counts = [r[part + "_n"] for r in rows]
            group = dict(
                **common,
                part=part,
                additive=part != "entry",
                mean_n=fmean(counts),
                **_effects([r[part + "_delta_ce"] for r in rows]),
            )
            for k in LOSSES:
                group["mean_" + k] = fmean(r[part + "_" + k] for r in rows)
                group["delta_" + k] = fmean(r[part + "_delta_" + k] for r in rows)
                group["contribution_" + k] = fmean(r[part + "_contribution_" + k] for r in rows)
            if part != "entry":
                result[part + "_contribution"] = group["contribution_ce"]
            bins.append(group)
        summary.append(result)
    for (step, arm, control), by_seed in sorted(matched.items()):
        ids = [s for s in SEEDS if all((k, s) in by_seed for k in SCHEDULES)]
        if ids:
            diff = [by_seed["repeat", s] - by_seed["broad", s] for s in ids]
            schedules.append(
                dict(
                    step=step,
                    arm=arm,
                    control=control,
                    seeds=" ".join(map(str, ids)),
                    n_seeds=len(ids),
                    delta_broad=fmean(by_seed["broad", s] for s in ids),
                    delta_repeat=fmean(by_seed["repeat", s] for s in ids),
                    repeat_minus_broad=fmean(diff),
                    **_effects(diff, "repeat_minus_broad"),
                )
            )
    return dict(seeds=seeds, summary=summary, bins=bins, schedules=schedules)


def summarize(root: Path, out: Path, complete: bool = False):
    trials = _load(root, complete)
    tables = _tables(trials)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in tables.items():
        if rows:
            with (out / f"partition_{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    print(f"{len(trials)} unique trials, {len(tables['seeds'])} paired seed observations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--complete", action="store_true", help="Require all 88 frozen trials")
    args = parser.parse_args()
    try:
        summarize(args.raw, args.out, args.complete)
    except ValueError as exc:
        parser.error(str(exc))
