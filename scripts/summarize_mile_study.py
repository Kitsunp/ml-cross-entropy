"""Rebuild a byte LM register from a directory of raw mile_study.py JSON files.

Run python scripts/summarize_mile_study.py RAW --out TABLES. Review source changes
before adding --allow-source-change. Only compare immutable IDs within a protocol.

trials.csv indexes every unique run and hashes the original bytes. checkpoints.csv
counts each policy, step and seed once. final.csv selects the last observed step
of each policy. Negative delta_ce means lower held-out CE than the paired control.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ARMS = set(
    "CE M05 M1 M16 E16 I05 I1 C1 R1 R2 P1 Q1 Q2 S1 F05 F1 F2 D2 L2 R4 H1 A2 CA05 CR05 CU1".split()
)
PROPER = {"PB2", "B01", "B1", "PC1"}
ARMS.update(("OR05", "ORN05", "OH05", "OB05"))
DESIGN = set(
    "protocol corpus train_bytes engine impl shape steps lr optimizer model precision arm seed".split()
)


def _key(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _number(value, high=math.inf):
    return type(value) in (int, float) and math.isfinite(value) and 0 <= value <= high


def _validate_score(s, proper):
    n = s["n"]
    if type(n) is not int or n < 1 or not _number(s["ce"]) or not _number(s["entropy"]):
        raise ValueError("Invalid validation size, CE or entropy")
    if not all(_number(s[k], 1) for k in ("accuracy", "confidence")):
        raise ValueError("Invalid accuracy or confidence")
    ess, ratio = s["ess_fraction"], s["squared_logit_grad_ratio"]
    if not (proper and ess is None) and not (_number(ess, 1 + 1e-6) and ess > 0):
        raise ValueError("Invalid ESS")
    if ratio is not None and not _number(ratio):
        raise ValueError("Invalid gradient statistic")
    for name in ("frequency", "context"):
        bins = s[name]
        if len(bins) != 3 or sum(b[0] for b in bins) != n:
            raise ValueError(f"Incomplete {name} bins")
        for count, ce, w in bins:
            if type(count) is not int or count < 0:
                raise ValueError(f"Invalid {name} count")
            if count and (not _number(ce) or not (_number(w) or (proper and w is None))):
                raise ValueError(f"Invalid {name} statistic")
            if not count and (ce is not None or w is not None):
                raise ValueError(f"Expected null for empty {name} bin")
        total = math.fsum(count * ce for count, ce, _ in bins if count)
        if not math.isclose(total / n, s["ce"], abs_tol=1e-9):
            raise ValueError(f"Inconsistent {name} CE")


def _read(path):
    raw = path.read_bytes()
    row = json.loads(raw, object_pairs_hook=_unique)
    d, env, scores = row["design"], row["env"], row["scores"]
    if row["key"] != _key(d) or path.stem != row["key"]:
        raise ValueError("Invalid design key or filename")
    if not DESIGN <= d.keys() or d["arm"] not in ARMS | PROPER:
        raise ValueError("Incomplete design or unknown arm")
    if d["engine"] not in ("cce", "dense") or type(d["seed"]) is not int:
        raise ValueError("Invalid engine or seed")
    if any(type(k) is not int or k < 1 for k in (d["protocol"], d["steps"], d["train_bytes"])):
        raise ValueError("Invalid protocol, budget or split")
    if not _number(d["lr"]) or not d["lr"] or len(d["shape"]) != 4:
        raise ValueError("Invalid learning rate or shape")
    if not all(re.fullmatch("[0-9a-f]{64}", value) for value in (d["corpus"], env["source"])):
        raise ValueError("Expected SHA-256 corpus and source digests")
    if not all(env[k] for k in ("torch", "cuda", "gpu")) or str(d["steps"]) not in scores:
        raise ValueError("Missing environment or final checkpoint")
    for label, score in scores.items():
        if str(int(label)) != label or not 1 <= int(label) <= d["steps"]:
            raise ValueError(f"Invalid checkpoint {label!r}")
        _validate_score(score, d["arm"] in PROPER)
    # Keep every design and runtime distinction except the explicitly paired dimensions.
    fixed = {k: v for k, v in d.items() if k not in ("steps", "seed", "arm")}
    runtime = {k: v for k, v in env.items() if k != "source"}
    return row, _key([fixed, runtime]), hashlib.sha256(raw).hexdigest()


def _load(root):
    runs, index, points, counts = {}, [], defaultdict(list), {}
    for path in sorted(root.rglob("*.json"), key=lambda p: p.as_posix()):
        try:
            row, series, digest = _read(path)
        except (KeyError, TypeError, ValueError, AttributeError, IndexError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        key, d, scores = row["key"], row["design"], row["scores"]
        if key in runs:
            if row != runs[key]:
                raise ValueError(f"Conflicting copies of trial {key}")
            continue
        runs[key] = row
        # A2 switches halfway through its budget. Its trajectory depends on that budget.
        budget = d["steps"] if d["arm"] == "A2" else 0
        for label, s in scores.items():
            sizes = tuple(b[0] for group in ("frequency", "context") for b in s[group])
            if counts.setdefault(series, sizes) != sizes:
                raise ValueError(f"Inconsistent validation population in {key}")
            ids = points[series, d["arm"], budget, int(label), d["seed"]]
            if ids and runs[ids[0]]["scores"][label] != s:
                raise ValueError(f"Conflicting checkpoint {label} in {key} and {ids[0]}")
            ids.append(key)
        index.append(
            dict(
                series=series,
                protocol=d["protocol"],
                engine=d["engine"],
                impl=d["impl"],
                corpus=d["corpus"],
                arm=d["arm"],
                seed=d["seed"],
                steps=d["steps"],
                checkpoints=" ".join(sorted(scores, key=int)),
                final_ce=scores[str(d["steps"])]["ce"],
                status="complete",
                source=row["env"]["source"],
                key=key,
                path=path.relative_to(root).as_posix(),
                sha256=digest,
            )
        )
    if not runs:
        raise ValueError(f"No trials in {root}")
    return runs, index, points


def _summaries(runs, points, allow_source_change):
    groups = defaultdict(list)
    for (series, arm, budget, step, seed), ids in sorted(points.items()):
        controls = points.get((series, "CE", 0, step, seed))
        if not controls:
            raise ValueError(f"Missing paired CE for {ids[0]} at step {step}")
        # Prefer the shortest matching horizon, then a CE run from the same source.
        trial = min((runs[k] for k in ids), key=lambda r: r["design"]["steps"])
        source = trial["env"]["source"]
        ce = min(
            (runs[k] for k in controls),
            key=lambda r: (
                r["env"]["source"] != source,
                r["design"]["steps"] != trial["design"]["steps"],
                r["design"]["steps"],
            ),
        )
        groups[series, arm, budget, step].append((trial, ce))
    result, final = [], {}
    for (series, arm, budget, step), pairs in groups.items():
        d = pairs[0][0]["design"]
        sources = sorted({row["env"]["source"] for row, _ in pairs})
        controls = sorted({row["env"]["source"] for _, row in pairs})
        mixed = len(set(sources + controls)) > 1
        if mixed and not allow_source_change:
            raise ValueError(
                f"Source change for {arm} at step {step}. Review before --allow-source-change."
            )
        values = [r["scores"][str(step)]["ce"] for r, _ in pairs]
        base = [r["scores"][str(step)]["ce"] for _, r in pairs]
        delta = [x - y for x, y in zip(values, base)]
        row = dict(
            series=series,
            protocol=d["protocol"],
            engine=d["engine"],
            impl=d["impl"],
            arm=arm,
            schedule_steps=budget or "",
            step=step,
            seeds=" ".join(str(r["design"]["seed"]) for r, _ in pairs),
            n_seeds=len(pairs),
            mean_ce=fmean(values),
            paired_ce=fmean(base),
            delta_ce=fmean(delta),
            wins=sum(x < 0 for x in delta),
            ties=sum(x == 0 for x in delta),
            status="reference" if arm == "CE" else "paired",
            mixed_source=int(mixed),
            source=" ".join(sources),
            ce_source=" ".join(controls),
        )
        result.append(row)
        final[series, arm, budget] = row
    return result, list(final.values())


def summarize(root: Path, out: Path, allow_source_change: bool = False):
    """Check the complete archive before writing any table."""
    runs, index, points = _load(root)
    steps, final = _summaries(runs, points, allow_source_change)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("trials", index), ("checkpoints", steps), ("final", final)):
        with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--allow-source-change",
        action="store_true",
        help="Permit and flag paired comparisons across reviewed source revisions.",
    )
    args = parser.parse_args()
    try:
        summarize(args.raw, args.out, args.allow_source_change)
    except ValueError as exc:
        parser.error(str(exc))
