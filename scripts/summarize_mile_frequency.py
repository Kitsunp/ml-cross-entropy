"""Reconstruct frequency contributions from the 48 frozen byte confirmation trials.

    python scripts/summarize_mile_frequency.py RAW --out TABLES

frequency_summary.csv reports differences from the matched CE control. The head
is bin 0. The tail combines bins 1 and 2 before resampling. frequency_bins.csv
reports conditional CE and each bin's contribution to the whole-text delta,
weighted by its actual validation share. Bin labels describe cumulative training
mass before each type. Accuracy and confidence were recorded only for the whole
text. Intervals describe paired seed variation at each checkpoint separately.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
from pathlib import Path
from statistics import fmean, stdev

if __package__:
    from . import summarize_mile_study as registry
    from .summarize_mile_subwords import _interval
else:
    import summarize_mile_study as registry
    from summarize_mile_subwords import _interval

SOURCE = "f83f666092a161f9837496b8d059391a24e93c7d56945bee0154ffdf37f90489"
SEEDS = (109, 163, 227, 281, 347, 419)
STEPS = (220, 880, 1760, 3520, 7040, 10560, 14080)
ARMS = ("CE", "M1", "F2", "R2")
CORPORA = {
    "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed": (
        "shakespeare",
        1_003_854,
        (89394, 16925, 5220),
    ),
    "cbb5fd6e62dbcc02229fbe206b6dce49936f3ed32dd4c46762cf41b1fa59b802": (
        "stories",
        9 << 20,
        (862585, 141080, 44910),
    ),
}
DESIGN = dict(
    protocol=1,
    engine="cce",
    impl="cce_kahan_full_c",
    shape=[16, 128, 128, 256],
    steps=14080,
    lr=0.001,
    optimizer="AdamW-fused-0.01",
    model="ByteLM-v1",
    precision="bf16",
)


def _load(root):
    runs, _, _ = registry._load(root)
    trials, runtimes = {}, set()
    for row in runs.values():
        design, env = row["design"], row["env"]
        corpus, arm, seed = design["corpus"], design["arm"], design["seed"]
        if corpus not in CORPORA or arm not in ARMS or seed not in SEEDS:
            raise ValueError("Unexpected confirmation corpus, arm or seed")
        _, train, counts = CORPORA[corpus]
        expected = dict(DESIGN, corpus=corpus, train_bytes=train, arm=arm, seed=seed)
        if row["key"] != registry._key(expected) or env["source"] != SOURCE:
            raise ValueError("Unexpected confirmation design or source digest")
        runtimes.add(registry._key(env))
        if len(runtimes) > 1 or set(row["scores"]) != set(map(str, STEPS)):
            raise ValueError("Runtime mismatch or incomplete checkpoint sequence")
        for score in row["scores"].values():
            bins = score["frequency"]
            if tuple(b[0] for b in bins) != counts:
                raise ValueError("Unexpected held-out frequency counts")
            mass = math.fsum(count * w for count, _, w in bins)
            hits = score["accuracy"] * score["n"]
            if (
                not math.isclose(mass / score["n"], 1.0, abs_tol=1e-6)
                or abs(hits - round(hits)) > 1e-7
            ):
                raise ValueError("Invalid weight mass or number of correct predictions")
        trials[corpus, arm, seed] = row["scores"]
    missing = set(itertools.product(CORPORA, ARMS, SEEDS)) - trials.keys()
    if missing:
        raise ValueError(f"Missing paired confirmation trials {sorted(missing)}")
    return trials


def _stats(name, values):
    """Sample SD and the same exhaustive paired percentile bootstrap as protocol 2."""
    lo, hi = _interval(values) if min(values) != max(values) else (values[0], values[0])
    return {name: fmean(values), "sd_" + name: stdev(values), name + "_low": lo, name + "_high": hi}


def _contributions(s, ref):
    # Subtract before averaging. Every seed must reconstruct its own observed delta.
    parts = tuple(
        count * (mean - control[1]) / s["n"]
        for (count, mean, _), control in zip(s["frequency"], ref["frequency"])
    )
    if abs(math.fsum(parts) - (s["ce"] - ref["ce"])) > 1e-11:
        raise ValueError("Frequency contributions do not reconstruct the paired CE difference")
    return parts


def _metric(s, key):
    return s["confidence"] - s["accuracy"] if key == "gap" else s[key]


def _tables(trials):
    summary, bins = [], []
    for corpus, step, arm in itertools.product(CORPORA, STEPS, ARMS):
        dataset, train, counts = CORPORA[corpus]
        n, head = sum(counts), counts[0]
        pairs = [
            (trials[corpus, arm, i][str(step)], trials[corpus, "CE", i][str(step)]) for i in SEEDS
        ]
        parts = [_contributions(s, ref) for s, ref in pairs]
        total = [s["ce"] - ref["ce"] for s, ref in pairs]
        tail = [math.fsum(p[1:]) for p in parts]
        common = dict(
            dataset=dataset,
            arm=arm,
            step=step,
            train_bytes=train,
            endpoint="primary" if step == 14080 else "earlier" if step == 7040 else "trajectory",
            seeds=" ".join(map(str, SEEDS)),
            n_seeds=len(SEEDS),
            uncertainty="descriptive paired-seed percentile bootstrap 95%",
            source=SOURCE,
            corpus=corpus,
        )
        row = dict(
            **common,
            n=n,
            mean_ce=fmean(s["ce"] for s, _ in pairs),
            paired_ce=fmean(ref["ce"] for _, ref in pairs),
            wins=sum(v < 0 for v in total),
            ties=sum(v == 0 for v in total),
            **_stats("delta_ce", total),
            head_n=head,
            tail_n=n - head,
            **_stats("head_contribution", [p[0] for p in parts]),
            **_stats("tail_contribution", tail),
        )
        for name, size in (("head", head), ("tail", n - head)):
            cols = (
                name + "_contribution",
                "sd_" + name + "_contribution",
                name + "_contribution_low",
                name + "_contribution_high",
            )
            row.update(
                {col.replace("contribution", "delta_ce"): row[col] * n / size for col in cols}
            )
        row["head_break_even_delta_ce"] = -row["tail_contribution"] * n / head
        for key in ("accuracy", "confidence", "gap"):
            row["mean_" + key] = fmean(_metric(s, key) for s, _ in pairs)
            row.update(
                _stats("delta_" + key, [_metric(s, key) - _metric(ref, key) for s, ref in pairs])
            )
        summary.append(row)
        for i, label in enumerate(("0-80", "80-95", "95-100")):
            share = counts[i] / n
            values = [s["frequency"][i] for s, _ in pairs]
            controls = [ref["frequency"][i][1] for _, ref in pairs]
            delta = [v[1] - c for v, c in zip(values, controls)]
            stats = _stats("delta_ce", delta)
            # The share is fixed across seeds. Positive scaling preserves both quantiles.
            weighted = {k.replace("delta_ce", "contribution"): v * share for k, v in stats.items()}
            bins.append(
                dict(
                    **common,
                    training_mass_pct=label,
                    group="head" if i == 0 else "tail",
                    n=counts[i],
                    share=share,
                    mean_weight=fmean(v[2] for v in values),
                    mean_ce=fmean(v[1] for v in values),
                    paired_ce=fmean(controls),
                    wins=sum(v < 0 for v in delta),
                    **stats,
                    **weighted,
                )
            )
    return summary, bins


def summarize(root: Path, out: Path):
    tables = _tables(_load(root))
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(("summary", "bins"), tables):
        with (out / f"frequency_{name}.csv").open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(
        f"48 trials, {len(SEEDS)} seeds per text, {len(tables[0])} comparisons, {len(tables[1])} bins"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        summarize(args.raw, args.out)
    except ValueError as exc:
        parser.error(str(exc))
