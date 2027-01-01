"""Verify and summarize the frozen WikiText BPE transfer experiment (protocol 2).

    python scripts/summarize_mile_subwords.py RAW --out TABLES --complete

subword_seeds.csv contains every arm minus its matched CE trajectory at the same
step. subword_summary.csv aggregates the paired seeds separately at each step.
Descriptive 95% bootstrap limits use nearest-rank percentiles over all ordered
resamples of the seed differences. The six checkpoints share trajectories.
Neither tokens nor checkpoints are independent replicates. Training profiles
exclude steps 1-128 and evaluation. They are observational, without AB/BA timing.
subword_bins.csv uses training frequency mass for both target and previous ID.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

if __package__:
    from . import summarize_mile_study as registry
else:
    import summarize_mile_study as registry

# ea66794 hashes mile_subwords.py, mile_variants.py and the package Python files.
SOURCE = "c4303cb2e96e2223cf7bcec5dd4626e9cd18e90b6eb66311013faaaaf13443b5"
MANIFEST = Path(__file__).resolve().parents[1] / "benchmark-results/mile-long/wikitext-bpe.json"
MANIFEST_KEY = "b8c5276c59317d2f7e691cc69c3e7965e2dfb70c351aa0b9198c9253e096c570"
ARMS = ("CE", "M1", "F2", "R2")
SEEDS = (487, 541, 607, 661, 719, 787)
STEPS = (880, 3520, 7040, 14080, 21120, 28160)
TOKENS = 4 * 256
METRICS = ("ce", "entropy", "accuracy", "confidence", "gap", "brier", "ece10", "ess_fraction")
PROFILE = (
    "start",
    "end",
    "seconds",
    "peak_allocated_bytes",
    "tokens_per_second",
    "last_training_loss",
)


def _design():
    meta = json.loads(MANIFEST.read_bytes(), object_pairs_hook=registry._unique)
    if registry._key(meta) != MANIFEST_KEY:
        raise ValueError("WikiText BPE manifest differs from the frozen experiment")
    corpus = registry._key({k: meta[k]["sha256"] for k in ("train", "valid", "tokenizer")})
    fixed = dict(
        protocol=2,
        corpus=corpus,
        train_bytes=meta["train"]["text_bytes"],
        train_subwords=meta["train"]["tokens"],
        engine="cce",
        impl="cce_kahan_full_c",
        shape=[4, 256, 256, meta["vocab"]],
        steps=STEPS[-1],
        lr=0.0006,
        optimizer="AdamW-fused-0.1-warmup440-cosine10pct",
        model="SubwordLM-v1",
        precision="bf16",
        context_binning="previous frequency mass 80/95",
    )
    return fixed, meta["valid"]["tokens"] - 1


def _profile(p, start, end):
    if set(p) != set(PROFILE):
        raise ValueError("Unexpected training profile fields")
    if any(type(p[k]) is not int for k in ("start", "end", "peak_allocated_bytes")) or (
        p["start"] != start or p["end"] != end or p["peak_allocated_bytes"] < 1
    ):
        raise ValueError("Invalid profile window or memory peak")
    if not all(
        registry._number(p[k]) for k in ("seconds", "tokens_per_second", "last_training_loss")
    ):
        raise ValueError("Invalid training profile")
    if not math.isclose(
        p["seconds"] * p["tokens_per_second"], (end - start + 1) * TOKENS, rel_tol=1e-10
    ):
        raise ValueError("Throughput does not match the profiled updates")


def _check_metrics(s, n, arm):
    # registry._read already checked the global CE and its two bin decompositions.
    if s["n"] != n or abs(s["accuracy"] * n - round(s["accuracy"] * n)) > 1e-7:
        raise ValueError("Invalid number of validation targets or hits")
    if (
        not registry._number(s["ece10"], 1)
        or not registry._number(s["brier"], 2 + 1e-6)
        or s["ece10"] + 1e-10 < abs(s["confidence"] - s["accuracy"])
    ):
        raise ValueError("Inconsistent ECE or Brier score")
    ratio = s["squared_logit_grad_ratio"]
    if (ratio is None) != (s["brier"] == 0):
        raise ValueError("Missing or undefined gradient ratio")
    if arm == "CE" and (s["ess_fraction"] != 1 or ratio not in (1, None)):
        raise ValueError("CE control requires unit weights")
    for name in ("frequency", "context"):
        mass = math.fsum(count * w for count, _, w in s[name] if count)
        if not math.isclose(mass / n, 1.0, abs_tol=1e-6):
            raise ValueError(f"Inconsistent {name} weight mass")
    # The previous-ID population replaces only the last token with the first.
    if sum(abs(a[0] - b[0]) for a, b in zip(s["frequency"], s["context"])) > 2:
        raise ValueError("Inconsistent target and previous-ID bins")
    return tuple(b[0] for name in ("frequency", "context") for b in s[name])


def _load(root, complete):
    fixed, n = _design()
    trials, populations, runtime = {}, set(), set()
    for path in sorted(root.rglob("*.json")):
        try:
            row, _, sha = registry._read(path)
            d, env = row["design"], row["env"]
            arm, seed = d["arm"], d["seed"]
            if (
                arm not in ARMS
                or seed not in SEEDS
                or row["key"] != registry._key(dict(fixed, arm=arm, seed=seed))
            ):
                raise ValueError("Unexpected protocol 2 design, seed or arm")
            if env["source"] != SOURCE or not all(
                isinstance(env[k], str) and env[k] for k in ("torch", "cuda", "gpu", "numpy")
            ):
                raise ValueError("Unexpected subword source or missing runtime")
            runtime.add(registry._key(env))
            if len(runtime) != 1:
                raise ValueError("Runtime changed between trials")
            item = trials.get((arm, seed))
            if item:
                if sha != item["sha256"]:
                    raise ValueError("Conflicting copies of a trial")
                item["copies"] += 1
                continue
            endpoints = set(map(str, STEPS))
            if set(row["scores"]) != endpoints or set(row["training"]) != endpoints:
                raise ValueError("Expected six score and training checkpoints")
            start = 129
            for step in STEPS:
                populations.add(_check_metrics(row["scores"][str(step)], n, arm))
                if len(populations) != 1:
                    raise ValueError("Validation bins changed between observations")
                _profile(row["training"][str(step)], start, step)
                start = step + 1
            trials[arm, seed] = dict(
                raw=row, path=path.relative_to(root).as_posix(), sha256=sha, copies=1
            )
        except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    if not trials:
        raise ValueError("No protocol 2 records")
    missing = set(itertools.product(ARMS, SEEDS)) - trials.keys()
    if complete and missing:
        raise ValueError(f"Expected 4 arms x 6 seeds. Missing {sorted(missing)}")
    for arm, seed in trials:
        if ("CE", seed) not in trials:
            raise ValueError(f"Missing paired CE for {arm}, seed {seed}")
    return trials


def _interval(values):
    n = len(values)
    if n < 2:
        return None, None
    means = sorted(math.fsum(sample) / n for sample in itertools.product(values, repeat=n))
    return tuple(means[math.ceil(p * len(means)) - 1] for p in (0.025, 0.975))


def _metrics(score):
    return dict(score, gap=score["confidence"] - score["accuracy"])


def _tables(trials):
    seeds, summary, bins = [], [], []
    groups = defaultdict(list)
    for (arm, seed), item in sorted(trials.items()):
        raw, ce = item["raw"], trials["CE", seed]["raw"]
        for step in STEPS:
            s, ref = (_metrics(r["scores"][str(step)]) for r in (raw, ce))
            row = dict(
                arm=arm,
                seed=seed,
                step=step,
                train_targets=step * TOKENS,
                n=s["n"],
                key=raw["key"],
                ce_key=ce["key"],
                path=item["path"],
                sha256=item["sha256"],
                copies=item["copies"],
                source=SOURCE,
                corpus=raw["design"]["corpus"],
                **{k: raw["training"][str(step)][k] for k in PROFILE},
            )
            for k in METRICS:
                row[k], row["delta_" + k] = s[k], s[k] - ref[k]
            row["squared_logit_grad_ratio"] = s["squared_logit_grad_ratio"]
            seeds.append(row)
            groups[step, arm].append((row, s, ref))
    for (step, arm), pairs in sorted(groups.items()):
        points = [p[0] for p in pairs]
        changes = [p["delta_ce"] for p in points]
        is_ref = arm == "CE"
        lo, hi = _interval(changes) if not is_ref else (None, None)
        common = dict(
            arm=arm,
            step=step,
            endpoint="primary" if step == STEPS[-1] else "intermediate",
            seeds=" ".join(str(p["seed"]) for p in points),
            n_seeds=len(points),
        )
        row = dict(
            **common,
            n=points[0]["n"],
            paired_ce=fmean(p[2]["ce"] for p in pairs),
            wins=sum(x < 0 for x in changes),
            ties=sum(x == 0 for x in changes),
            uncertainty="reference"
            if is_ref
            else "one seed"
            if lo is None
            else "descriptive paired-seed percentile bootstrap 95%",
            delta_ce_low=lo,
            delta_ce_high=hi,
            sd_delta_ce=stdev(changes) if len(changes) > 1 else None,
            peak_allocated_bytes=max(p["peak_allocated_bytes"] for p in points),
        )
        for k in METRICS:
            row[f"mean_{k}"] = fmean(p[k] for p in points)
            row[f"delta_{k}"] = fmean(p["delta_" + k] for p in points)
        ratios = [p["squared_logit_grad_ratio"] for p in points]
        row["mean_squared_logit_grad_ratio"] = fmean(ratios) if None not in ratios else None
        summary.append(row)
        for group in ("frequency", "context"):
            for i, label in enumerate(("0-80", "80-95", "95-100")):
                count = pairs[0][1][group][i][0]
                values = [p[1][group][i] for p in pairs]
                bins.append(
                    dict(
                        **common,
                        by="target" if group == "frequency" else "previous",
                        training_mass_pct=label,
                        n=count,
                        mean_ce=fmean(v[1] for v in values) if count else None,
                        mean_weight=fmean(v[2] for v in values) if count else None,
                        delta_ce=fmean(s[group][i][1] - c[group][i][1] for _, s, c in pairs)
                        if count
                        else None,
                    )
                )
    return seeds, summary, bins


def summarize(root: Path, out: Path, complete: bool = False):
    trials = _load(root, complete)
    tables = _tables(trials)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in zip(("seeds", "summary", "bins"), tables):
        with (out / f"subword_{name}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(
        f"{len(trials)} unique trials, {len({a for a, _ in trials})} arms, "
        f"{len({s for _, s in trials})} seeds, {len(STEPS)} checkpoints, "
        f"{len(tables[0])} observations"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--complete", action="store_true", help="Require all 24 frozen trials")
    args = parser.parse_args()
    try:
        summarize(args.raw, args.out, args.complete)
    except ValueError as exc:
        parser.error(str(exc))
