"""Run matched blocks in two isolated checkouts. No concurrent GPU work.

Example from the candidate root (the baseline must also be a trusted checkout)
    python benchmark/compare_mile_population.py ../baseline --output paired.json
    python benchmark/compare_mile_population.py . --base-rule ce --candidate-rule f2 \
        --cases head group --no-mu --output same_checkout.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import statistics
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path


def _study_options(parser, *, paired):
    """Shared CLI. The original cases retain their defaults unless rules are explicit."""
    legacy = ["ce", "mile_mu", "group", "group8", "patch", "reference", "train"]
    rules = ("ce", "m1", "f2", "r2")
    parser.add_argument("--cases", nargs="+", choices=[*legacy, "head"])
    for option in ["--base-rule", "--candidate-rule"] if paired else ["--rule"]:
        parser.add_argument(option, type=str.lower, choices=rules)
    parser.add_argument(
        "--impl",
        choices=("cce", "cce_exact", "cce_kahan_full_c", "cce_kahan_full_e"),
        default="cce_kahan_full_c",
    )
    parser.add_argument(
        "--mu",
        action=argparse.BooleanOptionalAction,
        help="Same mu penalty for every native arm. Explicit rule comparisons default to off.",
    )
    parser.add_argument("--shape", type=int, nargs=4, metavar=("B", "T", "D", "V"))
    parser.add_argument("--valid", type=int, help="Exact valid shifted targets in a head case.")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    if paired and (args.base_rule is None) != (args.candidate_rule is None):
        parser.error("Supply --base-rule and --candidate-rule together.")
    explicit = (args.base_rule if paired else args.rule) is not None
    if explicit and args.ess:
        parser.error("Rule comparisons require --ess 0.")
    if explicit and args.mu is None:
        args.mu = False
    if args.shape or args.valid is not None:
        args.cases = args.cases or ["head", "group"]
        if set(args.cases) - {"head", "group", "ce", "mile_mu"}:
            parser.error("--shape and --valid are for token heads only.")
        b, t, d, v = args.shape or (64, 512, 512, 64402)
        if min(b, t - 1, d, v) < 1 or (
            args.valid is not None and not 1 <= args.valid <= b * (t - 1)
        ):
            parser.error("Use a positive head shape and 1 to B * (T - 1) valid predictions.")
    args.cases = args.cases or (["head", "group", "train"] if explicit else legacy)
    if explicit and set(args.cases) - {"head", "group", "train"}:
        parser.error("Explicit rules use --cases head group train.")
    if "reference" in args.cases and args.mu:
        parser.error("The dense reference has no mu penalty. Select native cases with --mu.")
    return args


def _pair_orders(pairs, seed):
    first = ["base", "candidate"] * (pairs // 2)
    if seed is not None:
        random.Random(seed).shuffle(first)
    return [(key, "candidate" if key == "base" else "base") for key in first]


def _request(args, case, key):
    return dict(
        case=case,
        warmup=args.warmup,
        steps=args.steps,
        ess=args.ess if key == "candidate" else 0.0,
        rule=args.base_rule if key == "base" else args.candidate_rule,
        impl=args.impl,
        mu=args.mu,
        shape=args.shape,
        valid=args.valid,
        seed=args.seed,
    )


def _worker():
    # The harness comes from the candidate. The package comes from cwd and
    # _source() checks this before any measurement is accepted.
    from mile_population import _source, measure, probes, torch

    print(json.dumps(dict(source=_source(), probes=probes())), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        gc.collect()
        torch.cuda.empty_cache()
        row = measure(**request)
        print(json.dumps(row, allow_nan=False), flush=True)


def _read(process):
    line = process.stdout.readline()
    if not line:
        raise RuntimeError("Benchmark worker exited before emitting a result.")
    return json.loads(line)


def _stop(process):
    process.stdin.close()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.terminate()
        process.wait()


def _summary(rows):
    def times(key):
        return [pair[key]["median_ms"] for pair in rows]

    delta = [100 * (b / a - 1) for a, b in zip(times("base"), times("candidate"))]
    return dict(
        base_ms=statistics.median(times("base")),
        candidate_ms=statistics.median(times("candidate")),
        paired_pct=statistics.median(delta),
        paired_range_pct=[min(delta), max(delta)],
        base_extra_B=max(p["base"]["extra_B"] for p in rows),
        candidate_extra_B=max(p["candidate"]["extra_B"] for p in rows),
        max_loss_difference=max(
            abs(pair["base"][key] - pair["candidate"][key])
            for pair in rows
            for key in ("loss_start", "loss_end")
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--ess", type=float, default=0.0, help="Candidate group/group8/train only")
    parser.add_argument("--order-seed", type=int, help="Shuffle the balanced AB/BA order.")
    args = _study_options(parser, paired=True)
    if args.pairs < 2 or args.pairs % 2 or min(args.steps, args.warmup) < 1:
        parser.error("Use an even number of pairs and positive step counts.")
    if not 0.0 <= args.ess <= 1.0:
        parser.error("Use an ESS fraction in [0, 1].")
    source = Path(__file__).resolve()
    roots = {"base": args.baseline.resolve(), "candidate": source.parents[1]}
    ablation = args.base_rule != args.candidate_rule or args.ess > 0
    if roots["base"] == roots["candidate"] and not ablation:
        parser.error("Use distinct checkouts or change the rule or ESS for a same-source ablation.")
    with ExitStack() as stack:
        info, workers, data = {}, {}, {}
        for label, tree in roots.items():
            worker = subprocess.Popen(
                [sys.executable, "-u", str(source), "--worker"],
                cwd=tree,
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                env={
                    **os.environ,
                    "PYTHONPATH": str(tree),
                    "PYTHONDONTWRITEBYTECODE": "1",
                    "CCE_AUTOTUNE": "0",
                    "CCE_FORWARD_REDUCTION": "auto",
                },
            )
            stack.callback(_stop, worker)
            workers[label] = worker
            info[label] = _read(worker)
        fingerprints = {item["source"]["operator_sha256"] for item in info.values()}
        if len(fingerprints) == 1 and not ablation:
            parser.error("Both workers loaded identical operator sources with identical settings.")
        for key, rule in (("base", args.base_rule), ("candidate", args.candidate_rule)):
            if rule in ("f2", "r2") and not info[key]["source"]["residual_api"]:
                parser.error(f"The {key} checkout does not support {rule}.")
        for case in args.cases:
            rows = []
            for order in _pair_orders(args.pairs, args.order_seed):
                row = {"first": order[0]}
                for key in order:
                    cmd = _request(args, case, key)
                    worker = workers[key]
                    worker.stdin.write(json.dumps(cmd) + "\n")
                    worker.stdin.flush()
                    row[key] = _read(worker)
                rows.append(row)
            data[case] = dict(summary=_summary(rows), pairs=rows)
            print(case, data[case]["summary"], flush=True)
        report = dict(
            checkouts=info,
            steps=args.steps,
            warmup=args.warmup,
            pairs=args.pairs,
            ess=args.ess,
            order_seed=args.order_seed,
            same_operator_source=len(fingerprints) == 1,
            base_rule=args.base_rule,
            candidate_rule=args.candidate_rule,
            cases=data,
        )
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        _worker()
    else:
        main()
