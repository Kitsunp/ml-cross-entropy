"""Run matched blocks in two isolated checkouts. No concurrent GPU work.

Example from the candidate root (the baseline must also be a trusted checkout)
    python benchmark/compare_mile_population.py ../baseline --output paired.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path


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
    cases = ["ce", "mile_mu", "group", "group8", "patch", "reference", "train"]
    parser.add_argument("--cases", nargs="+", choices=cases, default=cases)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2 or min(args.steps, args.warmup) < 1:
        parser.error("Use an even number of pairs and positive step counts.")
    if not 0.0 <= args.ess <= 1.0:
        parser.error("Use an ESS fraction in [0, 1].")
    source = Path(__file__).resolve()
    roots = {"base": args.baseline.resolve(), "candidate": source.parents[1]}
    if roots["base"] == roots["candidate"] and args.ess == 0:
        parser.error("Provide distinct checkout roots, or use --ess for an ablation.")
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
        for case in args.cases:
            rows = []
            for i in range(args.pairs):
                order = list(roots) if i % 2 == 0 else list(reversed(roots))
                row = {"first": order[0]}
                for key in order:
                    cmd = dict(
                        case=case,
                        warmup=args.warmup,
                        steps=args.steps,
                        ess=args.ess if key == "candidate" else 0.0,
                    )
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
