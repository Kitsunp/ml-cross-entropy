"""Paired eager Leviathan forward + backward blocks on one CUDA device.

Run from the candidate checkout with a second trusted local tree.
    python benchmark/compare_leviathan.py ../base --check-only
    python benchmark/compare_leviathan.py ../base --output paired.json --routes default seed

Workers run sequentially. The main clock fences only at block boundaries. Its host
submission time includes waits inside the operator. A separate control fences each
step. CUDA events include gaps between launches and are not a sum of kernel times.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import os
import statistics
import subprocess
import sys
import time
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

if __package__:
    from .compare_mile_population import _pair_orders, _read, _stop
else:
    from compare_mile_population import _pair_orders, _read, _stop


def _hash_files(paths):
    h = hashlib.sha256()
    for path in sorted(paths):
        h.update(path.name.encode() + b"\0")
        h.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()


def _source(root):
    import cut_cross_entropy as cce
    from cut_cross_entropy.leviathan import LeviathanGenerator, compiler

    package = root / "cut_cross_entropy"
    lev = package / "leviathan"
    if (
        Path(cce.__file__).resolve().parent != package
        or Path(compiler.__file__).resolve().parent != lev
    ):
        raise RuntimeError("Wrong Leviathan checkout imported")
    for fn in (
        LeviathanGenerator,
        compiler.leviathan_embedding_compiler_safe,
        compiler._leviathan_forward,
        compiler._leviathan_backward_triton,
    ):
        if fn is None or Path(inspect.getfile(fn)).resolve().parent != lev:
            raise RuntimeError("Missing native implementation or unexpected import path")
    files = [*lev.glob("*.py"), package / "torch_2_14.py", package / "training_notices.py"]
    return dict(
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
        module=Path(compiler.__file__).resolve().relative_to(root).as_posix(),
        operator_sha256=_hash_files(p for p in files if p.exists()),
        compiler_sha256=_hash_files([Path(compiler.__file__)]),
    )


def _fixture(n, seed, route):
    import torch

    from cut_cross_entropy.leviathan import LeviathanConfig, LeviathanGenerator

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        cfg = LeviathanConfig()
        generator = LeviathanGenerator(cfg)
        ids = torch.randint(cfg.vocab_size, (n,))
        upstream = (torch.randn(n, cfg.hidden_size, dtype=cfg.dtype),)
        if route == "seed":
            upstream += (torch.randn(n, cfg.generator_d_seed, dtype=cfg.dtype),)
    geometry = (
        cfg.generator_num_modes,
        cfg.generator_d_seed,
        cfg.generator_krank,
        cfg.generator_num_knots,
        cfg.hidden_size,
        cfg.vocab_size,
    )
    if geometry != (8, 128, 64, 16, 512, 200376) or cfg.dtype != torch.bfloat16:
        raise RuntimeError("Unexpected default Leviathan geometry or dtype")
    h = hashlib.sha256()
    for t in (ids, *upstream, *generator.parameters(), generator.knot_grid):
        h.update(str((tuple(t.shape), t.dtype)).encode())
        h.update(t.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return generator, ids, upstream, h.hexdigest()


def _errors(a, b):
    """Compare all entries, including codebook scatter, with no arbitrary tolerance."""
    if set(a) != set(b) or not a:
        raise ValueError("Mismatched tensor names")
    result = {}
    for name in a:
        x, y = a[name], b[name]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"Tensor metadata changed for {name}")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f"Nonfinite tensor {name}")
        base = x.astype(np.float64)
        diff = y - base
        norm = math.sqrt(np.square(base).sum())
        error = math.sqrt(np.square(diff).sum())
        result[name] = dict(
            exact=error == 0,
            max_abs=float(abs(diff).max()),
            relative_l2=error / norm if norm else (None if error else 0.0),
        )
    return result


def _parity(temp):
    def compare(left, right):
        with (
            np.load(temp / left, allow_pickle=False) as a,
            np.load(temp / right, allow_pickle=False) as b,
        ):
            return _errors(a, b)

    results = dict(
        base_repeat=compare("base0.npz", "base1.npz"),
        candidate_repeat=compare("candidate0.npz", "candidate1.npz"),
        cross=compare("base0.npz", "candidate0.npz"),
    )
    # The codebook index_add_ can vary with the order of CUDA scatter updates.
    results["deterministic_mismatches"] = sorted(
        {
            name
            for group in results.values()
            for name, error in group.items()
            if name != "codebooks" and not error["exact"]
        }
    )
    return results


def _prepare(request):
    import torch
    from leviathan_saved_state import compare_reference

    from cut_cross_entropy.leviathan import compiler
    from cut_cross_entropy.leviathan.runtime_policy import use_dot_specialization

    route = request["route"]
    module, ids, upstream, fingerprint = _fixture(request["n"], request["seed"], route)
    module = module.cuda()
    module.knot_grid = torch.linspace(0, 1, 16, device="cuda")
    ids = ids.cuda()
    upstream = tuple(g.cuda() for g in upstream)
    params = dict(module.named_parameters())
    op = (
        compiler.leviathan_embedding_with_seed_compiler_safe
        if route == "seed"
        else compiler.leviathan_embedding_compiler_safe
    )

    def forward(tokens):
        value = op(tokens, params, module.config, module.knot_grid)
        return value if isinstance(value, tuple) else (value,)

    def step():
        outputs = forward(ids)
        grads = torch.autograd.grad(outputs, tuple(params.values()), upstream)
        return (*outputs, *grads)

    # Read metadata and copy parity samples only outside the timed / memory intervals.
    flag = forward(ids)[0].grad_fn.saved_tensors[-1]
    if flag.dtype != torch.int64 or flag.ndim or flag.item() != 1:
        raise RuntimeError("Expected native dense Leviathan training checkpoints")
    names = ["embedding"] + (["seed"] if route == "seed" else []) + list(params)
    for i in range(2):
        sample = step()
        if len(names) != len(sample) or not all(t.is_cuda for t in sample):
            raise RuntimeError("Missing native output or gradient")
        np.savez(
            request["prefix"] + str(i) + ".npz",
            **{k: t.detach().float().cpu().numpy() for k, t in zip(names, sample)},
        )
        del sample
    info = dict(
        input_sha256=fingerprint,
        mode_device=str(flag.device),
        route=route,
        dot=use_dot_specialization(ids.device, d_seed=128, num_knots=16, krank=64),
        relative_l2_vs_fp32=compare_reference(forward, module, ids, upstream),
    )
    return step, info


def _block(step, steps, warmup):
    import torch

    cuda = torch.cuda
    start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    start.record()
    end.record()
    for _ in range(warmup):
        step()
    cuda.synchronize()
    resident = cuda.memory_allocated()
    cuda.reset_peak_memory_stats()
    start.record()
    begin = time.perf_counter()
    for _ in range(steps):
        step()  # Discard the outputs and VJP before the next iteration.
    submitted = time.perf_counter()
    end.record()
    end.synchronize()
    finish = time.perf_counter()
    peak = cuda.max_memory_allocated()
    after = cuda.memory_allocated()
    begin_sync = time.perf_counter()
    for _ in range(steps):
        step()
        cuda.synchronize()
    sync_ms = 1000 * (time.perf_counter() - begin_sync) / steps
    return dict(
        event_ms=start.elapsed_time(end) / steps,
        submit_ms=1000 * (submitted - begin) / steps,
        wait_ms=1000 * (finish - submitted) / steps,
        wall_ms=1000 * (finish - begin) / steps,
        sync_each_ms=sync_ms,
        resident_B=resident,
        peak_B=peak,
        extra_B=peak - resident,
        retained_B=after - resident,
    )


def _summary(pairs):
    result = {}
    for key in ("wall_ms", "event_ms", "submit_ms", "wait_ms", "sync_each_ms"):
        a = [row["base"][key] for row in pairs]
        b = [row["candidate"][key] for row in pairs]
        changes = [100 * (y / x - 1) for x, y in zip(a, b) if x > 0]
        result[key] = dict(
            base=statistics.median(a),
            candidate=statistics.median(b),
            paired_pct=statistics.median(changes) if changes else None,
            range_pct=[min(changes), max(changes)] if changes else None,
        )
    for key in ("peak_B", "extra_B", "retained_B"):
        result[key] = {k: max(row[k][key] for row in pairs) for k in ("base", "candidate")}
    return result


def _reject(*args, **kwargs):
    raise RuntimeError("Unexpected Leviathan reference fallback")


def _worker(check):
    sys.path.insert(0, str(Path.cwd().resolve()))
    import torch
    import triton

    from cut_cross_entropy.leviathan import compiler

    torch.set_num_threads(1)
    source = _source(Path.cwd().resolve())
    output = sys.stdout

    def emit(row):
        print(json.dumps(row, allow_nan=False), file=output, flush=True)

    with redirect_stdout(sys.stderr), ExitStack() as stack:
        for attr in ("leviathan_forward_ref", "leviathan_backward"):
            stack.enter_context(patch.object(compiler, attr, _reject))
        runtime = dict(
            torch=str(torch.__version__), triton=triton.__version__, cuda=torch.version.cuda
        )
        if not check:
            if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
                raise RuntimeError("A CUDA device with BF16 support is required")
            runtime.update(
                gpu=torch.cuda.get_device_name(),
                capability=torch.cuda.get_device_capability(),
                device=torch.cuda.current_device(),
            )
        emit(dict(source=source, runtime=runtime))
        step = None
        for line in sys.stdin:
            req = json.loads(line)
            if check:
                emit(dict(input_sha256=_fixture(req["n"], req["seed"], req["route"])[-1]))
            elif "prefix" in req:
                step = None
                gc.collect()
                torch.cuda.empty_cache()
                step, info = _prepare(req)
                emit(info)
            else:
                emit(_block(step, **req))


def _request(worker, data):
    worker.stdin.write(json.dumps(data) + "\n")
    worker.stdin.flush()
    return _read(worker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check-only", action="store_true", help="CPU provenance and input hashes only"
    )
    parser.add_argument("--routes", choices=("default", "seed"), nargs="+", default=["default"])
    parser.add_argument("--tokens", type=int, nargs="+", default=[8, 9, 4096])
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    if args.pairs < 2 or args.pairs % 2 or min(args.steps, args.warmup, *args.tokens) < 1:
        parser.error("Use a positive even number of pairs and positive sizes")
    if not args.check_only and not args.output:
        parser.error("Supply --output for GPU measurements")
    if args.output and args.output.exists():
        parser.error("Use a fresh output file")
    if any(k.startswith("LEV_") for k in os.environ) or os.getenv("CUDA_LAUNCH_BLOCKING") == "1":
        parser.error("Use the default Leviathan policy and asynchronous CUDA submission")
    script = Path(__file__).resolve()
    roots = {"base": args.baseline.resolve(), "candidate": script.parents[1]}
    if roots["base"] == roots["candidate"]:
        parser.error("Supply two separate checkouts")
    info, workers, cases = {}, {}, {}
    with ExitStack() as stack:
        temp = Path(stack.enter_context(TemporaryDirectory()))
        for label, root in roots.items():
            proc = subprocess.Popen(
                [sys.executable, "-B", "-u", str(script), "--worker", str(int(args.check_only))],
                cwd=root,
                text=True,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            stack.callback(_stop, proc)
            workers[label] = proc
            info[label] = _read(proc)
        if info["base"]["runtime"] != info["candidate"]["runtime"]:
            raise RuntimeError("The worker runtimes differ")
        for route in args.routes:
            for n in args.tokens:
                name = f"{route}_{n}"
                settings = {
                    label: _request(
                        proc, dict(route=route, n=n, seed=args.seed, prefix=str(temp / label))
                    )
                    for label, proc in workers.items()
                }
                if settings["base"]["input_sha256"] != settings["candidate"]["input_sha256"]:
                    raise RuntimeError(f"Initialization or inputs differ for {name}")
                cases[name] = dict(n=n, setup=settings)
                if args.check_only:
                    continue
                parity = _parity(temp)
                rows = []
                for order in _pair_orders(args.pairs, None):
                    row = {"first": order[0]}
                    for key in order:
                        row[key] = _request(
                            workers[key], dict(steps=args.steps, warmup=args.warmup)
                        )
                    rows.append(row)
                cases[name].update(parity=parity, pairs=rows, summary=_summary(rows))
                print(
                    name,
                    cases[name]["summary"],
                    "mismatches",
                    parity["deterministic_mismatches"],
                    flush=True,
                )
    report = dict(
        checkouts=info,
        check_only=args.check_only,
        cases=cases,
        steps=args.steps,
        warmup=args.warmup,
        pairs=args.pairs,
        seed=args.seed,
        geometry=dict(h=8, d=128, r=64, G=16, D=512, V=200376),
        harness_sha256=_hash_files(
            [
                script,
                script.with_name("compare_mile_population.py"),
                script.with_name("leviathan_saved_state.py"),
            ]
        ),
    )
    data = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            f.write(data + "\n")
    else:
        print(data)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        _worker(bool(int(sys.argv[2])))
    else:
        main()
