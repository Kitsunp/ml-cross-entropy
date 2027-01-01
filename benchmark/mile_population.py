"""Matched MiLe measurements. Run from the checkout under test with PYTHONPATH=.

The same file can probe an older worktree. Only --ess requires the new API.
Uses generated tensors, no downloads, no hidden profiler output or training data.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

import torch
import torch.nn as nn
import triton

import cut_cross_entropy as cce
from cut_cross_entropy.cce_mile import cce_mile_forward_kernel
from cut_cross_entropy.cce_patch import patch_loss_forward


def _source():
    root = Path.cwd().resolve()
    package = Path(cce.__file__).resolve().parent
    if package != root / "cut_cross_entropy":
        raise RuntimeError("Expected to import the checkout under test. Set PYTHONPATH=.")
    digest = hashlib.sha256()
    for name in (
        "cce",
        "cce_compile",
        "cce_lse_forward",
        "cce_mile",
        "cce_patch",
        "linear_cross_entropy",
        "mile",
    ):
        digest.update((package / f"{name}.py").read_bytes().replace(b"\r\n", b"\n"))
    return {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "module": str(Path(cce.__file__).resolve().relative_to(root)),
        "source_sha256": digest.hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "triton": triton.__version__,
    }


def _number(value):
    return float(value) if torch.isfinite(value) else "nonfinite"


def probes():
    checks = {}
    for n in (2, 16385):
        g = torch.arange(n, device="cuda") != 0
        h = 9.0 * g.float()
        for gamma in (8.0, 80.0):
            weight, loss, _ = cce_mile_forward_kernel(
                h,
                h * 0,
                torch.ones_like(h),
                gamma,
                mean_reduction=True,
                group_mask=g,
                max_entropy=10.0,
            )
            checks[f"group_{n}_{gamma:g}"] = {
                "minority": _number(weight[0]),
                "mean": _number(loss.sum()),
            }
    for n in (2, 129):
        h = torch.full((n,), 9.0, device="cuda")
        z = torch.zeros_like(h)
        loss = patch_loss_forward(h, z, z[:, None], z.long()[:, None], 10000, 80.0, False)[0]
        checks[f"patch_{n}"] = _number(loss)
    for offset, gamma in [(2**24, 1.0), (0, 500.0)]:
        checks[f"reference_{gamma:g}"] = _number(
            cce.linear_mile_loss(
                torch.zeros(2, 2),
                torch.zeros(5, 2),
                torch.zeros(2, dtype=torch.long),
                torch.full((5,), float(offset)),
                gamma=gamma,
                chunk_size=2,
            )
        )
    return checks


def _head(case, ess):
    # Fixed-shape BF16 audit workload. Drop exactly 5,394 shifted targets.
    patch = case == "patch"
    reference = case == "reference"
    b, t, d, v = (4, 256, 128, 8192) if reference else (64, 512, 512, 64402)
    dt = torch.float32 if reference else torch.bfloat16
    e = (torch.randn(b, t, d, device="cuda", dtype=dt) / d**0.5).requires_grad_()
    c = torch.randn(v, d, device="cuda", dtype=dt, requires_grad=True)
    y = torch.randint(v, (b, t), device="cuda")
    groups = torch.rand_like(y, dtype=torch.float32) < 0.15
    if patch:
        e = e.detach()[:, ::4].contiguous().requires_grad_()
        y = y.view(b, t // 4, 4)
    elif not reference:
        y[:, 1:85] = -100
        y[:18, 85] = -100
        assert int((y[:, 1:] >= 0).sum()) == 27310
    flags = dict(impl="cce_kahan_full_c", shift=0 if patch else 1)
    if case != "ce":
        flags.update(
            mile_enabled=True,
            mile_gamma=8.0 if case == "group8" else 2.0 if patch else 1.0,
            mu_loss_enabled=True,
            patch_training_enabled=patch,
        )
    if case in ("group", "group8"):
        flags["mile_group_mask"] = groups
        if ess:
            flags["mile_min_ess_fraction"] = ess

    def reset():
        e.grad = c.grad = None

    def step():
        reset()
        if reference:
            loss = cce.linear_mile_loss(e, c, y, shift=1)
        else:
            loss = cce.linear_cross_entropy(e, c, y, **flags)
        loss.backward()
        return loss.detach()

    return step, reset


def _train(ess):
    # Two causal Transformer blocks, learned positions and a separate classifier.
    # Each generated batch is reused across worktrees with the same seed.
    b, t, d, v = 16, 256, 256, 16384
    embedding = nn.Embedding(v, d, device="cuda")
    pos = nn.Embedding(t, d, device="cuda")
    encoder = nn.ModuleList(
        [
            nn.TransformerEncoderLayer(
                d, 4, 4 * d, dropout=0.0, batch_first=True, norm_first=True, device="cuda"
            )
            for _ in range(2)
        ]
    )
    norm = nn.LayerNorm(d, device="cuda")
    classifier = nn.Linear(d, v, bias=False, device="cuda")
    model = nn.ModuleList([embedding, pos, encoder, norm, classifier])
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, fused=True)
    labels = torch.randint(v - 1, (16, b, t), device="cuda")
    mask = torch.rand(16, b, t, device="cuda") < 0.15
    inputs = labels.masked_fill(mask, v - 1)
    positions = torch.arange(t, device="cuda")
    causal = torch.ones(t, t, device="cuda", dtype=torch.bool).triu(1)
    flags = dict(impl="cce_kahan_full_c", shift=1, mile_enabled=True, mu_loss_enabled=True)
    if ess:
        flags["mile_min_ess_fraction"] = ess
    index = 0

    def reset():
        opt.zero_grad(set_to_none=True)

    def step():
        nonlocal index
        reset()
        i = index % len(labels)
        index += 1
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = embedding(inputs[i]) + pos(positions)
            for layer in encoder:
                x = layer(x, src_mask=causal, is_causal=True)
            loss = cce.linear_cross_entropy(
                norm(x), classifier.weight, labels[i], mile_group_mask=mask[i], **flags
            )
        loss.backward()
        opt.step()
        return loss.detach()

    return step, reset


def measure(case, warmup, steps, ess):
    torch.manual_seed(2027)
    step, reset = _train(ess) if case == "train" else _head(case, ess)
    for _ in range(warmup):
        step()
    reset()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    initial = float(step())
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    events = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in range(steps)
    ]
    torch.cuda.synchronize()
    start = time.perf_counter()
    for begin, end in events:
        begin.record()
        loss = step()
        end.record()
    torch.cuda.synchronize()
    host = (time.perf_counter() - start) * 1000 / steps
    elapsed = [a.elapsed_time(b) for a, b in events]
    return {
        "base_B": base,
        "peak_B": peak,
        "extra_B": peak - base,
        "gpu_ms": elapsed,
        "median_ms": statistics.median(elapsed),
        "wall_ms": host,
        "loss_start": initial,
        "loss_end": float(loss),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ess", type=float, default=0.0, help="Only group, group8 and train")
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["ce", "mile_mu", "group", "group8", "patch", "reference", "train"],
        choices=["ce", "mile_mu", "group", "group8", "patch", "reference", "train"],
    )
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 1 or not 0 <= args.ess <= 1:
        parser.error("Use positive counts and an ESS fraction in [0, 1].")
    report = dict(
        source=_source(),
        warmup=args.warmup,
        steps=args.steps,
        ess=args.ess,
        probes=probes(),
        cases={},
    )
    for case in args.cases:
        gc.collect()
        torch.cuda.empty_cache()
        row = measure(case, args.warmup, args.steps, args.ess)
        report["cases"][case] = row
        print(case, round(row["median_ms"], 4), row["extra_B"], row["loss_end"], flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
