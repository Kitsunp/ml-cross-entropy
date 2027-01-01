"""Matched MiLe measurements. Run from the checkout under test with PYTHONPATH=.

The same file can probe an older worktree using CE or entropy MiLe.
Use --rule f2 or --rule r2 on a checkout with residual weighting.
Uses generated tensors, no downloads, no hidden profiler output or training data.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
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


def _source(*, gpu=True):
    root = Path.cwd().resolve()
    package = Path(cce.__file__).resolve().parent
    entry = Path(inspect.getfile(cce.linear_cross_entropy)).resolve()
    if package != root / "cut_cross_entropy" or entry.parent != package:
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
    # Keep the historical digest comparable and include the other measured
    # operators in a second digest, including uncommitted kernel changes.
    operator = digest.copy()
    for name in ("cce_backward", "cce_lse_forward_split", "cce_utils", "mu_loss", "utils"):
        path = package / f"{name}.py"
        if path.is_file():
            operator.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return {
        "head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "module": str(Path(cce.__file__).resolve().relative_to(root)),
        "source_sha256": digest.hexdigest(),
        "operator_sha256": operator.hexdigest(),
        "residual_api": "mile_rule" in inspect.signature(cce.linear_cross_entropy).parameters,
        "gpu": torch.cuda.get_device_name() if gpu else None,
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


def _flags(case, ess, rule, impl, mu):
    """Pass no new keywords for CE or M1 so the older source remains executable."""
    patch = case == "patch"
    enabled = rule != "ce" if rule else case not in ("ce", "head")
    flags = dict(
        impl=impl,
        shift=0 if patch else 1,
        mu_loss_enabled=mu if mu is not None else enabled and rule is None,
    )
    if enabled:
        flags.update(
            mile_enabled=True,
            mile_gamma=8.0 if case == "group8" else 2.0 if patch else 1.0,
            patch_training_enabled=patch,
        )
        if rule in ("f2", "r2"):
            if ess or patch or case == "group8":
                raise ValueError("Residual rules require ordinary token CE, gamma=1 and ESS=0.")
            flags["mile_rule"] = "target_residual" if rule == "f2" else "confidence_residual"
        if ess and case in ("group", "group8", "train"):
            flags["mile_min_ess_fraction"] = ess
    return flags


def _mask_targets(y, valid):
    """Distribute the ignored prefix across sequences without dropping input positions."""
    b, t = y.shape
    width, rest = divmod(b * (t - 1) - valid, b)
    y[:, 1 : width + 1] = -100
    y[:rest, width + 1] = -100


def _head(case, flags, shape, valid):
    patch = case == "patch"
    reference = case == "reference"
    b, t, d, v = shape
    dt = torch.float32 if reference else torch.bfloat16
    e = (torch.randn(b, t, d, device="cuda", dtype=dt) / d**0.5).requires_grad_()
    c = torch.randn(v, d, device="cuda", dtype=dt, requires_grad=True)
    y = torch.randint(v, (b, t), device="cuda")
    groups = torch.rand_like(y, dtype=torch.float32) < 0.15
    if patch:
        e = e.detach()[:, ::4].contiguous().requires_grad_()
        y = y.view(b, t // 4, 4)
    elif not reference:
        _mask_targets(y, valid)
        assert int((y[:, 1:] >= 0).sum()) == valid
    if case in ("group", "group8") and flags.get("mile_enabled"):
        flags = dict(flags, mile_group_mask=groups)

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


def _train(flags):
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
    use_groups = flags.get("mile_enabled", False)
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
                norm(x),
                classifier.weight,
                labels[i],
                mile_group_mask=mask[i] if use_groups else None,
                **flags,
            )
        loss.backward()
        opt.step()
        return loss.detach()

    return step, reset


def measure(
    case,
    warmup,
    steps,
    ess,
    *,
    rule=None,
    impl="cce_kahan_full_c",
    mu=None,
    shape=None,
    valid=None,
    seed=2027,
):
    torch.manual_seed(seed)
    flags = _flags(case, ess, rule, impl, mu)
    if case == "train":
        shape, valid = (16, 256, 256, 16384), 16 * 255
        step, reset = _train(flags)
    else:
        if case == "reference":
            shape, valid = (4, 256, 128, 8192), 4 * 255
        elif case == "patch":
            shape, valid = (64, 512, 512, 64402), 64 * 512
        elif shape is None and valid is None:
            valid = 27310
        shape = shape or (64, 512, 512, 64402)
        valid = valid if valid is not None else shape[0] * (shape[1] - 1)
        step, reset = _head(case, flags, shape, valid)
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
        "settings": {
            "seed": seed,
            "shape": shape,
            "valid_targets": valid,
            "rule": rule,
            "grouped": case in ("group", "group8", "train") and flags.get("mile_enabled", False),
            "flags": flags if case != "reference" else {"impl": "linear_mile_loss", "shift": 1},
        },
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
    if __package__:
        from .compare_mile_population import _study_options
    else:
        from compare_mile_population import _study_options

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ess", type=float, default=0.0, help="Only group, group8 and train")
    args = _study_options(parser, paired=False)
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
        row = measure(
            case,
            args.warmup,
            args.steps,
            args.ess,
            rule=args.rule,
            impl=args.impl,
            mu=args.mu,
            shape=args.shape,
            valid=args.valid,
            seed=args.seed,
        )
        report["cases"][case] = row
        print(case, round(row["median_ms"], 4), row["extra_B"], row["loss_end"], flush=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
