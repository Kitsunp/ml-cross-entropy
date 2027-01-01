"""AB/BA whole-checkout training control with synthetic token windows.

Run from the candidate checkout with a second trusted local tree.
    python benchmark/compare_leviathan_lm.py ../base --check-only --pairs 2
    python benchmark/compare_leviathan_lm.py ../base --output paired-lm.json

Each arm gets its own process. Warmup, state restoration, diagnostics and dense
validation are outside the main clock. The synchronized control continues the
trajectory for another equally long block. This measures complete training
steps and cannot isolate a single kernel change or establish language quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

if __package__:
    from . import compare_leviathan as paired
else:
    import compare_leviathan as paired

B, T, D, V = 8, 128, 512, 8192
LR = 3e-4
IMPL = "cce_kahan_full_c"


def _fixture(seed, steps, warmup):
    import torch
    from torch import nn

    from cut_cross_entropy.leviathan import LeviathanConfig, LeviathanEmbedding

    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        cfg = LeviathanConfig(
            vocab_size=V,
            hidden_size=D,
            generator_num_modes=8,
            generator_d_seed=128,
            generator_krank=64,
            generator_num_knots=16,
            generator_k=3,
            dtype=torch.bfloat16,
        )
        model = nn.ModuleDict(
            dict(
                embed=LeviathanEmbedding(cfg),
                pos=nn.Embedding(T, D),
                blocks=nn.ModuleList(
                    [
                        nn.TransformerEncoderLayer(
                            D, 8, 4 * D, dropout=0.0, batch_first=True, norm_first=True
                        )
                        for _ in range(2)
                    ]
                ),
                norm=nn.LayerNorm(D),
                head=nn.Linear(D, V, bias=False),
            )
        )
        # Disjoint draws for warmup, queued updates, fenced updates and validation.
        windows = torch.randint(V, (warmup + 2 * steps + 1, B, T))
    digest = hashlib.sha256()
    for name, x in [("windows", windows), *model.named_parameters(), *model.named_buffers()]:
        digest.update(str((name, tuple(x.shape), x.dtype)).encode())
        digest.update(x.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return model, windows, digest.hexdigest()


def _hidden(model, ids, positions, causal):
    x = model.embed(ids) + model.pos(positions)
    for layer in model.blocks:
        x = layer(x, src_mask=causal, is_causal=True)
    return model.norm(x)


def _update(model, ids, positions, causal, opt, native, flags):
    import torch

    with torch.autocast(ids.device.type, dtype=torch.bfloat16):
        x = _hidden(model, ids, positions, causal)
        loss = native(x, model.head.weight, ids, **flags)
    loss.backward()
    opt.step()
    return loss.detach()


def _restore(model, initial, opt):
    """Restore step zero, keeping the warmed AdamW buffers resident."""
    opt.zero_grad(set_to_none=True)
    model.load_state_dict(initial)
    for p in model.parameters():
        state = opt.state[p]
        if set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise RuntimeError("Missing gradient or unexpected AdamW state")
        for tensor in state.values():
            tensor.zero_()


def _validation(model, ids, positions, causal):
    import torch
    import torch.nn.functional as F

    # Dropout is zero. Use the same causal body, then check the shift independently.
    with torch.no_grad(), torch.autocast(ids.device.type, dtype=torch.bfloat16):
        z = model.head(_hidden(model, ids, positions, causal)).float()
    ce = F.cross_entropy(z[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
    return float(ce), z[:, -2].cpu().numpy()


def _measure(model, windows, req, population):
    import torch

    from cut_cross_entropy.leviathan.runtime_policy import use_dot_specialization

    steps, warmup = req["steps"], req["warmup"]
    initial = {name: value.clone() for name, value in model.state_dict().items()}
    model, windows = model.cuda(), windows.cuda()
    model.embed.generator.knot_grid = torch.linspace(0, 1, 16, device="cuda")
    opt = torch.optim.AdamW(model.parameters(), lr=LR, fused=True)
    positions = torch.arange(T, device="cuda")
    causal = torch.ones(T, T, device="cuda", dtype=torch.bool).triu(1)
    flags = population._flags("train", 0, "ce", IMPL, False)
    flag = model.embed(windows[0]).grad_fn.saved_tensors[-1]
    if flag.dtype != torch.int64 or flag.ndim or flag.item() != 1:
        raise RuntimeError("Expected native dense Leviathan training checkpoints")
    mode_device = str(flag.device)
    del flag

    def update(ids):
        return _update(
            model, ids, positions, causal, opt, population.cce.linear_cross_entropy, flags
        )

    samples = {}
    for index in range(warmup):
        loss = update(windows[index])
        if not torch.isfinite(loss):
            raise ArithmeticError("Nonfinite warmup loss")
        if index == 0:
            samples["warmup_gradient_norms"] = (
                torch.stack([p.grad.float().norm() for p in model.parameters()]).cpu().numpy()
            )
            samples["warmup_codebook_grad"] = (
                model.embed.generator.codebooks.grad.float().cpu().numpy()
            )
        opt.zero_grad(set_to_none=True)
    _restore(model, initial, opt)
    del initial, loss
    before, samples["validation_logits_before"] = _validation(model, windows[-1], positions, causal)
    losses = torch.empty(2 * steps, device="cuda")
    index = 0

    def step():
        nonlocal index
        # A single preallocated scalar per step. No host read or retained graph.
        losses[index].copy_(update(windows[warmup + index]))
        opt.zero_grad(set_to_none=True)
        index += 1

    row = paired._block(step, steps, warmup=0)
    after, samples["validation_logits_after"] = _validation(model, windows[-1], positions, causal)
    samples["train_loss"], samples["fenced_loss"] = np.split(losses.cpu().numpy(), 2)
    if index != 2 * steps or not all(np.isfinite(x).all() for x in samples.values()):
        raise ArithmeticError("Incomplete trajectory or nonfinite observations")
    np.savez(req["snapshot"], **samples)
    row.update(
        mode_device=mode_device,
        dot=use_dot_specialization(windows.device, d_seed=128, num_knots=16, krank=64),
        validation_before=before,
        validation_after=after,
        train_loss=samples["train_loss"].tolist(),
        fenced_loss=samples["fenced_loss"].tolist(),
    )
    return row


def _worker(req):
    root = Path.cwd().resolve()
    sys.path.insert(0, str(root))
    import mile_population as population
    import torch

    from cut_cross_entropy.leviathan import compiler

    torch.set_num_threads(1)
    if Path(population.__file__).resolve() != Path(__file__).resolve().with_name(
        "mile_population.py"
    ):
        raise RuntimeError("Expected the common training harness from the candidate checkout")
    check = req["check_only"]
    if not check and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        raise RuntimeError("A BF16 CUDA device is required")
    info = dict(leviathan=paired._source(root), cce=population._source(gpu=not check))
    model, windows, digest = _fixture(req["seed"], req["steps"], req["warmup"])
    row = {"input_sha256": digest}
    if not check:
        with (
            patch.object(compiler, "leviathan_forward_ref", paired._reject),
            patch.object(compiler, "leviathan_backward", paired._reject),
        ):
            row.update(_measure(model, windows, req, population))
    return info, row


def _run(script, root, req):
    # Wait for process exit before starting the next checkout, including its CUDA context.
    out = subprocess.run(
        [sys.executable, "-B", str(script), "--worker"],
        cwd=root,
        check=True,
        input=json.dumps(req),
        text=True,
        stdout=subprocess.PIPE,
        env={
            **os.environ,
            "PYTHONPATH": str(root),
            "CCE_AUTOTUNE": "0",
            "CCE_FORWARD_REDUCTION": "auto",
        },
    )
    return json.loads(out.stdout)


def _compare(pair, check, temp):
    a, b = pair["base"], pair["candidate"]
    if a["input_sha256"] != b["input_sha256"]:
        raise RuntimeError("Initial weights or token windows differ")
    if not check:
        if a["dot"] != b["dot"]:
            raise RuntimeError("Leviathan dot policies differ")
        with (
            np.load(temp / "base.npz", allow_pickle=False) as x,
            np.load(temp / "candidate.npz", allow_pickle=False) as y,
        ):
            pair["drift"] = paired._errors(x, y)
        for key in ("validation_before", "validation_after"):
            pair["drift"][key] = b[key] - a[key]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-only", action="store_true", help="CPU provenance and hashes only")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args()
    script = Path(__file__).resolve()
    roots = {"base": args.baseline.resolve(), "candidate": script.parents[1]}
    if roots["base"] == roots["candidate"]:
        parser.error("Supply two separate checkouts")
    if args.pairs < 2 or args.pairs % 2 or min(args.steps, args.warmup) < 1:
        parser.error("Use an even number of pairs and positive step counts")
    if (not args.output and not args.check_only) or (args.output and args.output.exists()):
        parser.error("Supply a fresh --output for measurements")
    if any(k.startswith("LEV_") for k in os.environ) or os.getenv("CUDA_LAUNCH_BLOCKING") == "1":
        parser.error("Use the default Leviathan policy and asynchronous CUDA submission")
    checkouts, rows = {}, []
    with TemporaryDirectory() as directory:
        temp = Path(directory)
        for i, order in enumerate(paired._pair_orders(args.pairs, None)):
            pair = dict(first=order[0], seed=args.seed + i)
            for arm in order:
                req = dict(
                    seed=pair["seed"],
                    steps=args.steps,
                    warmup=args.warmup,
                    check_only=args.check_only,
                    snapshot=str(temp / f"{arm}.npz"),
                )
                source, pair[arm] = _run(script, roots[arm], req)
                if checkouts.setdefault(arm, source) != source:
                    raise RuntimeError("Source or runtime changed during the comparison")
            for key in ("torch", "cuda", "triton", "gpu"):
                if checkouts["base"]["cce"][key] != checkouts["candidate"]["cce"][key]:
                    raise RuntimeError(f"Mismatch in {key}")
            _compare(pair, args.check_only, temp)
            rows.append(pair)
    report = dict(
        checkouts=checkouts,
        check_only=args.check_only,
        pairs=rows,
        geometry=dict(
            h=8,
            d=128,
            r=64,
            G=16,
            D=D,
            V=V,
            B=B,
            T=T,
            layers=2,
            heads=8,
            positions=B * T,
            targets=B * (T - 1),
        ),
        optimizer="AdamW-fused",
        lr=LR,
        dtype="BF16 autocast",
        impl=IMPL,
        shift=1,
        steps=args.steps,
        fenced_continuation_steps=args.steps,
        warmup=args.warmup,
        summary=None if args.check_only else paired._summary(rows),
        harness_sha256=paired._hash_files(
            [
                script,
                script.with_name("compare_leviathan.py"),
                script.with_name("compare_mile_population.py"),
                script.with_name("mile_population.py"),
            ]
        ),
    )
    data = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(data + "\n")
        print(report["summary"])
    else:
        print(data)


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        with redirect_stdout(sys.stderr):
            result = _worker(json.load(sys.stdin))
        print(json.dumps(result, allow_nan=False))
    else:
        main()
