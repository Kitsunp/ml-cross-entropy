"""Controlled byte LM trials. Run from the candidate root with PYTHONPATH=.

The corpus is a local byte file. This research script performs no downloads.
A completed run is keyed by its design, including its initialization seed.
To deliberately reproduce one, use an independent output directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from mile_text import B, ByteLM, D, T, V
from mile_variants import CAUSAL, NATIVE, PROPER, RECIPES, dense_loss, native_options, weights

import cut_cross_entropy as cce


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def design_key(design: dict) -> str:
    return digest(json.dumps(design, sort_keys=True, separators=(",", ":")).encode())


def groups(train):
    """Use training counts alone. Never assign test tokens to bins by model output."""
    counts = train.bincount(minlength=V)
    idx = counts.argsort(descending=True, stable=True)
    before = (counts[idx].cumsum(0) - counts[idx]) / counts.sum()
    freq = torch.empty_like(idx)
    freq[idx] = (before >= 0.80).long() + (before >= 0.95).long()
    cross = (train[:-1] * V + train[1:]).bincount(minlength=V * V).reshape(V, V).double()
    probs = cross / cross.sum(1, keepdim=True).clamp_min(1)
    conditional = -torch.special.xlogy(probs, probs).sum(1)
    return freq, (conditional >= 2.3).long() + (conditional >= 2.6).long()


@torch.no_grad()
def diagnostics(model, data, lookup, arm):
    """Evaluation only. Release each dense tile before scoring the next one."""
    model.eval()
    has_weights = arm not in PROPER
    n = len(data) - 1
    full = n // T * T
    windows = list(data.unfold(0, T + 1, T).split(B)) if full else []
    if full < n:
        windows.append(data[full:].unsqueeze(0))
    blocks = []
    for window in windows:
        lp = model.head(model(window[:, :-1])).flatten(0, 1).log_softmax(-1)
        y = window[:, 1:].reshape(-1)
        loss = -lp.gather(1, y[:, None]).flatten()
        p = lp.exp()
        entropy = -(p * lp).sum(-1)
        q = (-loss).exp()
        norm2 = (1 - 2 * q + p.square().sum(-1)).clamp_min(0)
        top = lp.argmax(1)
        if arm in CAUSAL:
            w = weights(arm, entropy, loss, V, window_size=window.size(1) - 1)
        elif has_weights:
            w = weights(arm, entropy, loss, V)
        else:
            w = torch.zeros_like(loss)
        blocks.append(
            torch.stack(
                (
                    loss,
                    entropy,
                    w,
                    norm2 * w.square(),
                    norm2,
                    (top == y).float(),
                    lp.amax(-1).exp(),
                ),
                dim=1,
            )
        )
        del p, lp
    rows = torch.cat(blocks).double().cpu()
    assert rows.shape[0] == n
    if not torch.isfinite(rows).all():
        raise ArithmeticError("Nonfinite validation statistic")
    col = rows.mean(0)
    out = {
        "n": n,
        "ce": col[0].item(),
        "entropy": col[1].item(),
        # CU1 retains its raw scale. Keep the mean in ESS and use raw w² for the norm.
        "ess_fraction": float(col[2].square() / rows[:, 2].square().mean())
        if has_weights
        else None,
        "squared_logit_grad_ratio": float(col[3] / col[4]) if has_weights and col[4] > 0 else None,
        "accuracy": col[5].item(),
        "confidence": col[6].item(),
    }
    labels = data.cpu()
    for name, idx in (("frequency", lookup[0][labels[1:]]), ("context", lookup[1][labels[:-1]])):
        parts = []
        for i in range(3):
            subset = rows[idx == i]
            if not len(subset):
                parts.append([0, None, None])
            else:
                avg_weight = float(subset[:, 2].mean()) if has_weights else None
                parts.append([len(subset), float(subset[:, 0].mean()), avg_weight])
        out[name] = parts
    model.train()
    return out


def trial(train, test, lookup, args, arm, seed):
    rng = torch.Generator().manual_seed(seed)
    windows = train.unfold(0, T + 1, 1)
    starts = torch.randint(len(windows), (args.steps, B), generator=rng).cuda()
    schedule = windows[starts]
    torch.manual_seed(seed)
    model = ByteLM().cuda()
    dense = args.engine == "dense"
    flags = {} if dense else native_options(arm)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01, fused=True, capturable=dense
    )

    def update(batch):
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(batch[:, :-1])
            if dense:
                loss = dense_loss(model.head(h), batch[:, 1:], active)
            else:
                loss = cce.linear_cross_entropy(
                    h, model.head.weight, batch[:, 1:], impl=args.impl, **flags
                )
        loss.backward()
        opt.step()

    stats = {}
    graph = None
    active = "R2" if arm == "A2" else arm
    if dense:
        static = torch.empty_like(schedule[0])
    for i, batch in enumerate(schedule, 1):
        if arm == "A2" and i == args.steps // 2 + 1:
            active = "CE"
            graph = None
        if dense and i > 4:
            static.copy_(batch)
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update(static)
            graph.replay()
        else:
            update(batch)
        if i in args.checkpoints:
            stats[str(i)] = diagnostics(model, test, lookup, active)
            if getattr(args, "temperature", False):
                from mile_temperature import compare_temperature

                stats[str(i)]["temperature"] = compare_temperature(model, test, T, B)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=3520)
    parser.add_argument("--at", nargs="+", type=int, default=[220, 880, 1760])
    parser.add_argument("--seeds", type=int, nargs="+", default=[17, 53, 91])
    parser.add_argument("--arms", choices=(*RECIPES, "A2"), nargs="+", default=list(NATIVE))
    parser.add_argument("--engine", choices=["dense", "cce"], default="cce")
    parser.add_argument(
        "--impl", choices=["cce_exact", "cce_kahan_full_c"], default="cce_kahan_full_c"
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--temperature", action="store_true", help="Fit on the held-out prefix.")
    parser.add_argument(
        "--train-prefix", type=int, help="Limit training bytes without moving validation."
    )
    args = parser.parse_args()
    args.checkpoints = sorted({args.steps, *(step for step in args.at if 0 < step < args.steps)})
    raw = args.corpus.read_bytes()
    split = 9 * len(raw) // 10
    train_bytes = args.train_prefix if args.train_prefix is not None else split
    if args.train_prefix is not None and not args.temperature:
        parser.error("A shorter training prefix requires the temperature protocol.")
    if args.temperature and len(raw) - split < 8:
        parser.error("The calibration protocol requires at least eight held-out bytes.")
    if (
        args.steps < 1
        or not T < train_bytes <= split
        or len(raw) - split < 2
        or not 0 < args.lr < math.inf
    ):
        parser.error("Use a positive training budget and learning rate and a longer text.")
    if args.engine == "cce" and any(k not in NATIVE for k in args.arms):
        parser.error("A dense-only rule cannot be measured as CCE.")
    root = Path(__file__).resolve().parents[1]
    if Path(cce.__file__).resolve().parent != root / "cut_cross_entropy":
        raise RuntimeError("Run with PYTHONPATH=. from the checkout containing this benchmark.")
    args.out.mkdir(exist_ok=True, parents=True)
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()
    lookup = groups(data[:train_bytes])
    train, test = data[:train_bytes].cuda(), data[split:].cuda()
    sources = [
        root / "benchmark" / n for n in ("mile_text.py", "mile_study.py", "mile_variants.py")
    ]
    if args.temperature:
        sources.append(root / "benchmark" / "mile_temperature.py")
    if args.engine == "cce":
        sources.extend(
            root / "cut_cross_entropy" / (n + ".py")
            for n in ("cce", "cce_lse_forward", "cce_mile", "cce_backward", "linear_cross_entropy")
        )
    info = dict(
        source=digest(b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in sources)),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
    )
    design = dict(
        protocol=3 if args.temperature else 1,
        corpus=digest(raw),
        train_bytes=train_bytes,
        engine=args.engine,
        impl=args.impl if args.engine == "cce" else "dense-autograd",
        shape=[B, T, D, V],
        steps=args.steps,
        lr=args.lr,
        optimizer="AdamW-fused-0.01",
        model="ByteLM-v1",
        precision="bf16",
    )
    if args.temperature:
        design.update(validation_start=split, calibration_bytes=(len(raw) - split) // 4)
    for seed in args.seeds:
        for arm in args.arms:
            config = dict(design, arm=arm, seed=seed)
            key = design_key(config)
            path = args.out / (key + ".json")
            if path.exists():
                prior = json.loads(path.read_text())
                if prior["design"] != config or not all(
                    str(i) in prior["scores"] for i in args.checkpoints
                ):
                    raise ValueError(
                        "The recorded trial differs. Use a separate directory to replicate."
                    )
                if prior["env"]["source"] != info["source"]:
                    print("Recorded by another revision. Retaining original source and scores.")
                print("Recorded", arm, seed, key[:10], flush=True)
                continue
            print("Running", arm, seed, key[:10], flush=True)
            scores = trial(train, test, lookup, args, arm, seed)
            result = dict(key=key, design=config, env=info, scores=scores)
            blob = json.dumps(result, allow_nan=False)
            with path.open("x", encoding="utf-8") as f:
                f.write(blob + "\n")
            print("Completed", arm, seed, [round(s["ce"], 6) for s in scores.values()], flush=True)


if __name__ == "__main__":
    main()
