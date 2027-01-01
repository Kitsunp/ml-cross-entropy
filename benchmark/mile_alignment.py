"""Local gradient and AdamW diagnostics on one CPU CE trajectory. Development only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import torch
import torch.nn.functional as F

if __package__:
    from .mile_text import B, ByteLM, T
    from .mile_variants import dense_loss
else:
    from mile_text import B, ByteLM, T
    from mile_variants import dense_loss

SEED = 17
AT = (220, 880, 3520, 7040)
ARMS = ("CE", "M05", "M1", "M16", "E16", "R2", "F2", "PB2")
CORPUS = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"


class _Logits(ByteLM):
    def forward(self, x):
        return self.head(super().forward(x))


@torch.no_grad()
def adamw_delta(opt, grads):
    """One hypothetical next displacement for this study's initialized AdamW."""
    (group,) = opt.param_groups
    if group["amsgrad"] or group["maximize"] or len(group["params"]) != len(grads):
        raise ValueError("Expected one minimizing AdamW group with one gradient per parameter")
    b1, b2 = group["betas"]
    steps = []
    for p, g in zip(group["params"], grads):
        state = opt.state.get(p)
        if not state:
            raise ValueError("Expected an initialized AdamW state")
        t = int(state["step"]) + 1
        m = state["exp_avg"].lerp(g, 1 - b1)
        v = state["exp_avg_sq"] * b2 + (1 - b2) * g.square()
        denom = (v / (1 - b2**t)).sqrt() + group["eps"]
        steps.append(-group["lr"] * (p * group["weight_decay"] + m / (1 - b1**t) / denom))
    return steps


def _ce(logits, batch):
    return F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1), reduction="none")


def _flat(tensors):
    return torch.cat([x.flatten() for x in tensors]).double()


@torch.no_grad()
def _after(model, deltas, valid):
    values = {key: p + d for (key, p), d in zip(model.named_parameters(), deltas)}
    return fmean(
        _ce(torch.func.functional_call(model, values, (b[:, :-1],)), b).double().mean().item()
        for b in valid
    )


def diagnose(model, opt, train, valid):
    """Average the validation gradient once. Each training batch starts at the same state."""
    params = tuple(model.parameters())
    if tuple(map(id, params)) != tuple(map(id, opt.param_groups[0]["params"])):
        raise ValueError("Model parameters must follow optimizer order")
    val_ce = 0.0
    gv = 0.0
    for batch in valid:
        loss = _ce(model(batch[:, :-1]), batch).double().mean()
        val_ce += loss.item() / len(valid)
        gv = gv + _flat(torch.autograd.grad(loss, params)) / len(valid)
    norm = gv.norm().item()
    rows = {arm: [] for arm in ARMS}
    for batch in train:
        logits = model(batch[:, :-1])
        for arm in ARMS:
            loss = dense_loss(logits, batch[:, 1:], arm)
            grads = torch.autograd.grad(loss, params, retain_graph=arm != ARMS[-1])
            g = _flat(grads)
            delta = adamw_delta(opt, grads)
            dot = gv.dot(g).item()
            scale = norm * g.norm().item()
            rows[arm].append(
                dict(
                    dot=dot,
                    cosine=dot / scale if scale else None,
                    predicted_gain=-gv.dot(_flat(delta)).item(),
                    observed_gain=val_ce - _after(model, delta, valid),
                )
            )
    return dict(val_ce=val_ce, val_grad_norm=norm, probes=rows)


def run(raw):
    if hashlib.sha256(raw).hexdigest() != CORPUS:
        raise ValueError("Expected the development Tiny Shakespeare byte file")
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8).long()
    split = len(data) * 9 // 10
    windows = data[:split].unfold(0, T + 1, 1)
    rng = torch.Generator().manual_seed(SEED)
    schedule = torch.randint(len(windows), (AT[-1], B), generator=rng)

    def subset(data):
        blocks = data.unfold(0, T + 1, T)
        index = torch.randperm(len(blocks), generator=rng)[: 8 * B].view(8, B)
        return blocks[index], (index * T).tolist()

    train, train_starts = subset(data[:split])
    valid, val_starts = subset(data[split:])
    torch.manual_seed(SEED)
    model = _Logits()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, fused=True)
    results = {}
    for step, starts in enumerate(schedule, 1):
        batch = windows[starts]
        opt.zero_grad(set_to_none=True)
        loss = _ce(model(batch[:, :-1]), batch).mean()
        loss.backward()
        opt.step()
        if step in AT:
            opt.zero_grad(set_to_none=True)
            report = diagnose(model, opt, train, valid)
            if not math.isfinite(report["val_ce"]):
                raise ArithmeticError("Nonfinite validation CE")
            results[step] = report
            print(f"Step {step}  validation subset CE {report['val_ce']:.6f}", flush=True)
    return dict(
        seed=SEED,
        corpus=CORPUS,
        torch=str(torch.__version__),
        precision="cpu-fp32",
        train_starts=train_starts,
        validation_starts=val_starts,
        diagnostics=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output file")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    blob = json.dumps(run(args.corpus.read_bytes()), allow_nan=False)
    with args.out.open("x", encoding="utf-8") as handle:
        handle.write(blob + "\n")
