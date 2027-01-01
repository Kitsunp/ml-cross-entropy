"""Separate event and identity prediction in the frozen byte exposure study.

Run from the repository root with PYTHONPATH=. and a local 10 MiB byte file.
The evaluator and these dense scores are intentionally outside the CCE package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn.functional import pad

from benchmark.mile_tail import TAIL_ARMS, tail_loss
from benchmark.mile_text import B, ByteLM, D, T, V
from benchmark.mile_variants import dense_loss

SEEDS = (911, 967, 1009, 1087)
ARMS = ("CE", "M1", "F2", *TAIL_ARMS, "ET05", "CW05", "SA05", "MG1", "MGN05")
STEPS = 4604
CORPUS = "cbb5fd6e62dbcc02229fbe206b6dce49936f3ed32dd4c46762cf41b1fa59b802"
TRAIN_BYTES = 9 << 20


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def source_digest() -> str:
    base = Path(__file__).resolve().parent
    files = ("mile_text", "mile_variants", "mile_tail", "mile_partition")
    return digest(
        b"".join((base / (f + ".py")).read_bytes().replace(b"\r\n", b"\n") for f in files)
    )


def window_order(n: int, schedule: str, seed: int) -> tuple[torch.Tensor, int]:
    """One fixed split. Each of the four repeated arms sees a different quarter."""
    if n < 4 or n % 4 or schedule not in ("repeat", "broad") or seed not in SEEDS:
        raise ValueError("Use four equal quarters and a registered seed and schedule.")
    order = torch.randperm(n, generator=torch.Generator().manual_seed(410))
    gen = torch.Generator().manual_seed(seed)
    if schedule == "broad":
        return order[torch.randperm(n, generator=gen)], -1
    quarter = SEEDS.index(seed)
    subset = order.chunk(4)[quarter]
    return torch.cat([subset[torch.randperm(n // 4, generator=gen)] for _ in range(4)]), quarter


def entry_mask(inputs, tail):
    """True for rows whose previous two input IDs move from head to tail."""
    seen = tail[inputs]
    return pad(~seen[:, :-1] & seen[:, 1:], (1, 0))


def prepare(train, schedule, seed, steps=STEPS):
    """Fit all metadata on the exact training windows before loading the GPU."""
    ids, quarter = window_order(steps * B, schedule, seed)
    n = ids.numel() if quarter < 0 else ids.numel() // 4
    windows = train.unfold(0, T + 1, T)
    if len(windows) < len(ids):
        raise ValueError("Not enough complete windows for this budget.")
    chosen = windows[ids[:n]].long()
    counts = torch.bincount(chosen[:, 1:].reshape(-1), minlength=V)
    ranked = counts.argsort(descending=True, stable=True)
    before = counts[ranked].cumsum(0) - counts[ranked]
    tail = torch.empty(V, dtype=torch.bool)
    tail[ranked] = before * 5 >= counts.sum() * 4
    membership = tail[chosen[:, 1:]]
    if not (membership.any() and (~membership).any()):
        raise ValueError("Both frequency groups must contain observed targets.")
    rho = entry_mask(chosen[:, :-1], tail)[:, 1:].double().mean()
    plan = dict(
        order=digest(ids.numpy().tobytes()),
        tail=digest(tail.numpy().tobytes()),
        rho=float(rho),
        unique_windows=n,
        quarter=quarter,
    )
    return windows[ids].reshape(steps, B, T + 1), tail, plan


def score(arm, logits, batch, tail, rho):
    inputs, labels = batch[:, :-1], batch[:, 1:]
    if arm in ("CE", "M1", "F2"):
        return dense_loss(logits, labels, arm)
    if arm in TAIL_ARMS or arm == "SA05":
        if arm == "SA05":
            inputs, arm = inputs.roll(1, dims=0), "RA05"
        return tail_loss(arm, logits, labels, tail, inputs=inputs, rho=rho)
    z = logits if logits.dtype == torch.float64 else logits.float()
    lp = z.log_softmax(-1)
    log_q = lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    if arm in ("MG1", "MGN05"):
        u = 1.0 if arm == "MG1" else -0.5
        return (-log_q + torch.log1p(u * log_q.exp()) - math.log1p(u)).mean()
    a = 1 + 0.5 * tail[labels].to(z.dtype)
    if arm == "CW05":
        return (-a * log_q).mean()
    if arm != "ET05":
        raise ValueError(f"Unregistered rule {arm!r}")
    # PT05 - CT05 = a_y log(A / a_y) - (a_y-1) log m. T is nonempty.
    lm = lp.masked_fill(~tail, -torch.inf).logsumexp(-1)
    return (-log_q + a * (torch.log1p(0.5 * lm.exp()) - a.log()) - (a - 1) * lm).mean()


def components(logits, batch, tail, inverse=False):
    """Per-target columns for exact aggregation, without a fit on validation."""
    lp = logits.log_softmax(-1)
    y = batch[:, 1:]
    loss = -lp.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    lt = lp.masked_fill(~tail, -torch.inf).logsumexp(-1)
    lc = lp.masked_fill(tail, -torch.inf).logsumexp(-1)
    is_tail = tail[y]
    event = -torch.where(is_tail, lt, lc)
    best, guess = lp.max(-1)
    inv = loss
    if inverse:
        # This untuned inverse is derived for raw F2 gradients in expectation.
        log_a = torch.log(3 - 2 * lp.exp())
        inv = loss + log_a.gather(-1, y.unsqueeze(-1)).squeeze(-1) + (lp - log_a).logsumexp(-1)
    metrics = torch.stack(
        [loss, event, loss - event, best.exp(), guess == y, lt.exp(), inv], dim=-1
    )
    masks = torch.stack([~is_tail, is_tail, entry_mask(batch[:, :-1], tail)], dim=-1)
    return metrics.reshape(-1, 7), masks.reshape(-1, 3)


@torch.no_grad()
def evaluate(model, data, tail, inverse, chunk=64):
    """Visit the last partial window independently. Accumulate sums in FP64."""
    model.eval()
    n = len(data) - 1
    stops = n // T * T
    windows = list(data.unfold(0, T + 1, T).split(chunk)) if stops else []
    if stops < n:
        windows.append(data[stops:].unsqueeze(0))
    parts = []
    for batch in windows:
        z = model.head(model(batch[:, :-1]))
        rows, masks = components(z, batch, tail, inverse)
        # Small reductions by bin avoid holding all [targets, V] rows at once.
        mask64 = masks.double()
        totals = torch.cat((mask64.sum(0)[:, None], mask64.T @ rows[:, :3].double()), 1)
        parts.append(torch.cat((rows.double().sum(0), totals.flatten())))
        del z
    sums = torch.stack(parts).sum(0).cpu()
    if not torch.isfinite(sums).all():
        raise ArithmeticError("Nonfinite validation score")
    ce, event, within, confidence, accuracy, mass, inv2 = (sums[:7] / n).tolist()
    bins = {}
    for name, stat in zip(("head", "tail", "entry"), sums[7:].reshape(3, 4)):
        count = int(stat[0])
        if count <= 0:
            raise ValueError(f"Empty validation subset {name!r}")
        values = (stat[1:] / count).tolist()
        bins[name] = dict(n=count, ce=values[0], event=values[1], within=values[2])
    assert bins["head"]["n"] + bins["tail"]["n"] == n
    model.train()
    return dict(
        n=n,
        ce=ce,
        event=event,
        within=within,
        accuracy=accuracy,
        confidence=confidence,
        p_tail=mass,
        inv2_ce=inv2 if inverse else None,
        bins=bins,
    )


def trial(arm, seed, batches, validation, tail, rho):
    torch.manual_seed(seed)
    model = ByteLM().cuda()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=0.01, fused=True, capturable=True
    )
    static = torch.empty_like(batches[0])

    def update(batch):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.head(model(batch[:, :-1]))
            loss = score(arm, logits, batch, tail, rho)
        loss.backward()
        optimizer.step()

    graph = None
    records = {}
    for step, batch in enumerate(batches, 1):
        if step <= 4:
            update(batch)
        else:
            static.copy_(batch)
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    update(static)
            graph.replay()
        if step in (len(batches) // 4, len(batches) // 2, len(batches)):
            records[str(step)] = evaluate(model, validation, tail, arm == "F2")
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument(
        "--schedules", nargs="+", choices=("broad", "repeat"), default=("broad", "repeat")
    )
    parser.add_argument(
        "--smoke", action="store_true", help="Eight steps, excluded from protocol 4."
    )
    args = parser.parse_args()
    raw = args.corpus.read_bytes()
    if digest(raw) != CORPUS:
        parser.error("This protocol requires the frozen TinyStories prefix.")
    data = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    validation = data[TRAIN_BYTES:].long().cuda()
    steps = 8 if args.smoke else STEPS
    if args.smoke:
        validation = validation[: 4 * T + 24]
    args.out.mkdir(exist_ok=True, parents=True)
    env = dict(
        source=source_digest(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
    )
    for seed in args.seeds:
        for schedule in args.schedules:
            batches, tail, plan = prepare(data[:TRAIN_BYTES], schedule, seed, steps)
            batches, tail = batches.cuda().long(), tail.cuda()
            rho = torch.tensor(plan["rho"], device="cuda")
            for arm in args.arms:
                design = dict(
                    protocol=0 if args.smoke else 4,
                    corpus=CORPUS,
                    train_bytes=TRAIN_BYTES,
                    engine="dense",
                    impl="dense-autograd",
                    shape=[B, T, D, V],
                    steps=steps,
                    lr=0.001,
                    optimizer="AdamW-fused-0.01",
                    model="ByteLM-v1",
                    precision="bf16",
                    arm=arm,
                    seed=seed,
                    schedule=schedule,
                )
                key = digest(json.dumps(design, sort_keys=True, separators=(",", ":")).encode())
                path = args.out / (key + ".json")
                if path.exists():
                    old = json.loads(path.read_text())
                    if (
                        old["key"] != key
                        or old["design"] != design
                        or old["plan"] != plan
                        or old["env"]["source"] != env["source"]
                        or set(old["scores"]) != {str(s) for s in (steps // 4, steps // 2, steps)}
                    ):
                        raise ValueError("Conflicting saved trial. Keep distinct sources separate.")
                    print("Recorded", schedule, seed, arm, flush=True)
                    continue
                print("Running", schedule, seed, arm, flush=True)
                scores = trial(arm, seed, batches, validation, tail, rho)
                row = dict(key=key, design=design, plan=plan, env=env, scores=scores)
                blob = json.dumps(row, allow_nan=False)
                with path.open("x", encoding="utf-8") as f:
                    f.write(blob + "\n")
                print("Completed", [round(s["ce"], 6) for s in scores.values()], flush=True)


if __name__ == "__main__":
    main()
