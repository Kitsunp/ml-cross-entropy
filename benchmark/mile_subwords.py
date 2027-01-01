"""Subword transfer check for the predeclared CE, M1, F2 and R2 comparison.

Run with PYTHONPATH=. from the candidate checkout. Prepare the local streams
with benchmark/mile_bpe_data.py first. No test partition is used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import cut_cross_entropy as cce

if __package__:
    from .mile_variants import native_options, weights
else:
    from mile_variants import native_options, weights

B, T, D, V, LAYERS, HEADS = 4, 256, 256, 8192, 4, 4
STEPS = 28160
CHECKPOINTS = (880, 3520, 7040, 14080, 21120, STEPS)
SEEDS = (487, 541, 607, 661, 719, 787)
ARMS = ("CE", "M1", "F2", "R2")
IMPL = "cce_kahan_full_c"
PEAK_LR = 0.0006
CORPUS = "b215155d0845b2499f534a285474023102b39ca70a586b69b51849f64f04316f"
SHARDS = {
    "train": "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
    "valid": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
}


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 3 * width))
        self.out = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x):
        batch, steps, width = x.shape
        q, k, v = (
            self.qkv(x)
            .view(batch, steps, 3, self.heads, width // self.heads)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        x = x + self.out(attn.transpose(1, 2).reshape(batch, steps, width))
        return x + self.ff(x)


class SubwordLM(nn.Module):
    def __init__(self, vocab=V, length=T, width=D, layers=LAYERS, heads=HEADS):
        super().__init__()
        self.token = nn.Embedding(vocab, width)
        self.position = nn.Parameter(torch.zeros(length, width))
        self.blocks = nn.Sequential(
            *(Block(width, heads) for _ in range(layers)), nn.LayerNorm(width)
        )
        self.head = nn.Linear(width, vocab, bias=False)

    def forward(self, ids):
        return self.blocks(self.token(ids) + self.position[: ids.size(1)])


def rate(step):
    """One-based index of the update that receives this learning rate."""
    if not 1 <= step <= STEPS:
        raise ValueError("Invalid schedule index.")
    if step <= 440:
        return PEAK_LR * step / 440
    phase = (step - 440) / (STEPS - 440)
    return PEAK_LR * (0.55 + 0.45 * math.cos(math.pi * phase))


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def streams(root):
    meta = json.loads((root / "manifest.json").read_text())
    if meta["format"] != "uint16-le" or meta["fit_rows"] != 100000 or meta["vocab"] != V:
        raise ValueError("This study requires the registered WikiText BPE fit.")
    if _file_sha(root / "tokenizer.json") != meta["tokenizer"]["sha256"]:
        raise ValueError("Tokenizer checksum mismatch.")
    values = {}
    for name, expected in SHARDS.items():
        path = root / (name + ".bin")
        spec = meta[name]
        if spec["parquet_sha256"] != expected or _file_sha(path) != spec["sha256"]:
            raise ValueError(f"Unexpected source or encoded data for {name}.")
        ids = np.memmap(path, dtype="<u2", mode="r")
        if ids.size != spec["tokens"] or ids.size <= T or ids.max() >= V:
            raise ValueError(f"Invalid {name} stream.")
        values[name] = ids
    return meta, values["train"], values["valid"]


def corpus_id(meta):
    identity = digest({k: meta[k]["sha256"] for k in ("train", "valid", "tokenizer")})
    if identity != CORPUS:
        raise ValueError("Encoded splits or BPE differ from the registered subword experiment.")
    return identity


def sampling_plan(tokens, seed, *, steps=STEPS, batch=B, length=T):
    """Each input window shares one boundary byte/ID but no targets with its neighbor."""
    n = (len(tokens) - 1) // length
    if steps * batch > n:
        raise ValueError("Not enough distinct targets for this budget.")
    order = np.random.Generator(np.random.PCG64(seed)).permutation(n)[: steps * batch]
    windows = np.lib.stride_tricks.sliding_window_view(tokens, length + 1)[::length]
    return torch.from_numpy(windows[order].reshape(steps, batch, length + 1).astype(np.int32))


def training_bins(train, vocab=V):
    counts = np.zeros(vocab, dtype=np.int64)
    for i in range(0, len(train), 1 << 20):
        counts += np.bincount(train[i : i + (1 << 20)], minlength=vocab)
    idx = (-counts).argsort(kind="stable")
    before = (counts[idx].cumsum() - counts[idx]) / len(train)
    freq = np.empty(vocab, dtype=np.int64)
    freq[idx] = (before >= 0.8).astype(np.int64) + (before >= 0.95)
    return torch.from_numpy(freq)


@torch.no_grad()
def evaluate(model, valid, bins, arm, *, length=T, batch_size=B):
    """Use ordinary FP32 validation logits. Never evaluate the training objective as PPL."""
    model.eval()
    n = valid.numel() - 1
    full = n // length * length
    batches = list(valid.unfold(0, length + 1, length).split(batch_size)) if full else []
    if full != n:
        batches.append(valid[full:][None])
    tiles = []
    for batch in batches:
        y = batch[:, 1:].long().flatten()
        lp = model.head(model(batch[:, :-1])).flatten(0, 1).float().log_softmax(-1)
        loss = -lp.gather(1, y[:, None]).flatten()
        p = lp.exp()
        entropy = -(p * lp).sum(-1)
        top, idx = p.max(-1)
        # All consumers of p above are done. Accumulate squared residuals
        # directly, avoiding cancellation on nearly deterministic targets.
        p.scatter_(1, y[:, None], (-loss).expm1()[:, None])
        brier = p.square_().sum(-1)
        w = weights(arm, entropy, loss, lp.size(-1))
        tiles.append(torch.stack((loss, entropy, idx.eq(y).float(), top, w, brier), 1))
        del p, lp
    rows = torch.cat(tiles).cpu().double()
    model.train()
    if len(rows) != n or not torch.isfinite(rows).all():
        raise ArithmeticError("Invalid or incomplete validation predictions.")
    ce, h, correct, confidence, w, brier = rows.unbind(1)
    calibration_bin = (confidence * 10).long().clamp_max(9)
    gap = confidence - correct
    ece = sum(gap[calibration_bin == i].sum().abs().item() for i in range(10)) / n
    out = dict(
        n=n,
        ce=ce.mean().item(),
        entropy=h.mean().item(),
        accuracy=correct.mean().item(),
        confidence=confidence.mean().item(),
        brier=brier.mean().item(),
        ece10=ece,
        ess_fraction=(w.mean().square() / w.square().mean()).item(),
        squared_logit_grad_ratio=(
            ((brier * w.square()).sum() / brier.sum()).item() if brier.sum() > 0 else None
        ),
    )
    # This protocol bins the preceding subword by its training frequency,
    # separately from the target. The byte experiment uses conditional entropy.
    ids = valid.cpu().long()
    for name, which in (("frequency", ids[1:]), ("context", ids[:-1])):
        group = bins[which]
        parts = []
        for i in range(3):
            keep = group == i
            count = int(keep.sum())
            parts.append(
                [count, ce[keep].mean().item(), w[keep].mean().item()] if count else [0, None, None]
            )
        out[name] = parts
    return out


def trial(batches, valid, bins, seed, arm):
    torch.manual_seed(seed)
    model = SubwordLM().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.1, fused=True)
    opts = native_options(arm)
    scores, profile = {}, {}
    first = 129
    for step in range(1, STEPS + 1):
        if step == first:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
        batch = batches[step - 1]
        opt.param_groups[0]["lr"] = rate(step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model(batch[:, :-1])
            loss = cce.linear_cross_entropy(h, model.head.weight, batch[:, 1:], impl=IMPL, **opts)
        loss.backward()
        opt.step()
        if step in CHECKPOINTS:
            torch.cuda.synchronize()
            seconds = time.perf_counter() - start
            profile[str(step)] = dict(
                start=first,
                end=step,
                seconds=seconds,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                tokens_per_second=(step - first + 1) * B * T / seconds,
                last_training_loss=loss.detach().item(),
            )
            scores[str(step)] = evaluate(model, valid, bins, arm)
            print(arm, seed, step, round(scores[str(step)]["ce"], 6), flush=True)
            first = step + 1
    return scores, profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if Path(cce.__file__).resolve().parent != root / "cut_cross_entropy":
        raise RuntimeError("Wrong checkout imported.")
    meta, train, valid = streams(args.data)
    corpus = corpus_id(meta)
    bins = training_bins(train)
    valid = torch.from_numpy(valid.astype(np.int64)).cuda()
    args.out.mkdir(parents=True, exist_ok=True)
    files = [Path(__file__), root / "benchmark" / "mile_variants.py"]
    files.extend(sorted((root / "cut_cross_entropy").rglob("*.py")))
    info = dict(
        source=hashlib.sha256(
            b"".join(f.read_bytes().replace(b"\r\n", b"\n") for f in files)
        ).hexdigest(),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        numpy=np.__version__,
    )
    setup = dict(
        protocol=2,
        corpus=corpus,
        train_bytes=meta["train"]["text_bytes"],
        train_subwords=meta["train"]["tokens"],
        engine="cce",
        impl=IMPL,
        shape=[B, T, D, V],
        steps=STEPS,
        lr=PEAK_LR,
        optimizer="AdamW-fused-0.1-warmup440-cosine10pct",
        model="SubwordLM-v1",
        precision="bf16",
        context_binning="previous frequency mass 80/95",
    )
    for seed in args.seeds:
        batches = None
        # Rotate the order across seeds. Timing here is secondary to paired AB/BA controls.
        offset = SEEDS.index(seed) % len(args.arms)
        for arm in args.arms[offset:] + args.arms[:offset]:
            design = dict(setup, arm=arm, seed=seed)
            key = digest(design)
            path = args.out / (key + ".json")
            if path.exists():
                prior = json.loads(path.read_text())
                if (
                    prior["design"] != design
                    or prior["env"] != info
                    or set(prior["scores"]) != set(map(str, CHECKPOINTS))
                ):
                    raise ValueError(
                        "Conflicting study entry. Use an independent replication folder."
                    )
                print("Recorded", arm, seed, key[:10], flush=True)
                continue
            if batches is None:
                batches = sampling_plan(train, seed).cuda()
            scores, profile = trial(batches, valid, bins, seed, arm)
            row = dict(key=key, design=design, env=info, scores=scores, training=profile)
            data = json.dumps(row, allow_nan=False)
            with path.open("x", encoding="utf-8") as f:
                f.write(data + "\n")
        del batches


if __name__ == "__main__":
    main()
