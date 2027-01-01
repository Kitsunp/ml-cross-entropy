"""Paired byte-level LM control. Run from the checkout with PYTHONPATH=. and a corpus path."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from cut_cross_entropy import linear_cross_entropy

B, T, D, V = 16, 128, 128, 256
ARMS = (("CE", None, 0.0), ("MiLe1", 1.0, 0.0), ("MiLe16", 16.0, 0.0), ("ESS16", 16.0, 0.8))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 3 * D))
        self.out = nn.Linear(D, D)
        self.ff = nn.Sequential(
            nn.LayerNorm(D), nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D)
        )

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, 4, D // 4).permute(2, 0, 3, 1, 4).unbind()
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
        x = x + self.out(attn.transpose(1, 2).reshape(b, t, D))
        return x + self.ff(x)


class ByteLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.token = nn.Embedding(V, D)
        self.position = nn.Parameter(torch.zeros(T, D))
        self.layers = nn.Sequential(Block(), Block(), nn.LayerNorm(D))
        self.head = nn.Linear(D, V, bias=False)

    def forward(self, x):
        return self.layers(self.token(x) + self.position[: x.size(1)])


@torch.no_grad()
def evaluate(model, validation):
    # FP32, one prediction for every held-out byte after the first context byte.
    # Keep the short final context separate so that no padding mask is needed.
    model.eval()
    n = len(validation) - 1
    full = n // T * T
    batches = list(validation.unfold(0, T + 1, T).split(B)) if full else []
    if full < n:
        batches.append(validation[full:].unsqueeze(0))
    total = validation.new_zeros((), dtype=torch.float64)
    fractions = []
    for window in batches:
        lp = model.head(model(window[:, :-1])).flatten(0, 1).log_softmax(-1)
        total += F.nll_loss(lp, window[:, 1:].reshape(-1), reduction="sum")
        # Counterfactual at gamma=16 for every model, not training-time activation.
        entropy = -(lp.exp() * lp).sum(-1)
        p = (16 * entropy.log1p()).softmax(0)
        fractions.append(1 / (p.numel() * p.square().sum()))
    ess = torch.stack(fractions)
    return dict(
        val_ce_nats=float(total / n),
        val_targets=n,
        val_batches=len(batches),
        val_mean_ess16_fraction=float(ess.mean()),
        val_fraction_ess16_below_08=float((ess < 0.8).float().mean()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--steps", type=int, default=220)
    parser.add_argument("--seeds", nargs="+", type=int, default=[17, 53, 91])
    args = parser.parse_args()
    raw = args.corpus.read_bytes()
    split = 9 * len(raw) // 10
    if args.steps < 1 or split <= T or len(raw) - split < 2:
        parser.error("Use positive steps and a corpus long enough for a full training context.")
    tokens = torch.tensor(list(raw), dtype=torch.long, device="cuda")
    windows = tokens[:split].unfold(0, T + 1, 1)
    metadata = dict(
        sha256=hashlib.sha256(raw).hexdigest(),
        train_bytes=split,
        steps=args.steps,
        torch=str(torch.__version__),
    )
    for seed in args.seeds:
        rng = torch.Generator().manual_seed(seed)
        starts = torch.randint(len(windows), (args.steps, B), generator=rng).cuda()
        schedule = windows[starts]
        for arm, gamma, rho in ARMS:
            torch.manual_seed(seed)
            model = ByteLM().cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, fused=True)
            for batch in schedule:
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    h = model(batch[:, :-1])
                    loss = linear_cross_entropy(
                        h,
                        model.head.weight,
                        batch[:, 1:],
                        impl="cce_kahan_full_c",
                        mile_enabled=gamma is not None,
                        mile_gamma=gamma if gamma is not None else 1.0,
                        mile_min_ess_fraction=rho,
                    )
                loss.backward()
                opt.step()
            row = dict(metadata, seed=seed, arm=arm, **evaluate(model, tokens[split:]))
            print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
