"""Detached scores used only by the byte-level research reference.

The formula IDs in docs/research/formulations.md are stable. Register a new
ID before changing a score. This file is never imported by the package.
"""

from __future__ import annotations

import math

import torch

ENTROPY = {
    "CE": (None, 0.0),
    "M05": (0.5, 0.0),
    "M1": (1.0, 0.0),
    "M16": (16.0, 0.0),
    "E16": (16.0, 0.8),
}
RESIDUAL = {"F2": "target_residual", "R2": "confidence_residual"}
NATIVE = (*ENTROPY, *RESIDUAL)
BRIER = {"B01": 0.05, "B1": 0.5, "PB2": -1.0 / 3.0}
RECIPES = (
    *ENTROPY,
    "I05",
    "I1",
    "C1",
    "R1",
    "R2",
    "P1",
    "Q1",
    "Q2",
    "S1",
    "F05",
    "F1",
    "F2",
    "D2",
    "L2",
    "R4",
    "H1",
    *BRIER,
)


def native_options(name: str) -> dict:
    if name in RESIDUAL:
        return {"mile_enabled": True, "mile_rule": RESIDUAL[name]}
    gamma, floor = ENTROPY[name]
    return {
        "mile_enabled": gamma is not None,
        "mile_gamma": 1.0 if gamma is None else gamma,
        "mile_min_ess_fraction": floor,
    }


@torch.no_grad()
def weights(name: str, entropy: torch.Tensor, nll: torch.Tensor, vocab: int):
    """Reference for one nonempty population. Return weights with mean one."""
    if name == "CE":
        return torch.ones_like(nll)
    h = entropy.clamp(0.0, math.log(vocab))
    if name in ENTROPY:
        gamma, floor = ENTROPY[name]
        score = (gamma * h.log1p()).softmax(dim=0) * h.numel()
        if floor:
            budget = (1.0 - floor) / floor
            scale = (budget / (score - 1).square().mean().clamp_min(budget)).sqrt()
            score = 1.0 + scale * (score - 1.0)
        return score
    if name == "I05":
        raw = torch.rsqrt(1 + h)
    elif name == "I1":
        raw = (1 + h).reciprocal()
    elif name == "C1":
        raw = 2 - h / math.log(vocab)
    elif name in ("R1", "R2"):
        raw = 1 + (1 if name == "R1" else 2) * (1 - h / math.log(vocab)) * -(-nll).expm1()
    elif name == "P1":
        q = (-nll).exp()
        raw = 1 + 4 * q * (1 - q)
    elif name in ("Q1", "Q2"):
        raw = 1 + (1 if name == "Q1" else 2) * (-nll).exp()
    elif name == "S1":
        raw = 1 + (h / (1 + h)) * (1 - h / math.log(vocab))
    elif name in ("F05", "F1", "F2"):
        raw = 1 + {"F05": 0.5, "F1": 1.0, "F2": 2.0}[name] * -(-nll).expm1()
    elif name == "D2":
        raw = 1 + 2 * -(-nll).expm1() / (1 + h)
    elif name == "L2":
        raw = 1 + 2 * -(-nll).expm1() / (1 + nll)
    elif name == "R4":
        raw = 1 + 4 * (1 - h / math.log(vocab)) * -(-nll).expm1()
    elif name == "H1":
        raw = 1 + (1 - h / math.log(vocab)) * (-nll).expm1().square()
    else:
        raise ValueError(f"Unknown score {name!r}.")
    return raw / raw.mean()


def dense_loss(logits: torch.Tensor, targets: torch.Tensor, name: str):
    """Small-vocabulary screen only. Production must never use this dense path."""
    lp = logits.flatten(0, 1).float().log_softmax(-1)
    nll = -lp.gather(1, targets.reshape(-1, 1)).flatten()
    if name in BRIER:
        # Proper-score controls. The distribution-wide moment must stay live.
        brier = 1 - 2 * (-nll).exp() + lp.exp().square().sum(-1)
        return (nll + BRIER[name] * brier).mean()
    with torch.no_grad():
        entropy = -(lp.exp() * lp).sum(-1)
        w = weights(name, entropy, nll, lp.size(-1))
    return (nll * w).mean()
