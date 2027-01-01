"""Detached weights and proper scores for the byte-level research reference.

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
CAUSAL = {"CA05": 0.5, "CR05": -0.5}
PROJECTED = {"OR05", "ORN05", "OH05", "OB05"}
PROPER = (*BRIER, "PC1")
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
    *PROPER,
    *CAUSAL,
    "CU1",
    *sorted(PROJECTED),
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
def scale_weights(name, entropy, nll, vocab):
    """Match CE's logit-scale derivative. See docs/research/scale-control.md."""
    if name not in PROJECTED:
        raise ValueError("Expected a projected rule")
    if vocab == 1 or nll.numel() <= 1:
        return torch.ones_like(nll)
    d = nll - entropy
    d = d - d.mean()
    sign = d.sign()
    h = (entropy / math.log(vocab)).clamp(0, 1)
    if name == "OH05":
        x = h
    else:
        x = -(-nll).expm1()
        if name == "OB05":
            x = (1 - h) * x
    centered = x - x.mean()
    mad = d.abs().mean()
    eps = torch.finfo(mad.dtype).eps
    slope = (centered * d).mean() / mad.clamp_min(eps)
    correction = centered - slope * (sign - sign.mean())
    alpha = -0.5 if name == "ORN05" else 0.5
    w = 1 + alpha * correction / (1 + 2 * slope.abs())
    return torch.where(mad >= eps, w, torch.ones_like(w))


@torch.no_grad()
def weights(
    name: str,
    entropy: torch.Tensor | None,
    nll: torch.Tensor,
    vocab: int,
    window_size: int | None = None,
):
    """Detached weights for one population. Only CU1 keeps its raw mean."""
    if name == "CE":
        return torch.ones_like(nll)
    if name in CAUSAL:
        if type(window_size) is not int or window_size < 1 or nll.numel() % window_size:
            raise ValueError("Causal weights require complete windows of positive window_size.")
        if window_size <= 2 or vocab == 1:
            return torch.ones_like(nll)
        # Each eligible prediction transfers mass between its next two successors.
        # Pad before differencing so no transfer can cross a model window.
        eligible = nll.reshape(-1, window_size)[:, :-2]
        signal = eligible / (eligible + math.log(vocab))
        delta = torch.nn.functional.pad(signal, (2, 1)).diff(dim=-1)
        return (1 + CAUSAL[name] * delta).reshape_as(nll)
    if entropy is None:
        raise ValueError(f"Missing entropy for {name!r}.")
    if name in PROJECTED:
        return scale_weights(name, entropy, nll, vocab)
    h = entropy.clamp(0.0, math.log(vocab))
    if name == "CU1":
        return 2 - h / math.log(vocab) if vocab > 1 else torch.ones_like(nll)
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
    if name == "PC1":
        if lp.size(-1) == 1:
            return nll.mean()
        # Both entropy terms must participate in differentiation.
        log_v = math.log(lp.size(-1))
        entropy = -(lp.exp() * lp).sum(-1)
        return ((2 - entropy / log_v) * nll + entropy.square() / (2 * log_v)).mean()
    if name in CAUSAL:
        w = weights(name, None, nll, lp.size(-1), window_size=logits.size(1))
        return (nll * w).mean()
    with torch.no_grad():
        entropy = -(lp.exp() * lp).sum(-1)
        w = weights(name, entropy, nll, lp.size(-1))
    return (nll * w).mean()
