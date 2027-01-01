"""Shared benchmark-only initialization and post-measurement JTok diagnostics."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


def direct_coefficients(
    experts: int, modes: int, d_seed: int, knots: int, dtype: torch.dtype, fixture: str
) -> torch.Tensor:
    """Keep all other draws identical between near-one and historical inputs."""
    if fixture not in ("signal", "legacy"):
        raise ValueError("Expected signal or legacy spline fixture")
    noise = torch.randn(experts, modes, d_seed, knots, dtype=dtype)
    return 1 + 0.1 * noise if fixture == "signal" else noise * 0.15


def gradient_health(model: nn.Module, valid_mask: torch.Tensor) -> dict[str, Any]:
    """Read the last gradients on CPU after timing and peak counters are frozen."""
    if not model.training or not len(model.layers):
        return {"status": "not_measured", "layers": []}
    valid = int(valid_mask.detach().cpu().count_nonzero())
    layers = []
    states = set()
    for block in model.layers:
        row = {}
        for name in ("spline_coeff", "W_out"):
            grad = getattr(block, name).grad
            if grad is None:
                row[name] = None
                states.add("missing_gradient")
                continue
            values = grad.detach().cpu().float()
            finite = torch.isfinite(values)
            bad = int((~finite).sum())
            nonzero = int((finite & values.ne(0)).sum())
            row[name] = dict(
                elements=values.numel(),
                nonzero=nonzero,
                nonfinite=bad,
                max_abs=None if bad else float(values.abs().max()),
            )
            states.add("nonfinite" if bad else "active" if nonzero else "dead_surface")
        layers.append(row)
    if "nonfinite" in states:
        status = "nonfinite"
    elif not valid:
        status = "no_valid_tokens"
    elif "missing_gradient" in states:
        status = "missing_gradient"
    else:
        status = next(iter(states)) if len(states) == 1 else "partial_signal"
    return {"status": status, "valid_tokens": valid, "layers": layers}
