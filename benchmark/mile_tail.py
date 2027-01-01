"""Dense research scores for a fixed split of frequent and infrequent tokens.

Use tail = groups(train)[0] > 0 from mile_study, fitted once on training data.
These CPU or small-vocabulary GPU references do not change the CCE kernels.
"""

from __future__ import annotations

import torch
from torch.nn.functional import pad

TAIL_ARMS = ("PT05", "CT05", "RA05")


def _check_ids(ids: torch.Tensor, tail: torch.Tensor, ndim: int) -> None:
    if tail.ndim != 1 or tail.dtype != torch.bool or tail.numel() == 0:
        raise ValueError("tail must be a nonempty [V] boolean tensor.")
    if ids.ndim != ndim or ids.numel() == 0 or ids.dtype != torch.long:
        raise ValueError(f"Expected nonempty {ndim}D long token IDs.")
    if ids.device != tail.device:
        raise ValueError("Token IDs and tail must be on the same device.")


@torch.no_grad()
def entry_rate(train: torch.Tensor, tail: torch.Tensor) -> torch.Tensor:
    """Freeze the C -> T rate among prefixes with a following target, before training."""
    _check_ids(train, tail, 1)
    if train.numel() < 3:
        raise ValueError("An entry rate requires at least three training tokens.")
    seen = tail[train[:-1]]
    return (~seen[:-1] & seen[1:]).double().mean()


@torch.no_grad()
def entry_weights(
    inputs: torch.Tensor,
    tail: torch.Tensor,
    rho: torch.Tensor | float,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """RA05 weights for aligned causal input windows [B,T]. The first is always one."""
    _check_ids(inputs, tail, 2)
    if isinstance(rho, torch.Tensor):
        if rho.ndim != 0 or rho.device != inputs.device or not rho.is_floating_point():
            raise ValueError("rho must be a floating-point scalar on the input device.")
        rho = rho.to(dtype)
    elif not isinstance(rho, (int, float)) or not 0 <= rho <= 1:
        raise ValueError("rho must be the fixed training entry rate in [0, 1].")
    seen = tail[inputs]
    entered = ~seen[:, :-1] & seen[:, 1:]
    return 1 + 0.5 * pad(entered.to(dtype) - rho, (1, 0))


def tail_loss(
    arm: str,
    logits: torch.Tensor,
    targets: torch.Tensor,
    tail: torch.Tensor,
    *,
    inputs: torch.Tensor | None = None,
    rho: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Mean training score over dense, unpadded windows, using FP32 or FP64.

    logits [B,T,V] predicts the already shifted long targets [B,T]. Use valid
    token IDs only, and a fixed boolean tail [V] on the same device. For RA05
    inputs = batch[:, :-1], targets = batch[:, 1:] and rho = entry_rate(train, tail).
    Do not renormalize by sampled weights or modify logits at evaluation.
    """
    if arm not in TAIL_ARMS:
        raise ValueError(f"Unknown tail score {arm!r}.")
    _check_ids(targets, tail, 2)
    if logits.shape != (*targets.shape, tail.numel()) or not logits.is_floating_point():
        raise ValueError("Expected floating logits [B,T,V] matching targets [B,T] and tail [V].")
    if logits.device != targets.device:
        raise ValueError("Logits and targets must be on the same device.")
    z = logits if logits.dtype == torch.float64 else logits.float()
    y = targets.unsqueeze(-1)
    if arm == "PT05":
        # The same factor is used inside and outside the logarithmic score.
        a = 1 + 0.5 * tail.to(z.dtype)
        lp = (z + a.log()).log_softmax(-1)
        return -(a[targets] * lp.gather(-1, y).squeeze(-1)).mean()

    nll = -z.log_softmax(-1).gather(-1, y).squeeze(-1)
    if arm == "CT05":
        # No variable-size indexing. Head rows remain finite even for an empty
        # tail. Normalize in log space locally, before any global underflow.
        inside = tail[targets]
        local = z.masked_fill(inside.unsqueeze(-1) & ~tail, -torch.inf)
        conditional = -local.log_softmax(-1).gather(-1, y).squeeze(-1)
        return (nll + 0.5 * torch.where(inside, conditional, 0.0)).mean()

    if inputs is None or inputs.shape != targets.shape or rho is None:
        raise ValueError("RA05 requires aligned inputs [B,T] and a fixed training rate rho.")
    return (nll * entry_weights(inputs, tail, rho, dtype=z.dtype)).mean()
