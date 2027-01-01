# Copyright (C) 2026. Experimental MiLe reference implementation.
"""Exact, bounded-memory reference implementation of MiLe loss.

This validation implementation processes one vocabulary chunk at a time and
recomputes those blocks in backward. The production kernels live in cce_mile.py.
"""

from __future__ import annotations

import math

import torch

from cut_cross_entropy.constants import IGNORE_INDEX
from cut_cross_entropy.training_notices import _announce_mile


def _validate_residual_rule(
    rule: str, enabled: bool, gamma: float, min_ess_fraction: float, patch: bool
) -> None:
    if rule not in ("target_residual", "confidence_residual"):
        raise ValueError(f"Unknown mile_rule {rule!r}.")
    if not enabled or patch:
        raise ValueError("Residual mile_rule requires token-level CCE with mile_enabled=True.")
    if gamma != 1.0 or min_ess_fraction != 0.0:
        raise ValueError("Residual mile_rule requires mile_gamma=1 and mile_min_ess_fraction=0.")


def _population_weights(
    log_base: torch.Tensor, members: torch.Tensor, gamma: float, min_ess_fraction: float
) -> torch.Tensor:
    """Unit-mean weights on members, zero elsewhere. Empty populations are neutral."""
    selected = torch.where(members, log_base, 0.0)
    raw = torch.where(members, ((selected - selected.amax()) * gamma).exp(), 0.0)
    count = members.sum().float()
    weights = raw * (count / raw.sum().clamp_min(1.0))
    if min_ess_fraction == 1.0:
        return members.float()
    if min_ess_fraction > 0:
        uniform = members.float()
        variance = (weights - uniform).square().sum() / count.clamp_min(1.0)
        budget = (1.0 - min_ess_fraction) / min_ess_fraction
        alpha = (budget / variance.clamp_min(budget)).sqrt()
        weights = alpha * weights + (1 - alpha) * uniform
    return weights


class _ChunkedMiLeFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        e: torch.Tensor,
        c: torch.Tensor,
        targets: torch.Tensor,
        bias: torch.Tensor | None,
        gamma: float,
        chunk_size: int,
        group_mask: torch.Tensor | None,
        min_ess_fraction: float,
        mean_reduction: bool,
        rule: str,
    ) -> torch.Tensor:
        e32 = e.float()
        c32 = c.float()
        token_count = e.size(0)

        running_max = e32.new_full((token_count,), -torch.inf)
        running_sum = e32.new_zeros(token_count)
        running_moment = e32.new_zeros(token_count)
        correct_logit = e32.new_zeros(token_count)

        for start in range(0, c.size(0), chunk_size):
            stop = min(start + chunk_size, c.size(0))
            logits = e32 @ c32[start:stop].T
            if bias is not None:
                logits = logits + bias[start:stop].float()

            # Gather before reusing the projection buffer for centered logits.
            index = (targets - start).clamp(0, stop - start - 1)
            candidate = logits.gather(1, index[:, None]).squeeze(1)
            correct_logit = torch.where(
                (targets >= start) & (targets < stop), candidate, correct_logit
            )
            block_max = logits.amax(dim=-1)
            new_max = torch.maximum(running_max, block_max)
            delta = running_max - new_max
            old_scale = torch.exp(delta)
            # A finite pair can subtract to -inf. Saturation here changes only
            # differences whose exponential has already underflowed to zero.
            centered = logits.sub_(new_max[:, None]).clamp_min_(torch.finfo(torch.float32).min)
            block_exp = torch.exp(centered)
            # Recenter the previous first moment *before* updating its normalizer.
            # The empty initial block has zero mass and a displacement of -inf.
            shifted = running_moment + torch.where(old_scale > 0, delta, 0.0) * running_sum
            block_moment = centered.mul_(block_exp).sum(-1)
            running_moment = shifted * old_scale + block_moment
            running_sum = running_sum * old_scale + block_exp.sum(dim=-1)
            running_max = new_max
            del logits, centered, block_exp

        log_sum = running_sum.log()
        entropy = (log_sum - running_moment / running_sum).clamp(0.0, math.log(c.size(0)))
        ctx.divisor = max(token_count, 1) if mean_reduction else 1
        if ctx.divisor > 1:
            # Halving is exact for normal FP32 values. Even opposite finite
            # extrema can now be subtracted before taking a representable mean.
            gap = 0.5 * running_max - 0.5 * correct_logit
            nll = gap * (2.0 / ctx.divisor) + log_sum / ctx.divisor
        else:
            nll = (running_max - correct_logit) + log_sum
        if not token_count or gamma == 0.0:
            weight = torch.ones_like(nll)
        else:
            if rule == "entropy":
                log_base = entropy.log1p()
            else:
                # This is the unscaled log posterior even under mean reduction.
                residual = -torch.expm1((correct_logit - running_max) - log_sum)
                if rule == "confidence_residual" and c.size(0) > 1:
                    residual *= 1.0 - entropy / math.log(c.size(0))
                log_base = torch.log1p(2.0 * residual)
            members = (
                group_mask if group_mask is not None else torch.ones_like(targets, dtype=torch.bool)
            )
            weight = _population_weights(log_base, members, gamma, min_ess_fraction)
            if group_mask is not None:
                weight += _population_weights(log_base, ~members, gamma, min_ess_fraction)
        losses = nll * weight

        saved_bias = bias if bias is not None else e.new_empty(0)
        ctx.save_for_backward(e, c, targets, saved_bias, running_max, log_sum, weight)
        ctx.has_bias = bias is not None
        ctx.chunk_size = chunk_size
        return losses

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        # Recompute the same FP32 logits even when backward is nested inside
        # an autocast region. scatter_add_ also requires matching source dtype.
        with torch.autocast(device_type=grad_output.device.type, enabled=False):
            return _ChunkedMiLeFunction._backward_fp32(ctx, grad_output)

    @staticmethod
    def _backward_fp32(ctx, grad_output: torch.Tensor):
        e, c, targets, saved_bias, running_max, log_sum, weight = ctx.saved_tensors
        bias = saved_bias if ctx.has_bias else None
        chunk_size = ctx.chunk_size

        e32 = e.float()
        c32 = c.float()
        grad_output = grad_output.float().reshape(-1, 1) / ctx.divisor
        row_gradient = weight.reshape(-1, 1) * grad_output

        grad_e32 = torch.zeros_like(e32) if ctx.needs_input_grad[0] else None
        grad_c32 = torch.zeros_like(c32) if ctx.needs_input_grad[1] else None
        grad_bias32 = (
            torch.zeros_like(saved_bias, dtype=torch.float32)
            if ctx.has_bias and ctx.needs_input_grad[3]
            else None
        )

        for start in range(0, c.size(0), chunk_size):
            stop = min(start + chunk_size, c.size(0))
            logits = e32 @ c32[start:stop].T
            if bias is not None:
                logits = logits + bias[start:stop].float()

            ce_grad = logits.sub_(running_max[:, None]).sub_(log_sum[:, None]).exp_()
            target_mask = (targets >= start) & (targets < stop)
            index = (targets - start).clamp(0, stop - start - 1)
            ce_grad.scatter_add_(1, index[:, None], -target_mask[:, None].float())

            mile_grad = ce_grad.mul_(row_gradient)

            if grad_e32 is not None:
                grad_e32.add_(mile_grad @ c32[start:stop])
            if grad_c32 is not None:
                grad_c32[start:stop] = mile_grad.T @ e32
            if grad_bias32 is not None:
                grad_bias32[start:stop] = mile_grad.sum(dim=0)
            del logits, ce_grad, mile_grad

        grad_e = grad_e32.to(e.dtype) if grad_e32 is not None else None
        grad_c = grad_c32.to(c.dtype) if grad_c32 is not None else None
        grad_bias = grad_bias32.to(saved_bias.dtype) if grad_bias32 is not None else None
        return grad_e, grad_c, None, grad_bias, None, None, None, None, None, None


def linear_mile_loss(
    e: torch.Tensor,
    c: torch.Tensor,
    targets: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    gamma: float = 1.0,
    ignore_index: int = IGNORE_INDEX,
    reduction: str = "mean",
    shift: bool | int = 0,
    chunk_size: int = 1024,
    group_mask: torch.Tensor | None = None,
    min_ess_fraction: float = 0.0,
    rule: str = "entropy",
) -> torch.Tensor:
    """Compute exact MiLe loss while bounding the materialized logit block.

    Default scores are ``(1 + H(p)) ** gamma``. Experimental ``target_residual``
    scores are ``1 + 2 (1 - p_y)``. ``confidence_residual`` additionally multiplies
    the residual by ``1 - H(p)/log(V)``. All scores are detached and normalized to
    mean one over the local valid targets in each population.
    Auxiliary statistics are O(tokens), while the temporary PyTorch logit
    block is O(tokens * chunk_size).

    A boolean ``group_mask`` follows input positions before shift. Normalize
    each nonempty population independently. A positive ``min_ess_fraction``
    projects its weights towards one to bound concentration. Invalid targets
    are excluded and an empty reduction returns differentiable zero. This
    reference excludes softcapping and vocabulary parallelism.
    """
    if rule != "entropy":
        _validate_residual_rule(rule, True, gamma, min_ess_fraction, False)
    if e.shape[:-1] != targets.shape:
        raise ValueError(
            f"Expected e.shape[:-1] == targets.shape, got {e.shape} and {targets.shape}."
        )
    if e.size(-1) != c.size(1):
        raise ValueError(f"Embedding dimensions differ: {e.size(-1)} and {c.size(1)}.")
    if c.size(0) == 0:
        raise ValueError("The vocabulary must be nonempty.")
    if targets.dtype not in (torch.int32, torch.int64):
        raise TypeError("targets must contain int32 or int64 class indices.")
    if group_mask is not None:
        if group_mask.dtype != torch.bool:
            raise TypeError("group_mask must be boolean.")
        if group_mask.shape != targets.shape or group_mask.device != targets.device:
            raise ValueError("group_mask must have the same shape and device as targets.")
    if not 0.0 <= min_ess_fraction <= 1.0:
        raise ValueError("min_ess_fraction must be in [0, 1].")
    if bias is not None and bias.shape != (c.size(0),):
        raise ValueError(f"Expected bias shape {(c.size(0),)}, got {bias.shape}.")
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError(f"gamma must be finite and non-negative, got {gamma}.")
    if gamma > torch.finfo(torch.float32).max:
        raise ValueError("gamma must be representable in float32.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError(f"Unknown reduction {reduction}.")

    shift = int(shift)
    if shift < 0 or shift >= targets.size(-1):
        raise ValueError(f"shift must be in [0, {targets.size(-1)}), got {shift}.")
    if torch.is_grad_enabled() and (
        e.requires_grad or c.requires_grad or (bias is not None and bias.requires_grad)
    ):
        _announce_mile(rule, gamma, min_ess_fraction, group_mask is not None)
    if shift:
        e = e[..., :-shift, :]
        targets = targets[..., shift:]
        if group_mask is not None:
            group_mask = group_mask[..., :-shift]

    output_shape = targets.shape
    e = e.reshape(-1, e.size(-1))
    targets = targets.reshape(-1)
    valid = (targets != ignore_index) & (targets >= 0) & (targets < c.size(0))
    with torch.autocast(device_type=e.device.type, enabled=False):
        valid_losses = _ChunkedMiLeFunction.apply(
            e[valid],
            c,
            targets[valid].long(),
            bias,
            float(gamma),
            int(chunk_size),
            group_mask.reshape(-1)[valid] if group_mask is not None else None,
            float(min_ess_fraction) if min_ess_fraction * targets.numel() > 1 else 0.0,
            reduction == "mean",
            rule,
        )

    if reduction in {"mean", "sum"}:
        return valid_losses.sum()

    losses = valid_losses.new_zeros(targets.shape)
    losses[valid] = valid_losses
    return losses.view(output_shape)
