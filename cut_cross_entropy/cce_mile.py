# Copyright (C) 2026. All Rights Reserved.
"""Fused token-wise MiLe weighting for the CCE path."""

import math

import torch
import triton
import triton.language as tl

_SINGLE_BLOCK_MAX_TOKENS = 16384
_MULTI_BLOCK_TOKENS = 256


@triton.jit
def _normalize_mile(weight, count, total, squares, MIN_ESS: tl.constexpr):
    # A local maximum makes at least one raw weight 1 in every nonempty
    # population. Empty populations are computed but never selected.
    denominator = tl.maximum(total, 1.0e-20)
    scale = count / denominator
    normalized = weight * scale
    if MIN_ESS > 0.0:
        # Project towards uniform only when the concentration bound binds.
        variance = tl.maximum(scale * (squares / denominator) - 1.0, 0.0)
        budget: tl.constexpr = (1.0 - MIN_ESS) / MIN_ESS
        alpha = tl.sqrt(budget / tl.maximum(variance, budget))
        normalized = alpha * normalized + (1.0 - alpha)
    return normalized


@triton.jit
def _mile_single_block_kernel(
    LSE,
    MeanLogit,
    NLL,
    GroupMask,
    MiLeWeight,
    TokenLoss,
    UnweightedNLLSum,
    gamma,
    max_entropy,
    loss_scale,
    unweighted_nll_scale,
    B,
    GAMMA_MODE: tl.constexpr,
    HAS_GROUP_MASK: tl.constexpr,
    MIN_ESS: tl.constexpr,
    RETURN_METRICS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    offs_b = tl.arange(0, BLOCK_B)
    mask = offs_b < B
    lse = tl.load(LSE + offs_b, mask=mask, other=0.0).to(tl.float32)
    mean_logit = tl.load(MeanLogit + offs_b, mask=mask, other=0.0).to(tl.float32)
    entropy = tl.minimum(tl.maximum(lse - mean_logit, 0.0), max_entropy)
    base = 1.0 + entropy
    if HAS_GROUP_MASK:
        group = tl.load(GroupMask + offs_b, mask=mask, other=0).to(tl.int1)
        group_members = mask & group
        other_members = mask & ~group
    if GAMMA_MODE == 0:
        weight = tl.full(base.shape, 1.0, tl.float32)
    elif GAMMA_MODE == 1:
        weight = base
    else:
        log_base = tl.log(base)
        if HAS_GROUP_MASK:
            group_max = tl.max(tl.where(group_members, log_base, 0.0), axis=0)
            other_max = tl.max(tl.where(other_members, log_base, 0.0), axis=0)
            max_log_base = tl.where(group, group_max, other_max)
        else:
            max_log_base = tl.max(tl.where(mask, log_base, -float("inf")), axis=0)
        weight = tl.exp(gamma * (log_base - max_log_base))
    if HAS_GROUP_MASK:
        group_count = tl.sum(group_members.to(tl.float32), axis=0)
        # Subtracting two nearly equal FP32 sums can erase the entire other group.
        a = tl.where(group_members, weight, 0.0)
        b = tl.where(other_members, weight, 0.0)
        a2 = tl.sum(a * a, 0) if MIN_ESS > 0.0 else 0.0
        b2 = tl.sum(b * b, 0) if MIN_ESS > 0.0 else 0.0
        weight = tl.where(
            group,
            _normalize_mile(weight, group_count, tl.sum(a, 0), a2, MIN_ESS),
            _normalize_mile(weight, B - group_count, tl.sum(b, 0), b2, MIN_ESS),
        )
    else:
        a = tl.where(mask, weight, 0.0)
        a2 = tl.sum(a * a, 0) if MIN_ESS > 0.0 else 0.0
        weight = _normalize_mile(weight, B, tl.sum(a, 0), a2, MIN_ESS)
    nll = tl.load(NLL + offs_b, mask=mask, other=0.0).to(tl.float32)
    tl.store(MiLeWeight + offs_b, weight, mask=mask)
    tl.store(TokenLoss + offs_b, (nll * loss_scale) * weight, mask=mask)
    if RETURN_METRICS:
        tl.store(
            UnweightedNLLSum,
            tl.sum(tl.where(mask, nll * unweighted_nll_scale, 0.0), axis=0),
        )


@triton.jit
def _mile_log_base_max_kernel(
    LSE,
    MeanLogit,
    MiLeWeight,
    GroupMask,
    LogBaseMax,
    max_entropy,
    B,
    HAS_GROUP_MASK: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    offs_b = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs_b < B
    lse = tl.load(LSE + offs_b, mask=mask, other=0.0).to(tl.float32)
    mean_logit = tl.load(MeanLogit + offs_b, mask=mask, other=0.0).to(tl.float32)
    entropy = tl.minimum(tl.maximum(lse - mean_logit, 0.0), max_entropy)
    log_base = tl.log(1.0 + entropy)
    tl.store(MiLeWeight + offs_b, log_base, mask=mask)
    if HAS_GROUP_MASK:
        group = tl.load(GroupMask + offs_b, mask=mask, other=0).to(tl.int1)
        tl.atomic_max(LogBaseMax, tl.max(tl.where(mask & ~group, log_base, 0.0), 0))
        tl.atomic_max(LogBaseMax + 1, tl.max(tl.where(mask & group, log_base, 0.0), 0))
    else:
        tl.atomic_max(LogBaseMax, tl.max(tl.where(mask, log_base, -float("inf")), axis=0))


@triton.jit
def _mile_weight_sum_kernel(
    LSE,
    MeanLogit,
    MiLeWeight,
    GroupMask,
    WeightSum,
    LogBaseMax,
    gamma,
    max_entropy,
    B,
    GAMMA_MODE: tl.constexpr,
    HAS_GROUP_MASK: tl.constexpr,
    USE_ESS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    offs_b = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs_b < B
    if HAS_GROUP_MASK:
        group = tl.load(GroupMask + offs_b, mask=mask, other=0).to(tl.int1)
    if GAMMA_MODE == 0:
        weight = tl.full((BLOCK_B,), 1.0, tl.float32)
    elif GAMMA_MODE == 1:
        lse = tl.load(LSE + offs_b, mask=mask, other=0.0).to(tl.float32)
        mean_logit = tl.load(MeanLogit + offs_b, mask=mask, other=0.0).to(tl.float32)
        entropy = tl.minimum(tl.maximum(lse - mean_logit, 0.0), max_entropy)
        weight = 1.0 + entropy
    else:
        log_base = tl.load(MiLeWeight + offs_b, mask=mask, other=0.0).to(tl.float32)
        max_log_base = tl.load(LogBaseMax)
        if HAS_GROUP_MASK:
            max_log_base = tl.where(group, tl.load(LogBaseMax + 1), max_log_base)
        weight = tl.exp(gamma * (log_base - max_log_base))
    tl.store(MiLeWeight + offs_b, weight, mask=mask)
    if HAS_GROUP_MASK:
        group_members = mask & group
        other_weight = tl.where(mask & ~group, weight, 0.0)
        group_weight = tl.where(group_members, weight, 0.0)
        tl.atomic_add(WeightSum, tl.sum(other_weight, 0))
        tl.atomic_add(WeightSum + 1, tl.sum(group_weight, 0))
        # Count in integer lanes in the same four-byte slot. In FP32 a
        # singleton complement can vanish once the row count exceeds 2**24.
        count_ptr = (WeightSum + 2).to(tl.pointer_type(tl.int32))
        tl.atomic_add(count_ptr, tl.sum(group_members.to(tl.int32), axis=0))
        if USE_ESS:
            tl.atomic_add(WeightSum + 3, tl.sum(other_weight * other_weight, 0))
            tl.atomic_add(WeightSum + 4, tl.sum(group_weight * group_weight, 0))
    else:
        tl.atomic_add(WeightSum, tl.sum(tl.where(mask, weight, 0.0), axis=0))
        if USE_ESS:
            tl.atomic_add(WeightSum + 1, tl.sum(tl.where(mask, weight * weight, 0.0), 0))


@triton.jit
def _mile_normalize_loss_kernel(
    NLL,
    MiLeWeight,
    GroupMask,
    WeightSum,
    TokenLoss,
    UnweightedNLLSum,
    B,
    loss_scale,
    unweighted_nll_scale,
    RETURN_METRICS: tl.constexpr,
    HAS_GROUP_MASK: tl.constexpr,
    MIN_ESS: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    offs_b = tl.program_id(0) * BLOCK_B + tl.arange(0, BLOCK_B)
    mask = offs_b < B
    weight = tl.load(MiLeWeight + offs_b, mask=mask, other=0.0).to(tl.float32)
    if HAS_GROUP_MASK:
        group = tl.load(GroupMask + offs_b, mask=mask, other=0).to(tl.int1)
        group_count = tl.load((WeightSum + 2).to(tl.pointer_type(tl.int32)))
        a2 = tl.load(WeightSum + 4) if MIN_ESS > 0.0 else 0.0
        b2 = tl.load(WeightSum + 3) if MIN_ESS > 0.0 else 0.0
        weight = tl.where(
            group,
            _normalize_mile(weight, group_count, tl.load(WeightSum + 1), a2, MIN_ESS),
            _normalize_mile(weight, B - group_count, tl.load(WeightSum), b2, MIN_ESS),
        )
    else:
        squares = tl.load(WeightSum + 1) if MIN_ESS > 0.0 else 0.0
        weight = _normalize_mile(weight, B, tl.load(WeightSum), squares, MIN_ESS)
    nll = tl.load(NLL + offs_b, mask=mask, other=0.0).to(tl.float32)
    tl.store(MiLeWeight + offs_b, weight, mask=mask)
    tl.store(TokenLoss + offs_b, (nll * loss_scale) * weight, mask=mask)
    if RETURN_METRICS:
        tl.atomic_add(
            UnweightedNLLSum,
            tl.sum(tl.where(mask, nll * unweighted_nll_scale, 0.0), axis=0),
        )


def cce_mile_forward_kernel(
    lse: torch.Tensor,
    mean_logit: torch.Tensor,
    nll: torch.Tensor,
    gamma: float,
    return_unweighted_nll_sum: bool = False,
    max_entropy: float = math.inf,
    *,
    return_unweighted_nll_mean: bool = False,
    mean_reduction: bool = False,
    group_mask: torch.Tensor | None = None,
    min_ess_fraction: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compute detached weights and losses with an optional within-group ESS floor."""
    if not 0.0 <= min_ess_fraction <= 1.0:
        raise ValueError("min_ess_fraction must be in [0, 1].")
    if not math.isfinite(gamma) or gamma < 0:
        raise ValueError("gamma must be finite and non-negative.")
    if gamma > torch.finfo(torch.float32).max:
        raise ValueError("gamma must be representable in float32.")
    if lse.shape != mean_logit.shape or lse.shape != nll.shape:
        raise ValueError("MiLe LSE, mean-logit, and NLL tensors must have matching shapes.")
    if math.isnan(max_entropy) or max_entropy < 0:
        raise ValueError(f"max_entropy must be non-negative and not NaN, got {max_entropy}.")
    if return_unweighted_nll_sum and return_unweighted_nll_mean:
        raise ValueError("Request either the unweighted NLL sum or mean, not both.")
    if group_mask is not None:
        if group_mask.shape != nll.shape:
            raise ValueError("MiLe group_mask must match the NLL shape.")
        if group_mask.dtype != torch.bool:
            raise TypeError("MiLe group_mask must be boolean.")
        if group_mask.device != nll.device:
            raise ValueError("MiLe group_mask and NLL must share a device.")
        group_mask = group_mask.contiguous()
    if lse.numel() == 0:
        unweighted_nll = (
            torch.zeros((), device=nll.device, dtype=torch.float32)
            if return_unweighted_nll_sum or return_unweighted_nll_mean
            else None
        )
        return torch.empty_like(nll), torch.empty_like(nll), unweighted_nll

    mile_weight = torch.empty_like(nll)
    token_loss = torch.empty_like(nll)
    return_unweighted_nll = return_unweighted_nll_sum or return_unweighted_nll_mean
    unweighted_nll = (
        torch.zeros((), device=nll.device, dtype=torch.float32) if return_unweighted_nll else None
    )
    unweighted_nll_arg = unweighted_nll if unweighted_nll is not None else nll
    loss_scale = 1.0 / nll.numel() if mean_reduction else 1.0
    unweighted_nll_scale = 1.0 / nll.numel() if return_unweighted_nll_mean else 1.0
    if min_ess_fraction == 1.0:
        # Uniform is the only feasible solution. Skip the power and second moment.
        gamma = 0.0
    if gamma == 0.0:
        group_mask = None
    group_mask_arg = group_mask if group_mask is not None else nll
    if min_ess_fraction:
        # For raw weights in [1, R], E[x²] <= (R+1)E[x] - R gives
        # ESS/n >= 4R/(1+R)^2. Use 1/R to avoid overflowing large powers.
        inv_range = math.exp(-gamma * math.log1p(max_entropy)) if gamma else 1.0
        if (
            min_ess_fraction * nll.numel() <= 1
            or min_ess_fraction <= 4.0 * inv_range / (1.0 + inv_range) ** 2
        ):
            min_ess_fraction = 0.0
    # Gamma 1 with a finite entropy bound cannot overflow its sum. General
    # powers are normalized in log space; the common scale cancels exactly.
    gamma_mode = 0 if gamma == 0.0 else 1 if gamma == 1.0 and math.isfinite(max_entropy) else 2
    # One program avoids global synchronization for ordinary microbatches;
    # larger vectors use bounded blocks to avoid excessive register pressure.
    if nll.numel() <= _SINGLE_BLOCK_MAX_TOKENS:
        block_b = triton.next_power_of_2(nll.numel())
        _mile_single_block_kernel[(1,)](
            lse,
            mean_logit,
            nll,
            group_mask_arg,
            mile_weight,
            token_loss,
            unweighted_nll_arg,
            gamma,
            max_entropy,
            loss_scale,
            unweighted_nll_scale,
            nll.numel(),
            GAMMA_MODE=gamma_mode,
            HAS_GROUP_MASK=group_mask is not None,
            MIN_ESS=min_ess_fraction,
            RETURN_METRICS=return_unweighted_nll,
            BLOCK_B=block_b,
            num_warps=4 if block_b <= 4096 else 8,
            num_stages=1,
        )
        return mile_weight, token_loss, unweighted_nll

    slots = 3 if group_mask is not None else 1
    if min_ess_fraction:
        slots += 2 if group_mask is not None else 1
    # Share one zero-initialized allocation with the log maxima (log(1+H) >= 0).
    # This also removes one device clear for general powers.
    peaks = (2 if group_mask is not None else 1) if gamma_mode == 2 else 0
    weight_sum = torch.zeros(
        slots + peaks,
        device=nll.device,
        dtype=torch.float32,
    )
    block_b = _MULTI_BLOCK_TOKENS
    grid = (triton.cdiv(nll.numel(), block_b),)
    log_base_max = nll
    if gamma_mode == 2:
        log_base_max = weight_sum[slots:]
        _mile_log_base_max_kernel[grid](
            lse,
            mean_logit,
            mile_weight,
            group_mask_arg,
            log_base_max,
            max_entropy,
            nll.numel(),
            HAS_GROUP_MASK=group_mask is not None,
            BLOCK_B=block_b,
            num_warps=4,
            num_stages=1,
        )
    _mile_weight_sum_kernel[grid](
        lse,
        mean_logit,
        mile_weight,
        group_mask_arg,
        weight_sum,
        log_base_max,
        gamma,
        max_entropy,
        nll.numel(),
        GAMMA_MODE=gamma_mode,
        HAS_GROUP_MASK=group_mask is not None,
        USE_ESS=min_ess_fraction > 0.0,
        BLOCK_B=block_b,
        num_warps=4,
        num_stages=1,
    )
    _mile_normalize_loss_kernel[grid](
        nll,
        mile_weight,
        group_mask_arg,
        weight_sum,
        token_loss,
        unweighted_nll_arg,
        nll.numel(),
        loss_scale,
        unweighted_nll_scale,
        RETURN_METRICS=return_unweighted_nll,
        HAS_GROUP_MASK=group_mask is not None,
        MIN_ESS=min_ess_fraction,
        BLOCK_B=block_b,
        num_warps=4,
        num_stages=1,
    )
    return mile_weight, token_loss, unweighted_nll


def normalize_mile_weight_groups(
    mile_weight: torch.Tensor,
    nll: torch.Tensor,
    group_mask: torch.Tensor,
    *,
    mean_reduction: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalize detached MiLe weights independently across two populations.

    MEAP intentionally raises uncertainty at corrupted input positions.  A
    single global MiLe normalization can therefore move most of the gradient
    mass onto that synthetic population.  This helper preserves MiLe within
    both populations while keeping mean weight one in each of them.
    """
    if mile_weight.shape != nll.shape or group_mask.shape != nll.shape:
        raise ValueError("MiLe weights, NLL, and group_mask must share a shape.")
    if group_mask.dtype != torch.bool:
        raise TypeError("MiLe group_mask must be boolean.")
    if group_mask.device != mile_weight.device:
        raise ValueError("MiLe group_mask and weights must share a device.")
    if mile_weight.numel() == 0:
        return mile_weight, nll

    weights_fp32 = mile_weight.float()
    group_count = group_mask.sum()
    other_count = group_mask.numel() - group_count
    group_sum = torch.where(group_mask, weights_fp32, 0.0).sum()
    other_sum = torch.where(group_mask, 0.0, weights_fp32).sum()
    group_scale = torch.where(
        group_count > 0,
        group_count / group_sum.clamp_min(torch.finfo(torch.float32).tiny),
        torch.ones_like(group_count),
    )
    other_scale = torch.where(
        other_count > 0,
        other_count / other_sum.clamp_min(torch.finfo(torch.float32).tiny),
        torch.ones_like(other_count),
    )
    normalized = weights_fp32 * torch.where(group_mask, group_scale, other_scale)
    loss_scale = 1.0 / nll.numel() if mean_reduction else 1.0
    token_loss = (nll.float() * loss_scale) * normalized
    return normalized.to(mile_weight.dtype), token_loss.to(nll.dtype)


@triton.jit
def _residual_forward_kernel(
    LSE,
    MeanLogit,
    NegTarget,
    GroupMask,
    Loss,
    CE,
    Partials,
    inv_log_vocab,
    loss_scale,
    N,
    SINGLE: tl.constexpr,
    ONE_CLASS: tl.constexpr,
    UNREDUCED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BLOCK + tl.arange(0, BLOCK)
    valid = rows < N
    lse = tl.load(LSE + rows, valid, 0.0)
    nll = lse + tl.load(NegTarget + rows, valid, 0.0)
    nll = tl.where(nll < 0.0, 0.0, nll)  # Preserve NaN.
    if ONE_CLASS:
        residual = 0.0
    else:
        residual = 1.0 - tl.exp(-nll)
        if MeanLogit is not None:
            h = lse - tl.load(MeanLogit + rows, valid, 0.0)
            gate = 1.0 - tl.where(h < 0.0, 0.0, h) * inv_log_vocab
            residual *= tl.where(gate < 0.0, 0.0, gate)
    # One quarter of the raw score. The common scale cancels, and partial
    # sums of (NLL / N) * u cannot overflow solely because of reweighting.
    u = tl.where(valid, 0.25 + 0.5 * residual, 0.0)
    if GroupMask is not None:
        group = tl.load(GroupMask + rows, valid, 0).to(tl.int1)
        count1 = tl.sum(group.to(tl.int32), 0)
        mass1 = tl.sum(tl.where(group, u, 0.0), 0)
        mass0 = tl.sum(tl.where(group, 0.0, u), 0)
    else:
        mass0 = tl.sum(u, 0)

    if SINGLE:
        if GroupMask is not None:
            scale1 = count1 / tl.where(count1 > 0, mass1, 1.0)
            scale0 = (N - count1) / tl.where(count1 < N, mass0, 1.0)
            weight = u * tl.where(group, scale1, scale0)
        else:
            weight = u * (N / mass0)
        tl.store(NegTarget + rows, weight, valid)
        if UNREDUCED:
            tl.store(Loss + rows, nll * weight, valid)
        else:
            tl.store(Loss, tl.sum((nll * loss_scale) * weight, 0))
        if CE is not None:
            tl.store(CE, tl.sum(nll * loss_scale, 0))
    else:
        # Each column holds one block's sums. A signed scratch value encodes
        # the population without a second mask read because |u| >= 1/4.
        stride = tl.num_programs(0)
        out = Partials + pid
        tl.store(out, mass0)
        if GroupMask is not None:
            tl.store(out + stride, mass1)
            tl.store(out + 2 * stride, count1)
            tl.store(NegTarget + rows, tl.where(group, -u, u), valid)
        else:
            tl.store(NegTarget + rows, u, valid)
        if UNREDUCED:
            tl.store(Loss + rows, nll, valid)
        else:
            contribution = (nll * loss_scale) * u
            if GroupMask is not None:
                tl.store(out + 3 * stride, tl.sum(tl.where(group, 0.0, contribution), 0))
                tl.store(out + 4 * stride, tl.sum(tl.where(group, contribution, 0.0), 0))
            else:
                tl.store(out + 3 * stride, tl.sum(contribution, 0))
        if CE is not None:
            tl.store(out + 5 * stride, tl.sum(nll * loss_scale, 0))


@triton.jit
def _residual_sum(Ptr, size, BLOCK: tl.constexpr, COUNT: tl.constexpr = False):
    # Per-block counts are exact FP32 integers. Add them as integers so that
    # N - count1 retains a singleton complement even when N exceeds 2**24.
    dtype: tl.constexpr = tl.int32 if COUNT else tl.float32
    acc = tl.zeros((BLOCK,), dtype)
    for start in range(0, size, BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        acc += tl.load(Ptr + offsets, offsets < size, 0.0).to(dtype)
    return tl.sum(acc, 0)


@triton.jit
def _residual_finalize_kernel(
    Weights,
    Loss,
    CE,
    Partials,
    parts,
    N,
    GROUPED: tl.constexpr,
    UNREDUCED: tl.constexpr,
    REDUCE_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    mass0 = _residual_sum(Partials, parts, REDUCE_BLOCK)
    if GROUPED:
        mass1 = _residual_sum(Partials + parts, parts, REDUCE_BLOCK)
        count1 = _residual_sum(Partials + 2 * parts, parts, REDUCE_BLOCK, COUNT=True)
        scale1 = count1 / tl.where(count1 > 0, mass1, 1.0)
        scale0 = (N - count1) / tl.where(count1 < N, mass0, 1.0)
    else:
        scale0 = N / mass0

    if not UNREDUCED:
        if pid == 0:
            loss = scale0 * _residual_sum(Partials + 3 * parts, parts, REDUCE_BLOCK)
            if GROUPED:
                loss += scale1 * _residual_sum(Partials + 4 * parts, parts, REDUCE_BLOCK)
            tl.store(Loss, loss)
            if CE is not None:
                tl.store(CE, _residual_sum(Partials + 5 * parts, parts, REDUCE_BLOCK))

    for start in range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        rows = start + tl.arange(0, BLOCK)
        valid = rows < N
        raw = tl.load(Weights + rows, valid, 0.0)
        if GROUPED:
            weight = tl.abs(raw) * tl.where(raw < 0.0, scale1, scale0)
        else:
            weight = raw * scale0
        tl.store(Weights + rows, weight, valid)
        if UNREDUCED:
            tl.store(Loss + rows, tl.load(Loss + rows, valid, 0.0) * weight, valid)


def cce_residual_forward_kernel(
    lse: torch.Tensor,
    mean_logit: torch.Tensor | None,
    neg_correct_logit: torch.Tensor,
    *,
    vocab_size: int,
    group_mask: torch.Tensor | None = None,
    reduction: str = "mean",
    return_ce: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """F2 (no mean logit) or R2 on compact rows, with detached mean-one weights.

    The caller owns neg_correct_logit as private scratch. It becomes the weight
    vector. The optional boolean mask follows the already aligned input rows.
    The optional CE scalar is the unweighted mean over the same valid rows.
    """
    if vocab_size < 1:
        raise ValueError("vocab_size must be positive.")
    if reduction not in ("mean", "sum", "none") or (return_ce and reduction != "mean"):
        raise ValueError("Expected mean, sum or none reduction. return_ce requires mean.")
    if lse.ndim != 1:
        raise ValueError("Residual weighting expects one-dimensional compact rows.")
    for value in (lse, neg_correct_logit, mean_logit):
        if value is None:
            continue
        if value.shape != lse.shape or value.device != lse.device or not value.is_contiguous():
            raise ValueError("Residual inputs must be aligned contiguous vectors on one device.")
        if value.dtype != torch.float32:
            raise TypeError("Residual inputs must use float32.")
    if group_mask is not None:
        if group_mask.shape != lse.shape or group_mask.device != lse.device:
            raise ValueError("group_mask must match the compact rows and device.")
        if group_mask.dtype != torch.bool:
            raise TypeError("group_mask must be boolean.")
        group_mask = group_mask.contiguous()

    n = lse.numel()
    unreduced = reduction == "none"
    if n == 0:
        loss = torch.empty_like(lse) if unreduced else lse.new_zeros(())
        return loss, neg_correct_logit, lse.new_zeros(()) if return_ce else None

    loss = torch.empty_like(lse) if unreduced else lse.new_empty(())
    ce = lse.new_empty(()) if return_ce else None
    single = n <= _SINGLE_BLOCK_MAX_TOKENS
    block = triton.next_power_of_2(n) if single else 1024
    parts = triton.cdiv(n, block)
    partials = None if single else lse.new_empty((6, parts))
    _residual_forward_kernel[(parts,)](
        lse,
        mean_logit,
        neg_correct_logit,
        group_mask,
        loss,
        ce,
        partials,
        1.0 / math.log(vocab_size) if mean_logit is not None and vocab_size > 1 else 0.0,
        1.0 / n if reduction == "mean" else 1.0,
        n,
        SINGLE=single,
        ONE_CLASS=vocab_size == 1,
        UNREDUCED=unreduced,
        BLOCK=block,
        num_warps=4 if block <= 4096 else 8,
        num_stages=1,
    )
    if not single:
        # Bound the number of readers of the partial sums even for very long sequences.
        _residual_finalize_kernel[(min(parts, 128),)](
            neg_correct_logit,
            loss,
            ce,
            partials,
            parts,
            n,
            GROUPED=group_mask is not None,
            UNREDUCED=unreduced,
            REDUCE_BLOCK=min(triton.next_power_of_2(parts), 1024),
            BLOCK=block,
            num_warps=4,
            num_stages=1,
        )
    return loss, neg_correct_logit, ce
