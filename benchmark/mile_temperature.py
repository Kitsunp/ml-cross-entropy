"""Fit one inverse temperature on a held-out prefix and score a disjoint suffix.

The byte model runs once per window in FP32. Only the calibration segment's
logits are retained. FP64 reductions and the scalar solve use bounded tiles.
"""

from __future__ import annotations

import math

import torch

_CACHE_BYTES = 256 << 20


def _windows(data, length, batch_size):
    """Each window shares one context byte with its predecessor, never a target."""
    if data.dtype != torch.uint8:
        low, high = torch.aminmax(data)
        if int(low) < 0 or int(high) > 255:
            raise ValueError("Byte IDs must be in [0, 255]")
    full = (len(data) - 1) // length * length
    stride = length * batch_size
    for start in range(0, full, stride):
        block = data[start : min(start + stride, full) + 1]
        yield block.unfold(0, length + 1, length).long()
    if full < len(data) - 1:
        yield data[full:].unsqueeze(0).long()


def _predict(model, window):
    logits = model.head(model(window[:, :-1]))
    if logits.dtype != torch.float32:
        raise TypeError("Expected an FP32 byte model")
    if logits.ndim != 3 or logits.shape[:2] != window[:, :-1].shape:
        raise ValueError("Expected one vocabulary vector per input byte")
    return logits.flatten(0, 1), window[:, 1:].reshape(-1, 1)


def _calibrate(model, prefix, length, batch_size):
    n = len(prefix) - 1
    cache = None
    offset = 0
    for window in _windows(prefix, length, batch_size):
        z, _ = _predict(model, window)
        if cache is None:
            if n * z.size(1) * z.element_size() > _CACHE_BYTES:
                raise ValueError("Calibration logits exceed the 256 MiB cache limit")
            cache = z.new_empty(n, z.size(1))
        cache[offset : offset + len(z)].copy_(z)
        offset += len(z)
        del z
    assert cache is not None and offset == n

    def mean(beta, *, slope=False):
        total = cache.new_zeros((), dtype=torch.float64)
        width = length * batch_size
        for start in range(0, n, width):
            row = cache[start : start + width].double()
            # Center in FP64 so NLL = logsumexp(beta * row), without rounding
            # the stored FP32 logits or retaining a second calibration matrix.
            y = prefix[start + 1 : start + 1 + len(row)].long().view(-1, 1)
            row.sub_(row.gather(1, y))
            scaled = row * beta
            if slope:
                total += scaled.softmax(-1).mul_(row).sum()
            else:
                total += scaled.logsumexp(-1).sum()
        value = float(total / n)
        if not math.isfinite(value):
            raise ArithmeticError("Nonfinite calibration statistic")
        return value

    # The second derivative is a mean of softmax variances, hence nonnegative.
    lo, hi = 0.5, 2.0
    left, right = mean(lo, slope=True), mean(hi, slope=True)
    if left == right == 0.0:
        beta = 1.0  # Constant logits carry no information about temperature.
    elif left >= 0:
        beta = lo
    elif right <= 0:
        beta = hi
    else:
        for _ in range(28):
            mid = (lo + hi) * 0.5
            if mean(mid, slope=True) < 0:
                lo = mid
            else:
                hi = mid
        beta = (lo + hi) * 0.5
    return beta, mean(1.0), mean(beta)


def _scores(z, y, beta):
    lp = (z.double() * beta).log_softmax(-1)
    loss = -lp.gather(1, y).sum()
    p = lp.exp()
    confidence = p.amax(-1).sum()
    # Compute 1 - p_y as the sum of the other probabilities near saturation.
    p.scatter_(1, y, 0.0)
    brier = p.sum(-1).square().sum() + p.square_().sum()
    return torch.stack((loss, confidence, brier))


@torch.inference_mode()
def compare_temperature(
    model: torch.nn.Module, heldout: torch.Tensor, length: int = 128, batch_size: int = 16
) -> dict[str, int | float]:
    """Fit beta in [0.5, 2] on the first floor(N/4) bytes of a 1D ID tensor.

    Both segments reset their context, so the boundary transition is omitted.
    Report means per target, in nats for CE and summed across classes for Brier.
    The model and heldout must share a device. No model weights are rescaled.
    """
    if heldout.ndim != 1 or len(heldout) < 8:
        raise ValueError("Expected a one-dimensional held-out sequence of at least 8 bytes")
    if heldout.dtype not in (torch.uint8, torch.int32, torch.int64):
        raise TypeError("Expected integer byte IDs")
    if length < 1 or batch_size < 1:
        raise ValueError("length and batch_size must be positive")

    cut = len(heldout) // 4
    n_eval = len(heldout) - cut - 1
    modes = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.autocast(heldout.device.type, enabled=False):
            beta, raw, scaled = _calibrate(model, heldout[:cut], length, batch_size)
            totals = heldout.new_zeros(7, dtype=torch.float64)
            for window in _windows(heldout[cut:], length, batch_size):
                z, y = _predict(model, window)
                totals[0] += z.argmax(-1, keepdim=True).eq(y).sum()
                totals[1:4] += _scores(z, y, 1.0)
                totals[4:] += _scores(z, y, beta)
                del z
            accuracy, ce, conf, brier, ce_s, conf_s, brier_s = (totals / n_eval).tolist()
            if not math.isfinite(ce) or not math.isfinite(ce_s):
                raise ArithmeticError("Nonfinite evaluation statistic")
    finally:
        for module, mode in modes:
            module.training = mode
    return dict(
        beta=beta,
        n_cal=cut - 1,
        n_eval=n_eval,
        nll_cal_raw=raw,
        nll_cal_scaled=scaled,
        ce_raw=ce,
        ce_scaled=ce_s,
        accuracy=accuracy,
        confidence_raw=conf,
        confidence_scaled=conf_s,
        brier_raw=brier,
        brier_scaled=brier_s,
    )
