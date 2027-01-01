"""CPU reference for Leviathan mode products and their first derivatives.

Run python -m benchmark.leviathan_product from the checkout root. Add
--precision for 128-factor tests and the FP32 range boundary. Factors have
shape [tokens, coordinates, rank]. LP0 mirrors the historical epsilon rule.
LP1 and LP2 evaluate the polynomial in Eq. 1 of https://arxiv.org/abs/2601.22040.

For 4096 tokens, 8 heads and rank 64, the existing BF16 modes for dW use
4 MiB. LP1 adds 24 MiB for an FP32 mantissa and two int32 fields per mode.
Replacing the BF16 modes with this state adds 20 MiB if dW reconstructs
the same rounded values. LP2 stores log magnitude, parity and saturated
zero count in separate arrays (4 + 1 + 1 bytes), adding 12 or 8 MiB.
These are payload estimates before alignment, scratch and allocator costs.
Alternatively rebuild each summary in an extra backward pass and retain
only BF16 modes. The factors and reduction order must match the forward
pass, especially at exact zeros. No prefix or suffix arrays are required.

The dense inputs here stand in for recomputed tiles. LP1 still rounds its
mantissas. LP2 can lose precision in subtraction or overflow exp at the
edge of the output range. Neither can represent an out-of-range result.
This is a numerical probe, with no kernel or training performance claim.
"""

from __future__ import annotations

import argparse
import json
import math
from fractions import Fraction
from typing import NamedTuple

import torch

from cut_cross_entropy.leviathan.backward_impl import EPS_LOG, _sign_parity_product


class ProductState(NamedTuple):
    zeros: torch.Tensor
    mantissa: torch.Tensor
    exponent: torch.Tensor


class LogState(NamedTuple):
    zeros: torch.Tensor
    negative: torch.Tensor
    log_abs: torch.Tensor


def _check_factors(phi):
    if phi.ndim != 3 or phi.shape[1] == 0 or phi.dtype not in (torch.float32, torch.float64):
        raise ValueError("Expected FP32 or FP64 factors [tokens, positive width, rank].")
    if not torch.isfinite(phi).all():
        raise ValueError("Expected finite factors.")


def _check_upstream(phi, upstream, zeros):
    if upstream.shape != zeros.shape or upstream.dtype != phi.dtype:
        raise ValueError("Expected an upstream tensor matching the mode shape and dtype.")
    if not torch.isfinite(upstream).all():
        raise ValueError("Expected finite upstream gradients.")


@torch.no_grad()
def lp0(phi: torch.Tensor, upstream: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Historical reference before any extra rounding of the saved mode."""
    mode = _sign_parity_product(phi)
    grad = (upstream * mode).unsqueeze(1) * phi.sign() / (phi.abs() + EPS_LOG)
    return mode, grad


@torch.no_grad()
def lp1_forward(phi: torch.Tensor) -> tuple[torch.Tensor, ProductState]:
    """Return the polynomial and Q = mantissa * 2**exponent over nonzero terms."""
    _check_factors(phi)
    zeros = torch.zeros_like(phi[:, 0], dtype=torch.int32)
    exponent = torch.zeros_like(zeros)
    mantissa = torch.ones_like(phi[:, 0])
    for i in range(phi.size(1)):
        factor = phi[:, i]
        zero = factor == 0
        zeros.add_(zero)
        part, power = torch.frexp(torch.where(zero, 1.0, factor))
        mantissa, carry = torch.frexp(mantissa * part)
        exponent.add_(power + carry)
    # Mask before scaling. Q may overflow even when the mode must be zero.
    mode = torch.ldexp(mantissa.masked_fill(zeros != 0, 0), exponent)
    return mode, ProductState(zeros, mantissa, exponent)


@torch.no_grad()
def lp1_vjp(phi: torch.Tensor, upstream: torch.Tensor, state: ProductState) -> torch.Tensor:
    """Apply dM/dphi_i = product of every factor except i, with a finite cotangent.

    With no zeros this is Q/phi_i. A single zero receives Q. Two or more
    zeros make every first derivative zero. Include the incoming gradient
    before converting back to working precision, even when M is out of range.
    """
    zeros, mantissa, exponent = state
    _check_upstream(phi, upstream, zeros)
    scale, shift = torch.frexp(upstream)
    numerator = scale * mantissa
    power = shift + exponent
    grad = torch.empty_like(phi)
    for i in range(phi.size(1)):
        factor = phi[:, i]
        zero = factor == 0
        active = (zeros == 0) | ((zeros == 1) & zero)
        divisor, offset = torch.frexp(torch.where(zero, 1.0, factor))
        fraction = torch.where(active, numerator / divisor, 0.0)
        grad[:, i] = torch.ldexp(fraction, power - offset)
    return grad


@torch.no_grad()
def lp2_forward(phi: torch.Tensor) -> tuple[torch.Tensor, LogState]:
    """Log-space polynomial with sign parity. Count zeros only up to two."""
    _check_factors(phi)
    zero = phi == 0
    zeros = zero.sum(1, dtype=torch.int32).clamp_max(2).to(torch.uint8)
    negative = ((phi < 0).sum(1, dtype=torch.int32) & 1).bool()
    log_abs = phi.abs().masked_fill(zero, 1.0).log().sum(1)
    magnitude = log_abs.masked_fill(zeros != 0, -math.inf).exp()
    return torch.where(negative, -magnitude, magnitude), LogState(zeros, negative, log_abs)


@torch.no_grad()
def lp2_vjp(phi: torch.Tensor, upstream: torch.Tensor, state: LogState) -> torch.Tensor:
    """Subtract each factor's log before exponentiating, independent of rounded M.

    Zero factors contribute log(1) and positive sign to the summary. The
    nonzero cotangent enters the exponent so it can rescale a large Q.
    """
    zeros, negative, log_abs = state
    _check_upstream(phi, upstream, zeros)
    log_scale = upstream.abs().masked_fill(upstream == 0, 1.0).log()
    negative = negative ^ (upstream < 0)
    grad = torch.empty_like(phi)
    for i in range(phi.size(1)):
        factor = phi[:, i]
        zero = factor == 0
        active = ((zeros == 0) | ((zeros == 1) & zero)) & (upstream != 0)
        log_factor = factor.abs().masked_fill(zero, 1.0).log()
        magnitude = (log_abs - log_factor + log_scale).masked_fill(~active, -math.inf).exp()
        grad[:, i] = torch.where(negative ^ (factor < 0), -magnitude, magnitude)
    return grad


def _rounded(value: Fraction) -> float:
    try:
        return float(value)
    except OverflowError:
        return math.inf if value > 0 else -math.inf


def _exact(factors, upstream):
    """Independent rational oracle for tiny examples. Round only each final answer."""
    values = [Fraction(x) for x in factors]
    mode = _rounded(math.prod(values))
    grad = [
        _rounded(Fraction(upstream) * math.prod(values[:i] + values[i + 1 :]))
        for i in range(len(values))
    ]
    return [mode, *grad]


def _comparison(answers, reference):
    # A range failure is reported explicitly. Do not drop nonfinite entries
    # when computing the maximum error or emit nonstandard JSON numbers.
    errors = [abs(a - b) for a, b in zip(answers, reference)]
    relative = [
        err / abs(b) if b else (0.0 if err == 0 else math.inf) for err, b in zip(errors, reference)
    ]
    return {
        "mode": answers[0] if math.isfinite(answers[0]) else str(answers[0]),
        "vjp": [a if math.isfinite(a) else str(a) for a in answers[1:]],
        "mode_abs_error": errors[0] if math.isfinite(errors[0]) else None,
        "vjp_max_abs_error": max(errors[1:]) if all(map(math.isfinite, errors[1:])) else None,
        "mode_rel_error": relative[0] if math.isfinite(relative[0]) else None,
        "vjp_max_rel_error": max(relative[1:]) if all(map(math.isfinite, relative[1:])) else None,
    }


def audit():
    """Compare each rule against an independently rounded rational oracle."""
    big, tiny = 2.0**800, 2.0**-800
    cases = {
        "ordinary": ((1.25, -0.75, 0.5), 1.0),
        "zero": ((-2.0, 0.0, 3.0), 1.0),
        "two_zeros": ((-2.0, 0.0, -0.0), 1.0),
        "near_left": ((-2.0, -1e-12, 3.0), 1.0),
        "near_right": ((-2.0, 1e-12, 3.0), 1.0),
        "underflow": ((tiny, tiny), 1.0),
        "overflow": ((big, big), 1.0),
        "balanced": ((big, big, tiny, tiny), 1.0),
        "one_zero_huge_q": ((big, 0.0, big), tiny),
        "two_zeros_huge_q": ((big, 0.0, big, 0.0), 1.0),
    }
    result = {}
    for name, (factors, scale) in cases.items():
        phi = torch.tensor(factors, dtype=torch.float64).view(1, -1, 1)
        upstream = phi.new_full((1, 1), scale)
        ref = _exact(factors, scale)
        old, old_grad = lp0(phi, upstream)
        mode, state = lp1_forward(phi)
        grad = lp1_vjp(phi, upstream, state)
        mode_log, state_log = lp2_forward(phi)
        grad_log = lp2_vjp(phi, upstream, state_log)
        result[name] = {
            "factors": factors,
            "upstream": scale,
            "oracle": [v if math.isfinite(v) else str(v) for v in ref],
            "LP0": _comparison([old.item(), *old_grad.flatten().tolist()], ref),
            "LP1": _comparison([mode.item(), *grad.flatten().tolist()], ref),
            "LP2": _comparison([mode_log.item(), *grad_log.flatten().tolist()], ref),
        }
    return result


def precision_probe():
    """Compare on shared inputs. The FP64 oracle consumes the exact FP32 draws."""
    rng = torch.Generator().manual_seed(1729)
    phi = 1 + 0.1 * torch.randn(32, 128, 4, generator=rng, dtype=torch.float32)
    phi[::2, 13, :] *= -1
    upstream = torch.randn(32, 4, generator=rng, dtype=torch.float32)
    x = phi.double().requires_grad_()
    expected = x.prod(1)
    (grad,) = torch.autograd.grad(expected, x, upstream.double())

    def error(actual, reference):
        return float((actual.double() - reference).norm() / reference.norm())

    result = {"seed": 1729, "shape": list(phi.shape)}
    for dtype in (torch.float32, torch.float64):
        factors, g = phi.to(dtype), upstream.to(dtype)
        baseline, baseline_vjp = lp0(factors, g)
        binary, state = lp1_forward(factors)
        logs, log_state = lp2_forward(factors)
        values = {
            "LP0": (baseline, baseline_vjp),
            "LP1": (binary, lp1_vjp(factors, g, state)),
            "LP2": (logs, lp2_vjp(factors, g, log_state)),
        }
        result[str(dtype)] = {
            name: {
                "mode_rel_l2": error(mode, expected.detach()),
                "vjp_rel_l2": error(derivative, grad),
                "bf16_mode_rel_l2": error(mode.bfloat16(), expected.detach()),
            }
            for name, (mode, derivative) in values.items()
        }
    # exp(log(max_float)) can overflow after rounding even for one factor.
    edge = torch.full((1, 1, 1), torch.finfo(torch.float32).max, dtype=torch.float32)
    result["fp32_max_finite"] = {
        "LP0": torch.isfinite(lp0(edge, torch.ones_like(edge[:, 0]))[0]).item(),
        "LP1": torch.isfinite(lp1_forward(edge)[0]).item(),
        "LP2": torch.isfinite(lp2_forward(edge)[0]).item(),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", action="store_true")
    print(
        json.dumps(
            precision_probe() if parser.parse_args().precision else audit(),
            allow_nan=False,
            indent=2,
        )
    )
