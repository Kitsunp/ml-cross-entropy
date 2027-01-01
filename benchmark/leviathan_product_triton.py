"""Isolate two Leviathan product rules on precomputed FP32 factors.

Each row represents one token, head and rank index. One warp reduces its
128 coordinates. Both forward paths save a BF16 mode for a possible dW
GEMM. LP2 recomputes its zero count, log magnitude and parity in backward.
It adds no persistent tensor. This benchmark excludes the spline contraction,
projection, dW itself and the cost of regenerating factors in a real kernel.

GPU: python -m benchmark.leviathan_product_triton --device cuda
CPU: TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES=-1 python -m benchmark.leviathan_product_triton --device cpu
"""

import argparse
import json
import os
import statistics

import torch
import triton
import triton.language as tl

from benchmark.leviathan_product import lp1_forward, lp1_vjp

RULES = ("LP0", "LP2")
WIDTH = 128
MAX_MODES = 4096
CASES = ("one_zero", "two_zeros", "near_left", "near_right", "negative", "zero_upstream")


@triton.jit
def _forward(phi, modes, D: tl.constexpr, LP2: tl.constexpr):
    row = tl.program_id(0)
    f = tl.load(phi + row * D + tl.arange(0, D))
    parity = tl.sum((f < 0.0).to(tl.int32), axis=0) & 1
    if LP2:
        zero = f == 0.0
        # Replace before taking the log. Both branches of tl.where are evaluated.
        log_q = tl.sum(tl.log(tl.where(zero, 1.0, tl.abs(f))), axis=0)
        count = tl.minimum(tl.sum(zero.to(tl.int32), axis=0), 2)
        magnitude = tl.exp(tl.where(count == 0, log_q, -float("inf")))
    else:
        magnitude = tl.exp(tl.sum(tl.log(tl.abs(f) + 1.0e-9), axis=0))
    mode = tl.where(parity == 0, magnitude, -magnitude)
    tl.store(modes + row, mode.to(tl.bfloat16))


@triton.jit
def _backward(phi, upstream, modes, grad, D: tl.constexpr, LP2: tl.constexpr):
    row = tl.program_id(0)
    idx = row * D + tl.arange(0, D)
    f = tl.load(phi + idx)
    g = tl.load(upstream + row)
    if LP2:
        zero = f == 0.0
        count = tl.minimum(tl.sum(zero.to(tl.int32), axis=0), 2)
        negative = (f < 0.0).to(tl.int32)
        parity = (tl.sum(negative, axis=0) & 1) ^ negative ^ (g < 0.0).to(tl.int32)
        log_f = tl.log(tl.where(zero, 1.0, tl.abs(f)))
        log_q = tl.sum(log_f, axis=0)
        log_g = tl.log(tl.where(g == 0.0, 1.0, tl.abs(g)))
        log_g = tl.where(g == 0.0, -float("inf"), log_g)
        # Omitting this factor must remove every zero from the product.
        active = count == zero.to(tl.int32)
        magnitude = tl.exp(tl.where(active, (log_q - log_f) + log_g, -float("inf")))
        derivative = tl.where(parity == 0, magnitude, -magnitude)
    else:
        saved = tl.load(modes + row).to(tl.float32)
        sign = tl.where(f > 0.0, 1.0, tl.where(f < 0.0, -1.0, 0.0))
        derivative = (g * saved) * sign / (tl.abs(f) + 1.0e-9)
    tl.store(grad + idx, derivative)


def examples():
    """The first row's unique zero is at index 17. The remaining product is -6."""
    phi = torch.ones(len(CASES), WIDTH, dtype=torch.float32)
    phi[:, 0], phi[:, 1] = -2.0, 3.0
    phi[:2, 17] = 0
    phi[1, 90] = -0.0
    phi[2, 17], phi[3, 17] = -1e-12, 1e-12
    upstream = torch.tensor([1, 1, 1, 1, -0.25, 0], dtype=torch.float32)
    return phi, upstream


def random_inputs():
    rng = torch.Generator().manual_seed(1729)
    phi = 1 + 0.1 * torch.randn(MAX_MODES, WIDTH, dtype=torch.float32, generator=rng)
    phi[::2, 13] *= -1
    return phi, torch.randn(MAX_MODES, dtype=torch.float32, generator=rng)


def reference(phi, upstream):
    """Use the FP64 scaled product oracle independently of the log-space kernel."""
    x = phi.cpu().double().unsqueeze(-1)
    mode, state = lp1_forward(x)
    grad = lp1_vjp(x, upstream.cpu().double().unsqueeze(-1), state)
    return mode[:, 0], grad[:, :, 0]


def _launch(phi, upstream, modes, grad, rule):
    grid = (phi.shape[0],)
    _forward[grid](phi, modes, WIDTH, rule == "LP2", num_warps=1)
    _backward[grid](phi, upstream, modes, grad, WIDTH, rule == "LP2", num_warps=1)


def run(phi, upstream, rule):
    """Launch exactly one forward and one VJP. Inputs must be finite."""
    if rule not in RULES:
        raise ValueError(f"Expected one of {RULES}")
    if phi.ndim != 2 or phi.size(1) != WIDTH or not 1 <= phi.size(0) <= MAX_MODES:
        raise ValueError(f"Expected [1..{MAX_MODES}, {WIDTH}] factors")
    if upstream.shape != phi.shape[:1] or upstream.device != phi.device:
        raise ValueError("Expected one upstream scalar per mode on the same device")
    if any(t.dtype != torch.float32 or not t.is_contiguous() for t in (phi, upstream)):
        raise ValueError("Inputs must be contiguous FP32 tensors")
    if phi.device.type == "cpu" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError("Set TRITON_INTERPRET=1 before importing Triton for CPU checks")
    modes = torch.empty_like(upstream, dtype=torch.bfloat16)
    grad = torch.empty_like(phi)
    _launch(phi, upstream, modes, grad, rule)
    return modes, grad


def _profile(phi, upstream, repeats):
    """Separate eager output allocations from CUDA graph times per kernel pair."""
    result = {}
    graphs = {}
    for rule in RULES:
        for _ in range(5):
            run(phi, upstream, rule)
    torch.cuda.synchronize()
    for rule in RULES:
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        modes, grad = run(phi, upstream, rule)
        torch.cuda.synchronize()
        result[rule] = {
            "baseline_bytes": baseline,
            "incremental_peak_bytes": torch.cuda.max_memory_allocated() - baseline,
            "bf16_modes_bytes": modes.nbytes,
            "dphi_bytes": grad.nbytes,
        }
        del modes, grad

    # Both graphs share output buffers and replay sequentially. Graph capture
    # removes most host launch gaps from these short two-kernel measurements.
    modes = torch.empty_like(upstream, dtype=torch.bfloat16)
    grad = torch.empty_like(phi)
    pairs = 32
    for rule in RULES:
        graphs[rule] = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graphs[rule]):
            for _ in range(pairs):
                _launch(phi, upstream, modes, grad, rule)
        graphs[rule].replay()
    torch.cuda.synchronize()
    start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    samples = {rule: [] for rule in RULES}
    for i in range(repeats):
        for rule in RULES if i % 2 == 0 else reversed(RULES):
            start.record()
            graphs[rule].replay()
            stop.record()
            stop.synchronize()
            samples[rule].append(1000 * start.elapsed_time(stop) / pairs)
    for rule, times in samples.items():
        result[rule].update(median_pair_us=statistics.median(times), pair_samples_us=times)
    return {"pairs_per_replay": pairs, "replays_per_rule": repeats, "rules": result}


def _relative_error(actual, reference):
    return float((actual.cpu().double() - reference).norm() / reference.norm())


def measure(device, repeats):
    if device == "cuda":
        if os.environ.get("TRITON_INTERPRET") == "1" or not torch.cuda.is_bf16_supported():
            raise RuntimeError("GPU measurements require native Triton and BF16")
    report = {
        "device": torch.cuda.get_device_name() if device == "cuda" else "CPU interpreter",
        "torch": str(torch.__version__),
        "triton": triton.__version__,
        "factor_shape": [MAX_MODES, WIDTH],
        "seed": 1729,
        "scope": "precomputed factors, BF16 saved mode and FP32 factor gradient",
    }
    phi, g = examples()
    values, grads = reference(phi, g)
    cases = {
        name: {"FP64": {"mode": float(values[i]), "dphi_17": float(grads[i, 17])}}
        for i, name in enumerate(CASES)
    }
    for rule in RULES:
        mode, grad = run(phi.to(device), g.to(device), rule)
        mode, grad = mode.cpu().double(), grad.cpu().double()
        for i, name in enumerate(CASES):
            cases[name][rule] = {
                "mode": float(mode[i]),
                "dphi_17": float(grad[i, 17]),
                "max_abs_vjp_error": float((grad[i] - grads[i]).abs().max()),
                "nonzero_vjp": int(grad[i].count_nonzero()),
            }
    report["cases"] = cases

    phi, g = random_inputs()
    values, grads = reference(phi, g)
    phi, g = phi.to(device), g.to(device)
    errors = {}
    for rule in RULES:
        mode, grad = run(phi, g, rule)
        errors[rule] = {
            "bf16_mode_rel_l2": _relative_error(mode, values),
            "vjp_rel_l2": _relative_error(grad, grads),
            "nonzero_vjp": int(grad.count_nonzero()),
        }
        del mode, grad
    report["random"] = errors
    if device == "cuda" and repeats:
        report["cuda_graph_timing_and_eager_peak"] = _profile(phi, g, repeats)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--repeats", type=int, default=30, help="CUDA graph replays per rule")
    args = parser.parse_args()
    if args.repeats < 0:
        parser.error("repeats must be nonnegative")
    print(json.dumps(measure(args.device, args.repeats), allow_nan=False, indent=2))
