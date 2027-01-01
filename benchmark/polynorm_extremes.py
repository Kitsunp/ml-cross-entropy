"""Scaled oracle for ordinary PolyNorm. No dispatch changes, dropout or exclusive branches.

Run PYTHONPATH=. python benchmark/polynorm_extremes.py --timing on CPU.
For a constant row of width D and magnitude A, summing A**6 can overflow at
(finfo.max / D)**(1/6). The derivative of rsqrt can become subnormal much sooner,
near (0.5 / finfo.tiny)**(1/9) when the cubic branch dominates epsilon.
"""

from __future__ import annotations

import argparse
import math
import statistics
import time

import torch

from cut_cross_entropy.polynorm import polynorm_reference


def scaled_polynorm(x, weight, bias, *, eps=1e-6):
    """Evaluate the three branches with bounded powers for finite FP32/FP64 rows.

    With s >= 1, dividing each power by s**k requires dividing its epsilon
    by s**(2*k). The identity holds for any fixed scale, so its derivative
    also holds with s detached. This oracle assumes ordinary positive epsilons.
    """
    if x.dtype not in (torch.float32, torch.float64) or not x.ndim or not x.shape[-1]:
        raise ValueError("Use FP32 or FP64 inputs with a nonempty last dimension")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Use a finite positive epsilon")
    scale = x.detach().abs().amax(-1, keepdim=True).clamp_min_(1)
    q = x / scale
    q2 = q.square()
    q3 = q * q2
    inv2 = scale.reciprocal().square()
    e1 = eps * inv2
    e2 = e1 * inv2
    e3 = e2 * inv2
    y1 = q * (q2.mean(-1, keepdim=True) + e1).rsqrt()
    y2 = q2 * (q2.square().mean(-1, keepdim=True) + e2).rsqrt()
    y3 = q3 * (q3.square().mean(-1, keepdim=True) + e3).rsqrt()
    return weight[0] * y3 + weight[1] * y2 + weight[2] * y1 + bias


def _constant_rows(dtype):
    print(dtype, "magnitude, cubic y, scaled y, x * grad(sum y), scaled x * grad(sum y)")
    for scale in (1e4, 1e5, 5e5, 1e6, 1e7, 1e13, 1e35, torch.finfo(dtype).max):
        x = torch.full((1, 1536), scale, dtype=dtype, requires_grad=True)
        w = x.new_tensor([1, 0, 0])
        outputs = [fn(x, w, x.new_zeros(1)) for fn in (polynorm_reference, scaled_polynorm)]
        grads = [torch.autograd.grad(y.sum(), x)[0] for y in outputs]
        values = [y[0, 0].item() for y in outputs] + [(x * g)[0, 0].item() for g in grads]
        print(f"{scale:.4g}", *(f"{v:.8g}" for v in values))


def _saved_bytes(fn, args):
    """Unique saved storage beyond live inputs. Excludes transient allocations."""
    given = {x.untyped_storage().data_ptr() for x in args}
    saved = {}

    def record(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in given:
            saved[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        out = fn(*args)
    del out
    return sum(saved.values())


def _timing(shape, repeats):
    rng = torch.Generator().manual_seed(17)
    args = tuple(torch.randn(s, generator=rng, requires_grad=True) for s in (shape, (3,), (1,)))
    grad = torch.randn(shape, generator=rng)
    funcs = (polynorm_reference, scaled_polynorm)
    print(shape, "extra saved bytes", *(_saved_bytes(fn, args) for fn in funcs))

    def block(fn, backward):
        start = time.perf_counter()
        for _ in range(repeats):
            out = fn(*args)
            if backward:
                torch.autograd.grad(out, args, grad)
            del out
        return 1e6 * (time.perf_counter() - start) / repeats

    for backward in (False, True):
        for fn in funcs:
            block(fn, backward)
        samples = [[], []]
        for pair in range(10):
            for i in (pair % 2, 1 - pair % 2):
                samples[i].append(block(funcs[i], backward))
        ratios = [100 * (b / a - 1) for a, b in zip(*samples)]
        print(
            "forward+VJP" if backward else "forward",
            "us",
            *(f"{statistics.median(s):.2f}" for s in samples),
            f"paired median {statistics.median(ratios):+.2f}%",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print("PyTorch", torch.__version__, "CPU")
    _constant_rows(torch.float32)
    _constant_rows(torch.float64)
    if args.timing:
        print("FP32 training, original then scaled")
        for shape, repeats in (((8, 512), 120), ((128, 1536), 24), ((1024, 1536), 3)):
            _timing(shape, repeats)
