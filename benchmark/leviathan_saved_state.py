"""Audit Leviathan checkpoint storage and first derivatives on synthetic inputs."""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path
from unittest.mock import patch

import torch

from cut_cross_entropy.leviathan import LeviathanConfig, LeviathanGenerator, compiler
from cut_cross_entropy.leviathan.backward_impl import (
    _bspline,
    _sign_parity_product,
    leviathan_forward_ref,
)
from cut_cross_entropy.leviathan.runtime_policy import (
    compact_spline_supported,
    use_dot_specialization,
)
from cut_cross_entropy.leviathan.spline_support import compact_quadratic_support


@torch.no_grad()
def check_token_27():
    """Construct one realization of the small algebra example, outside Triton geometry."""
    cfg = LeviathanConfig(
        vocab_size=64,
        hidden_size=4,
        generator_d_seed=2,
        generator_num_modes=2,
        generator_num_knots=3,
        generator_krank=2,
        dtype=torch.float32,
    )
    gen = LeviathanGenerator(cfg)
    for parameter in gen.parameters():
        parameter.zero_()
    gen.codebooks[torch.arange(3), [1, 2, 3]] = torch.tensor([[0.5, 0], [0.5, -0.5], [0, -0.5]])
    gen.head_norm_weight.fill_(1)
    gen.head_spline_delta[0, 0, 1, 0] = 0.4
    gen.head_spline_delta[0, 1, :, 0] = -0.2
    gen.head_spline_delta[0, 0, :, 1] = -0.4
    gen.head_spline_delta[1, 0, :, 1] = -0.5
    gen.head_out_weight.copy_(
        torch.tensor(
            [
                [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]],
                [[-0.04, 0.0, -1.04, 0.0], [0.0, 0.8, 0.0, 0.8]],
            ]
        )
    )
    ids = torch.tensor([27])
    y, state = leviathan_forward_ref(ids, dict(gen.named_parameters()), cfg, True, True)
    torch.testing.assert_close(state["z"], torch.tensor([[1.0, -1.0]]))
    torch.testing.assert_close(
        state["modes_por_head"][:, 0], torch.tensor([[1.04, 0.6], [1.0, 0.5]])
    )
    torch.testing.assert_close(y, torch.tensor([[1.0, 1.0, 0.0, 1.0]]))
    torch.testing.assert_close(y, gen(ids))
    return y[0].tolist()


def check_derivatives():
    """Evaluate the normalized spline psi, then isolate a product zero crossing."""
    knots = torch.linspace(0, 1, 16, dtype=torch.float64)
    half = (torch.arange(15, dtype=torch.float64) + 0.5) / 15
    x = torch.cat((knots, half, half.nextafter(half * 0), half.nextafter(half + 1)))
    x.requires_grad_()
    coeff = torch.sin(torch.arange(16, dtype=torch.float64))
    basis = _bspline(x[None], LeviathanConfig(), knots)[0][0]
    dense = basis @ coeff
    slope = torch.autograd.grad(dense.sum(), x)[0]
    index, weights, derivative = compact_quadratic_support(x, 16, knots)
    local = (weights * coeff[index]).sum(-1)
    local_slope = (derivative * coeff[index]).sum(-1)
    torch.testing.assert_close(local, dense, atol=1e-12, rtol=0)
    torch.testing.assert_close(local_slope, slope, atol=1e-10, rtol=0)

    # Three knots with coefficients (-1, 0, 1) cross zero at x=1/2.
    t = torch.tensor([[0.5]], dtype=torch.float64, requires_grad=True)
    b = _bspline(t, LeviathanConfig(generator_num_knots=3))[0]
    psi = b[..., 2] - b[..., 0]
    factors = torch.cat((psi, torch.ones_like(psi)), 1).unsqueeze(-1)
    exact = factors.prod(1)
    signed = _sign_parity_product(factors)
    exact_grad = torch.autograd.grad(exact.sum(), t, retain_graph=True)[0]
    signed_grad = torch.autograd.grad(signed.sum(), t)[0]
    assert psi.item() == 0 and exact_grad.item() == 2 and signed_grad.item() == 0
    return {
        "points": x.numel(),
        "max_value_error": float((dense - local).detach().abs().max()),
        "max_slope_error": float((slope - local_slope).detach().abs().max()),
        "slope_at_left_endpoint": float(slope[0]),
        "zero_crossing": {"exact_slope": exact_grad.item(), "implemented_vjp": signed_grad.item()},
    }


def storage(tensors):
    """Aliases of the same storage, including reshaped outputs, count once."""
    return {
        (x.device, x.untyped_storage().data_ptr()): x.untyped_storage().nbytes() for x in tensors
    }


@torch.no_grad()
def native_crossing(module, compact_supported):
    """Isolate one output mode. Mutate only this probe's model after all timing."""
    from cut_cross_entropy.leviathan.backward_kernels import leviathan_backward_triton
    from cut_cross_entropy.leviathan.forward_impl import leviathan_forward

    params = dict(module.named_parameters(), knot_grid=module.knot_grid)
    ids = torch.tensor([27], device=module.codebooks.device)
    module.head_norm_weight.zero_()
    module.head_norm_bias.zero_()
    module.head_out_weight.zero_()
    module.head_out_weight[0, 0, 0] = 1
    module.head_spline_delta.zero_()
    module.head_spline_delta[:, 0, :8, :] = -2
    results = {}
    for support in ("all", "middle_pair"):
        if support == "middle_pair":
            module.head_spline_delta[:, 0, :7, :] = -1
            module.head_spline_delta[:, 0, 9:, :] = -1
        for route in ["dense", "compact"] if compact_supported else ["dense"]:
            with patch.dict(os.environ, {"LEV_COMPACT_SPLINE": str(int(route == "compact"))}):
                out, saved = leviathan_forward(ids, params, module.config, save_intermediates=True)
                grad = torch.zeros_like(out)
                grad[0, 0] = 1
                vjp = leviathan_backward_triton(grad, params, module.config, saved, ids)
                results[f"{support}_{route}"] = {
                    "value": out[0, 0].item(),
                    "bias_grad": vjp["head_norm_bias"][0, 0].item(),
                    "max_abs_coeff_grad": vjp["head_spline_delta"][:, 0].abs().max().item(),
                }
    return results


def inspect_state(output, ids, module, route):
    cfg = module.config
    n, d, h = ids.numel(), cfg.generator_d_seed, cfg.generator_num_modes
    shape = {
        "z": ((n, d), torch.bfloat16),
        "x_hat": ((h, n, d), torch.float16 if route == "xhat16" else torch.float32),
        "mean": ((h, n, 1), torch.float32),
        "rstd": ((h, n, 1), torch.float32),
    }
    ctx = output[0].grad_fn
    saved = ctx.saved_tensors
    extra = {}
    if route == "cpu":
        # The CPU autograd function owns this dict outside save_for_backward.
        state = ctx.saved_intermediates
        names = ("z", "x_hat_por_head", "mean_por_head", "rsqrt_por_head", "coords")
        shape["coords"] = ((n, cfg.generator_k), torch.int64)
        tensors = [state[name] for name in names]
        saved = (*saved, *state.values())
    else:
        # CUDA custom-op inputs precede the five diagram tensors and a scalar.
        shape["modes"] = ((n, h, cfg.generator_krank), torch.bfloat16)
        tensors, flag = saved[-6:-1], saved[-1]
        assert flag.dtype == torch.int64 and flag.item() == (2 if route == "compact" else 1)
        extra = {
            "mode_flag": flag.item(),
            "flag_bytes": flag.nbytes,
            "flag_device": str(flag.device),
        }
        if route == "seed":
            assert storage([output[1]]) == storage([tensors[0]])
            extra["seed_alias"] = True

    sizes = {}
    assert len(shape) == len(tensors)
    for (name, (expected, dtype)), actual in zip(shape.items(), tensors):
        assert actual.shape == expected and actual.dtype == dtype, name
        sizes[name] = actual.nbytes
    references = storage([ids, *module.parameters(), module.knot_grid])
    all_saved = storage(saved)
    payload = sum(storage(tensors).values())
    retained = sum(v for k, v in all_saved.items() if k not in references)
    assert payload == sum(sizes.values())
    assert retained == payload + extra.get("flag_bytes", 0)
    return {
        "payload_bytes": sizes,
        "unique_payload_bytes": payload,
        "new_bytes_with_metadata": retained,
        "all_saved_bytes_including_inputs": sum(all_saved.values()),
        **extra,
    }


def compare_reference(forward, module, ids, upstream):
    """Compare a small common prefix against independently differentiated FP32 LEV."""
    sample = ids[:17]
    grads = tuple(g[:17] for g in upstream)
    result = forward(sample)
    actual = torch.autograd.grad(result, tuple(module.parameters()), grads)
    oracle = LeviathanGenerator(LeviathanConfig(dtype=torch.float32))
    oracle.load_state_dict(module.state_dict())
    oracle.knot_grid.copy_(module.knot_grid)
    ref = (oracle(sample.cpu()),)
    if len(grads) == 2:
        digits = oracle._base_k_decompose(sample.cpu())
        ref += (sum(oracle.codebooks[j, digits[:, j]] for j in range(oracle.k)),)
    expected = torch.autograd.grad(
        ref, tuple(oracle.parameters()), tuple(g.cpu().float() for g in grads)
    )

    def error(a, b):
        relative = (a.detach().cpu().float() - b.detach()).norm() / b.detach().norm().clamp_min(
            1e-30
        )
        if not torch.isfinite(relative):
            raise ValueError("nonfinite comparison")
        return float(relative)

    names = [name for name, _ in oracle.named_parameters()]
    errors = {name: error(a, b) for name, a, b in zip(names, actual, expected)}
    return {"rows": sample.numel(), "embedding": error(result[0], ref[0]), "grads": errors}


def profile_cuda(step, repeats):
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeats):
        start.record()
        step()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    peak = torch.cuda.max_memory_allocated()
    return {
        "median_ms": statistics.median(times),
        "repeats": repeats,
        "baseline_bytes": baseline,
        "peak_bytes": peak,
        "increment_bytes": peak - baseline,
    }


def audit_route(route, module, ids, g, seed_g, repeats):
    params = dict(module.named_parameters())
    op = (
        compiler.leviathan_embedding_with_seed_compiler_safe
        if route == "seed"
        else compiler.leviathan_embedding_compiler_safe
    )

    def forward(tokens):
        result = op(tokens, params, module.config, module.knot_grid)
        return result if isinstance(result, tuple) else (result,)

    upstream = (g, seed_g) if route == "seed" else (g,)

    def step():
        torch.autograd.grad(forward(ids), tuple(params.values()), upstream)

    # Reject native-to-Torch fallback, even when the resulting values look correct.
    flags = {
        "LEV_COMPACT_SPLINE": str(int(route == "compact")),
        "LEV_SAVE_XH_FP16": str(int(route == "xhat16")),
    }
    with (
        patch.dict(os.environ, flags),
        patch.object(
            compiler,
            "leviathan_backward",
            side_effect=RuntimeError("unexpected reference backward"),
        ),
    ):
        state = inspect_state(forward(ids), ids, module, route)
        state["relative_l2_vs_fp32"] = compare_reference(forward, module, ids, upstream)
        if ids.is_cuda and repeats:
            state["forward_backward"] = profile_cuda(step, repeats)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--repeats", type=int, default=10, help="CUDA timings only, 0 disables")
    parser.add_argument("--crossing", action="store_true", help="extra CUDA zero-crossing probe")
    args = parser.parse_args()
    if args.tokens < 1 or args.repeats < 0:
        parser.error("tokens must be positive and repeats non-negative")
    if Path(compiler.__file__).resolve().parents[2] != Path(__file__).resolve().parents[1]:
        raise RuntimeError("run python -m benchmark.leviathan_saved_state from the source root")
    if any(k.startswith("LEV_") for k in os.environ):
        raise RuntimeError("unset LEV_* overrides to measure the default policy")
    if args.device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")
    torch.manual_seed(args.seed)
    cfg = LeviathanConfig()
    module = LeviathanGenerator(cfg).to(args.device)
    module.knot_grid = torch.linspace(0, 1, cfg.generator_num_knots, device=args.device)
    n, h, d = args.tokens, cfg.generator_num_modes, cfg.generator_d_seed
    k, r = cfg.generator_num_knots, cfg.generator_krank
    ids = torch.randint(cfg.vocab_size, (n,)).to(args.device)
    g = torch.randn(n, cfg.hidden_size, dtype=cfg.dtype).to(args.device)
    seed_g = torch.randn(n, d, dtype=cfg.dtype).to(args.device)
    result = {
        "torch": torch.__version__,
        "device": args.device,
        "seed": args.seed,
        "geometry": {"N": n, "h": h, "d": d, "G": k, "r": r, "D": cfg.hidden_size},
        "native_default_bytes": n * (2 * d + 4 * h * d + 8 * h + 2 * h * r),
        "forward_x_bytes": 4 * n * h * d,
        "hypothetical_full_fp32": {"B": 4 * n * h * d * k, "phi": 4 * n * h * d * r},
        "cpu_token_27": check_token_27(),
        "cpu_derivatives": check_derivatives(),
    }
    routes = ["cpu"]
    if ids.is_cuda:
        geometry = dict(d_seed=d, num_knots=k, krank=r)
        result["gpu"] = torch.cuda.get_device_name()
        result["dot_policy"] = use_dot_specialization(ids.device, **geometry)
        routes = ["dense", "seed", "xhat16"]
        if compact_spline_supported(ids.device, knot_grid=module.knot_grid, **geometry):
            routes.append("compact")
    result["routes"] = {
        name: audit_route(name, module, ids, g, seed_g, args.repeats) for name in routes
    }
    if ids.is_cuda and args.crossing:
        result["native_crossing"] = native_crossing(module, "compact" in routes)
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
