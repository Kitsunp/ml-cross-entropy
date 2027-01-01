"""Check fullgraph forwards and VJPs while changing mask values at fixed shape.

Run with PYTHONPATH=. python -m benchmark.leviathan_replay --device cuda
for strict native forwards, Inductor and an in-memory CUDA runtime profile.
CPU uses AOT eager and reference operators. Neither run measures throughput.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from contextlib import contextmanager, nullcontext

import torch
from torch import nn

from cut_cross_entropy.leviathan import (
    LeviathanConfig,
    LeviathanGenerator,
    leviathan_embedding_with_seed_compiler_safe,
)
from cut_cross_entropy.leviathan.jtok import jtok_apply, jtokm_apply, jtokm_auxiliary_loss

OPERATORS = ("leviathan", "jtok", "jtokm")
ROWS, WIDTH, SEED, MODES, KNOTS = 32, 256, 32, 2, 8
EXPERTS, TOP_K = 3, 2


class _Case(nn.Module):
    def __init__(self, name: str, native: bool):
        super().__init__()
        self.name = name
        self.native = native
        dtype = torch.bfloat16 if native else torch.float32
        if name == "leviathan":
            cfg = LeviathanConfig(
                vocab_size=512,
                hidden_size=WIDTH,
                generator_d_seed=SEED,
                generator_num_modes=MODES,
                generator_num_knots=KNOTS,
                generator_k=3,
                generator_krank=16,
                dtype=dtype,
            )
            self.lev = LeviathanGenerator(cfg)
            self.mask_embedding = nn.Parameter(torch.full((WIDTH,), 0.25, dtype=dtype))
            self.register_buffer("ids", torch.arange(1, ROWS + 1))
            return

        def parameter(value):
            return nn.Parameter(value.to(dtype=dtype))

        experts = EXPERTS if name == "jtokm" else 1
        self.delta = parameter(torch.randn(ROWS, WIDTH))
        self.z = parameter(torch.rand(ROWS, SEED))
        self.coeff = parameter(1 + 0.05 * torch.randn(experts, MODES, SEED, KNOTS))
        self.out = parameter(0.2 * torch.randn(experts, MODES, WIDTH))
        self.residual = parameter(0.2 * torch.randn(experts, SEED, WIDTH))
        self.scale = parameter(torch.full((WIDTH,), 0.1))
        self.register_buffer("grid", torch.linspace(0, 1, KNOTS))
        if name == "jtokm":
            # Keep top-k strictly separated across backend rounding differences.
            self.state = parameter(torch.rand(ROWS, WIDTH) + 0.5)
            self.router = parameter(
                torch.linspace(-0.5, 0.5, experts)[:, None].expand(-1, WIDTH) / WIDTH
            )

    def forward(self, valid):
        if self.name == "leviathan":
            # On CUDA, requesting native checkpoints fails on forward fallback.
            return leviathan_embedding_with_seed_compiler_safe(
                torch.where(valid, self.ids, 0),
                dict(self.lev.named_parameters()),
                self.lev.config,
                self.lev.knot_grid,
                mask_embedding=self.mask_embedding,
                mask_token_id=0,
                return_dynamics_checkpoints=self.native,
            )[:2]
        backend = "triton" if self.native else "torch"
        if self.name == "jtok":
            return (
                jtok_apply(
                    self.delta,
                    self.z,
                    self.coeff,
                    self.out,
                    self.residual,
                    self.scale,
                    self.grid,
                    valid_mask=valid,
                    backend=backend,
                ),
            )
        y, stats = jtokm_apply(
            self.delta,
            self.z,
            self.state,
            self.coeff,
            self.out,
            self.residual,
            self.scale,
            self.router,
            self.grid,
            top_k=TOP_K,
            valid_mask=valid,
            compute_aux=True,
            backend=backend,
        )
        return y, jtokm_auxiliary_loss(stats, num_experts=EXPERTS, top_k=TOP_K, weight=0.01)


def _step(fn, params, valid):
    outputs = fn(valid)
    grads = torch.autograd.grad(
        outputs, tuple(params.values()), tuple(map(torch.ones_like, outputs))
    )
    # Own snapshots before the next step can reuse CUDA Graph storage.
    return {
        name: value.detach().clone()
        for name, value in zip(
            ["output", "seed_or_aux"][: len(outputs)] + list(params),
            (*outputs, *grads),
            strict=True,
        )
    }


class _SkipLog(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.messages = set()

    def emit(self, record):
        self.messages.add(record.getMessage().partition("\n")[0][:200])


@contextmanager
def _skip_reasons():
    # This logger is optional and version-dependent. Actual launches come from CUPTI.
    try:
        from torch._inductor.cudagraph_utils import cudagraphs_log
    except ImportError:
        yield set()
        return
    handler = _SkipLog()
    cudagraphs_log.addHandler(handler)
    try:
        yield handler.messages
    finally:
        cudagraphs_log.removeHandler(handler)


def _runtime_events(names):
    # Driver and runtime calls can be nested. Keep their counts separate.
    calls = Counter(names)
    launches = {
        name: n
        for name, n in calls.items()
        if re.fullmatch(r"(?:cuda|cu)GraphLaunch(?:_ptsz)?(?:_v[0-9]+)?", name)
    }
    return {
        "status": "observed" if launches else "not_observed",
        "launches": launches,
        "leviathan_backward_kernels": sum(n for name, n in calls.items() if "_lev_bwd_" in name),
    }


def _check(case, params, masks, expected, actual):
    max_output = max_grad = 0.0
    for mask, ref, got in zip(masks, expected, actual, strict=True):
        valid = mask.cpu()
        got = {k: v.cpu() for k, v in got.items()}
        for key, value in got.items():
            target = ref[key].cpu()
            label = f"{case.name}, {int(valid.sum())} valid rows, {key}"
            if not torch.isfinite(value).all():
                raise AssertionError(f"Nonfinite {label}")
            rtol, atol = (0.03, 0.002) if case.native else (1e-4, 1e-5)
            torch.testing.assert_close(
                value, target, rtol=rtol, atol=atol, msg=lambda m: f"{label}: {m}"
            )
            error = (value.float() - target.float()).abs().max().item()
            if key in params:
                max_grad = max(max_grad, error)
            else:
                max_output = max(max_output, error)
        if case.name == "leviathan":
            masked = case.mask_embedding.detach().cpu().expand(ROWS, -1)
            torch.testing.assert_close(got["output"][~valid], masked[~valid], rtol=0, atol=0)
            torch.testing.assert_close(
                got["mask_embedding"], torch.full_like(masked[0], int((~valid).sum()))
            )
            # The raw seed still differentiates through the codebooks on MEAP rows.
            if not valid.any():
                torch.testing.assert_close(
                    got["lev.codebooks"][:, 0], torch.full_like(got["lev.codebooks"][:, 0], ROWS)
                )
                for key in params:
                    if key.startswith("lev.head_"):
                        torch.testing.assert_close(
                            got[key], torch.zeros_like(got[key]), rtol=0, atol=0
                        )
        else:
            torch.testing.assert_close(
                got["output"][~valid], case.delta.detach().cpu()[~valid], rtol=0, atol=0
            )
            torch.testing.assert_close(
                got["delta"][~valid], torch.ones_like(got["delta"][~valid]), rtol=0, atol=0
            )
            for key in ("z", "state") if case.name == "jtokm" else ("z",):
                excluded = got[key][~valid]
                torch.testing.assert_close(excluded, torch.zeros_like(excluded), rtol=0, atol=0)
            if not valid.any():
                for key in got.keys() - {"output", "delta"}:
                    torch.testing.assert_close(got[key], torch.zeros_like(got[key]), rtol=0, atol=0)
    return {"max_output_abs": max_output, "max_gradient_abs": max_grad}


def run_case(name: str, device: str = "cpu"):
    from torch._dynamo.utils import counters

    if name not in OPERATORS or device not in ("cpu", "cuda"):
        raise ValueError("Expected a supported operator and cpu or cuda")
    native = device == "cuda"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1729)
        case = _Case(name, native).to(device)
    params = dict(case.named_parameters())
    mixed = torch.arange(ROWS, device=device) % 2 == 0
    masks = [mixed, torch.ones_like(mixed), torch.zeros_like(mixed), mixed]
    expected = [_step(case, params, mask) for mask in masks]

    def graph_count():
        return counters["stats"]["unique_graphs"]

    def replay(mask):
        if native:
            torch.compiler.cudagraph_mark_step_begin()
        return _step(compiled, params, mask)

    before = graph_count()
    skips = counters["inductor"]["cudagraph_skips"]
    with _skip_reasons() if native else nullcontext(set()) as reasons:
        options = {"mode": "reduce-overhead"} if native else {"backend": "aot_eager"}
        compiled = torch.compile(case, fullgraph=True, **options)
        for _ in range(5 if native else 1):
            replay(mixed)
        warmed = graph_count()
        if native:
            torch.cuda.synchronize()
        with torch.profiler.profile() if native else nullcontext() as trace:
            actual = [replay(mask) for mask in masks]
            if native:
                torch.cuda.synchronize()
    profile = (
        _runtime_events(e.name for e in trace.events()) if native else {"status": "not_applicable"}
    )
    if native:
        profile.update(
            skips=counters["inductor"]["cudagraph_skips"] - skips, messages=sorted(reasons)
        )
    return {
        "operator": name,
        "device": device,
        "valid_rows": [int(m.sum()) for m in masks],
        "gradients": len(params),
        "graphs": graph_count() - before,
        "new_graphs_after_warmup": graph_count() - warmed,
        "cuda_graphs": profile,
        **_check(case, params, masks, expected, actual),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--operator", choices=("all", *OPERATORS), default="all")
    args = parser.parse_args()
    for operator in OPERATORS if args.operator == "all" else (args.operator,):
        print(json.dumps(run_case(operator, args.device)), flush=True)
