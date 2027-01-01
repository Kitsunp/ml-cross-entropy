"""LeviathanFunction: torch.autograd.Function integrado para la capa LEV.

Puerta de entrada ÚNICA integrable (contrato): ejecuta el forward del paquete
de kernels (`forward.forward_impl.leviathan_forward`) si está disponible y
cae al forward de referencia CPU (`backward.backward_impl.leviathan_forward_ref`)
en caso contrario. El backward delega en `leviathan_backward`.

Uso:
    embeds = LeviathanFunction.apply(
        ids, codebooks, head_proj_weight, head_norm_weight, head_norm_bias,
        head_spline_delta, head_out_weight, cfg,
    )

Contrato de intermedios (ver README.md de backward/):
    El forward se invoca con save_intermediates=True. El dict `saved` que
    devuelva se consume en el backward:
      - Modo lean (recomendado): z, coords, x_hat_por_head, mean_por_head,
        rsqrt_por_head  (~300 MB a N=65536).
      - Modo fat (debug/N pequeño): además B_por_head, phi_por_head,
        modes_por_head (OOM a N>=16384, NO usar en entrenamiento).
      - saved=None: el backward re-ejecuta el forward de referencia.
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Optional, Tuple

import torch

try:  # import relativo (paquete backward/) o absoluto (layout plano del contrato)
    from .backward_impl import leviathan_backward, leviathan_forward_ref
except ImportError:  # pragma: no cover
    from backward_impl import leviathan_backward, leviathan_forward_ref

try:
    from .runtime_policy import compact_spline_requested
except ImportError:  # pragma: no cover
    from runtime_policy import compact_spline_requested

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Standalone kernel layouts may need their parent for legacy imports. In the
# installed package this directory would shadow Hugging Face's transformers
# with our own cut_cross_entropy/transformers adapters.
if __package__ != "cut_cross_entropy.leviathan" and _BASE not in sys.path:
    sys.path.insert(0, _BASE)


def _load_forward_impl():
    """Resolve the kernel forward across layouts (package or flat).

    Priority: the package's OWN forward_impl (relative import — this file's
    sibling, always current) -> top-level forward_impl -> forward.forward_impl
    (original subpackage layout) -> CPU reference.  The legacy layouts can
    hold a STALE copy (a sync bug caused the autotune wrapper to run from
    forward/forward_impl.py while the package had the raw launch — fixed
    by preferring the package module, 2026-08-07).
    """
    import importlib

    try:
        from .forward_impl import leviathan_forward  # type: ignore

        return leviathan_forward
    except ImportError:
        pass
    for mod_name in ("forward_impl", "forward.forward_impl"):
        try:
            mod = importlib.import_module(mod_name)
            return mod.leviathan_forward
        except Exception:
            continue
    return leviathan_forward_ref


def _load_triton_backward():
    """backward_kernels.leviathan_backward_triton si existe; si no, None."""
    try:
        from .backward_kernels import leviathan_backward_triton  # type: ignore
    except ImportError:
        try:
            from backward_kernels import leviathan_backward_triton  # type: ignore
        except Exception:
            return None
    return leviathan_backward_triton


_leviathan_backward_triton = _load_triton_backward()


def leviathan_backward_triton_or_torch(grad_out, params, cfg, saved, ids,
                                       chunk):
    """Triton backward when supported, else the verified torch fallback."""
    compact_required = compact_spline_requested() or (
        isinstance(saved, dict) and bool(saved.get("compact_spline", False))
    )
    if _leviathan_backward_triton is not None:
        try:
            grads = _leviathan_backward_triton(grad_out, params, cfg, saved,
                                               ids)
            if grads is not None:
                return grads
        except (RuntimeError, TypeError, ValueError):
            if compact_required:
                raise
    if compact_required:
        raise RuntimeError(
            "compact Leviathan backward was requested but Triton did not "
            "accept the configuration"
        )
    return leviathan_backward(
        grad_out,
        params,
        cfg,
        saved=saved,
        ids=ids,
        chunk=chunk,
    )


_leviathan_forward = _load_forward_impl()
#: True si el backward está conectado al paquete de kernels forward (no al fallback).
_HAS_KERNEL_FORWARD: bool = _leviathan_forward is not leviathan_forward_ref

_PARAM_KEYS = (
    "codebooks",
    "head_proj_weight",
    "head_norm_weight",
    "head_norm_bias",
    "head_spline_delta",
    "head_out_weight",
)


def _run_forward(ids, params, cfg, variant):
    try:
        return _leviathan_forward(
            ids,
            params,
            cfg,
            save_intermediates=True,
            variant=variant,
        )
    except (RuntimeError, TypeError, ValueError, AttributeError):
        if compact_spline_requested():
            raise
        # Unsupported config / wrong dtype / no CUDA -> the differentiable
        # reference forward.  The reference intentionally has no variant
        # switch: it is the semantic fallback for every requested variant.
        return leviathan_forward_ref(
            ids,
            params,
            cfg,
            save_intermediates=True,
        )


def _run_backward(ctx, grad_out, params, ids):
    chunk = getattr(ctx.cfg, "backward_chunk", None) or 8192
    return leviathan_backward_triton_or_torch(
        grad_out,
        params,
        ctx.cfg,
        ctx.saved_intermediates,
        ids,
        chunk,
    )


class LeviathanFunction(torch.autograd.Function):
    """Forward/backward LEV con autograd. Entrada discreta (ids) sin gradiente."""

    @staticmethod
    def forward(
        ctx,
        ids: torch.Tensor,
        codebooks: torch.Tensor,
        head_proj_weight: torch.Tensor,
        head_norm_weight: torch.Tensor,
        head_norm_bias: torch.Tensor,
        head_spline_delta: torch.Tensor,
        head_out_weight: torch.Tensor,
        cfg: Any,
        variant: str = "exact",
    ) -> torch.Tensor:
        params: Dict[str, torch.Tensor] = {
            "codebooks": codebooks,
            "head_proj_weight": head_proj_weight,
            "head_norm_weight": head_norm_weight,
            "head_norm_bias": head_norm_bias,
            "head_spline_delta": head_spline_delta,
            "head_out_weight": head_out_weight,
        }
        embeds, saved = _run_forward(ids, params, cfg, variant)

        ctx.cfg = cfg
        ctx.saved_intermediates = saved
        ctx.save_for_backward(
            ids,
            codebooks,
            head_proj_weight,
            head_norm_weight,
            head_norm_bias,
            head_spline_delta,
            head_out_weight,
        )
        return embeds

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
        (
            ids,
            codebooks,
            head_proj_weight,
            head_norm_weight,
            head_norm_bias,
            head_spline_delta,
            head_out_weight,
        ) = ctx.saved_tensors
        params: Dict[str, torch.Tensor] = {
            "codebooks": codebooks,
            "head_proj_weight": head_proj_weight,
            "head_norm_weight": head_norm_weight,
            "head_norm_bias": head_norm_bias,
            "head_spline_delta": head_spline_delta,
            "head_out_weight": head_out_weight,
        }
        grads = _run_backward(ctx, grad_out, params, ids)
        return (
            None,  # ids: entrada discreta, sin gradiente
            grads["codebooks"],
            grads["head_proj_weight"],
            grads["head_norm_weight"],
            grads["head_norm_bias"],
            grads["head_spline_delta"],
            grads["head_out_weight"],
            None,  # cfg
            None,  # variant
        )


class LeviathanFunctionWithGrid(torch.autograd.Function):
    """Autograd wrapper that keeps an explicit knot grid and chunked backward."""

    @staticmethod
    def forward(
        ctx,
        ids: torch.Tensor,
        codebooks: torch.Tensor,
        head_proj_weight: torch.Tensor,
        head_norm_weight: torch.Tensor,
        head_norm_bias: torch.Tensor,
        head_spline_delta: torch.Tensor,
        head_out_weight: torch.Tensor,
        knot_grid: torch.Tensor,
        cfg: Any,
        variant: str = "exact",
    ) -> torch.Tensor:
        params: Dict[str, torch.Tensor] = {
            "codebooks": codebooks,
            "head_proj_weight": head_proj_weight,
            "head_norm_weight": head_norm_weight,
            "head_norm_bias": head_norm_bias,
            "head_spline_delta": head_spline_delta,
            "head_out_weight": head_out_weight,
            "knot_grid": knot_grid,
        }
        embeds, saved = _run_forward(ids, params, cfg, variant)
        ctx.cfg = cfg
        ctx.saved_intermediates = saved
        ctx.save_for_backward(
            ids,
            codebooks,
            head_proj_weight,
            head_norm_weight,
            head_norm_bias,
            head_spline_delta,
            head_out_weight,
            knot_grid,
        )
        return embeds

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
        (
            ids,
            codebooks,
            head_proj_weight,
            head_norm_weight,
            head_norm_bias,
            head_spline_delta,
            head_out_weight,
            knot_grid,
        ) = ctx.saved_tensors
        params: Dict[str, torch.Tensor] = {
            "codebooks": codebooks,
            "head_proj_weight": head_proj_weight,
            "head_norm_weight": head_norm_weight,
            "head_norm_bias": head_norm_bias,
            "head_spline_delta": head_spline_delta,
            "head_out_weight": head_out_weight,
            "knot_grid": knot_grid,
        }
        grads = _run_backward(ctx, grad_out, params, ids)
        return (
            None,  # ids
            grads["codebooks"],
            grads["head_proj_weight"],
            grads["head_norm_weight"],
            grads["head_norm_bias"],
            grads["head_spline_delta"],
            grads["head_out_weight"],
            None,  # knot_grid is a fixed buffer
            None,  # cfg
            None,  # variant
        )


def leviathan_apply(
    ids: torch.Tensor,
    params: Dict[str, torch.Tensor],
    cfg: Any,
    *,
    variant: str = "exact",
) -> torch.Tensor:
    """Conveniencia: apply() con dict de params.

    An explicit ``knot_grid`` is carried through a grid-aware custom autograd
    wrapper so the reference fallback remains chunked and keeps the original
    parameter tensors connected to autograd.  The normal path retains the
    chunked custom backward used by the kernel integration.
    """
    if __package__ == "cut_cross_entropy.leviathan" and torch.is_grad_enabled() and any(
        params[k].requires_grad for k in _PARAM_KEYS
    ):
        from ..training_notices import _announce

        _announce("leviathan")
        if variant == "fast":
            _announce("leviathan_fast")
    if "knot_grid" in params:
        return LeviathanFunctionWithGrid.apply(
            ids,
            *[params[k] for k in _PARAM_KEYS],
            params["knot_grid"],
            cfg,
            variant,
        )
    return LeviathanFunction.apply(
        ids,
        *[params[k] for k in _PARAM_KEYS],
        cfg,
        variant,
    )
