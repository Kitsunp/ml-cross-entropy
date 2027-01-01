"""Adapter for the ``modeling_neollm.LeviathanGenerator`` class.

The destination project does not own NeoLLM's large modeling file.  This
module therefore supplies a drop-in subclass/factory instead of copying that
file and its unrelated transformer components into the CCE package.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .autograd_fn import _HAS_KERNEL_FORWARD
from .compiler import leviathan_embedding_compiler_safe
from .dispatch import supports


def make_triton_leviathan_generator(reference_cls: type[nn.Module]) -> type[nn.Module]:
    """Create a state-dict-compatible Triton subclass of a model generator."""

    class TritonLeviathanGenerator(reference_cls):
        use_leviathan_triton = True

        def forward(self, token_ids: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            # Only the embedding-only call belongs to this adapter. The model
            # owns MEAP, JTok geometry and any diagnostic return values.
            if args or kwargs:
                return super().forward(token_ids, *args, **kwargs)
            # This is the original model implementation's fallback boundary:
            # CPU, unsupported shapes, and an explicitly disabled kernel keep
            # using ``LeviathanGenerator.forward`` unchanged.
            if (
                not self.use_leviathan_triton
                or not token_ids.is_cuda
                or not _HAS_KERNEL_FORWARD
                or not supports(self.config, dtype_override=self.codebooks.dtype)
            ):
                return super().forward(token_ids)

            params = {
                "codebooks": self.codebooks,
                "head_proj_weight": self.head_proj_weight,
                "head_norm_weight": self.head_norm_weight,
                "head_norm_bias": self.head_norm_bias,
                "head_spline_delta": self.head_spline_delta,
                "head_out_weight": self.head_out_weight,
            }
            return leviathan_embedding_compiler_safe(
                token_ids,
                params,
                self.config,
                self.knot_grid,
            )

    TritonLeviathanGenerator.__name__ = f"{reference_cls.__name__}Triton"
    TritonLeviathanGenerator.__qualname__ = TritonLeviathanGenerator.__name__
    return TritonLeviathanGenerator


def replace_leviathan_generator(
    model: nn.Module,
    *,
    use_kernel: bool = True,
) -> nn.Module:
    """Enable or disable Leviathan dispatch without changing state names.

    Generators exposing their own switch keep their parameters and forward
    contract. Legacy generators are replaced with a subclass, so call this
    before constructing the optimizer, wrapping with FSDP or compiling.
    The returned object is the same model instance.
    """
    container: Any = getattr(model, "model", model)
    generator = getattr(container, "token_generator", None)
    if generator is None:
        raise ValueError(
            "The model has no `token_generator`; construct NeoLLM with "
            "`use_token_generator=True` first."
        )

    # Modern generators set this flag on the instance, possibly to False.
    if hasattr(generator, "use_leviathan_triton"):
        generator.use_leviathan_triton = bool(use_kernel)
        return model

    triton_cls = make_triton_leviathan_generator(type(generator))
    replacement = triton_cls(generator.config)
    first_parameter = next(generator.parameters())
    original_requires_grad = {
        name: parameter.requires_grad
        for name, parameter in generator.named_parameters()
    }
    original_knot_grid = getattr(generator, "knot_grid", None)
    if original_knot_grid is not None:
        original_knot_grid = original_knot_grid.detach().clone()
    replacement.to(device=first_parameter.device, dtype=first_parameter.dtype)
    if original_knot_grid is not None:
        # ``knot_grid`` is a non-persistent buffer.  Restore it after the
        # module cast so an FP32 grid is not rounded to BF16 by replacement.
        replacement._buffers["knot_grid"] = original_knot_grid.to(
            device=first_parameter.device
        )
    replacement.load_state_dict(generator.state_dict(), strict=True)
    for name, parameter in replacement.named_parameters():
        if name in original_requires_grad:
            parameter.requires_grad_(original_requires_grad[name])
    replacement.train(generator.training)
    replacement.use_leviathan_triton = bool(use_kernel)
    container.token_generator = replacement
    return model


def apply_neollm_jtok(
    jtok_module: nn.Module,
    delta_m: torch.Tensor,
    z_tilde: torch.Tensor,
    *,
    router_state: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    compute_aux: bool = False,
    backend: str = "auto",
    return_dynamics_checkpoints: bool = False,
) -> tuple[
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
] | tuple[
    torch.Tensor,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    tuple[torch.Tensor, torch.Tensor, torch.Tensor],
]:
    """Dispatch a NeoLLM ``LeviathanJTok`` module to the external kernel.

    The adapter is intentionally structural: it reads the parameters already
    owned by ``LeviathanJTok`` and creates no persistent parameters or buffers.
    ``backend='torch'`` is the dense reference used for fair
    ``torch.compile(max-autotune)`` comparisons; ``backend='triton'`` is strict
    and raises when the external CUDA path is unavailable.  The default
    ``backend='auto'`` is capability dispatch for library callers and should be
    selected explicitly by a model integration.

    This function is never called by legacy Leviathan.  A model must opt into
    it only when ``use_jtok`` is true, so disabling JTok continues to call the
    original generator and kernel without constructing router or surface work.
    """
    from .jtok import jtok_apply, jtokm_apply

    required = (
        "spline_coeff",
        "W_out",
        "W_res",
        "scaler",
        "knot_grid",
        "norm_eps",
    )
    missing = [name for name in required if not hasattr(jtok_module, name)]
    if missing:
        raise TypeError(
            "jtok_module does not expose the NeoLLM JTok parameter contract; "
            f"missing {', '.join(missing)}"
        )

    if bool(getattr(jtok_module, "use_mixture", False)):
        if router_state is None:
            raise ValueError("JTok-M requires router_state")
        router = getattr(jtok_module, "router", None)
        if router is None or not hasattr(router, "weight"):
            raise TypeError("JTok-M module must expose router.weight")
        output, stats = jtokm_apply(
            delta_m,
            z_tilde,
            router_state,
            jtok_module.spline_coeff,
            jtok_module.W_out,
            jtok_module.W_res,
            jtok_module.scaler,
            router.weight,
            jtok_module.knot_grid,
            top_k=int(jtok_module.top_k),
            valid_mask=valid_mask,
            norm_eps=float(jtok_module.norm_eps),
            residual_scale=float(jtok_module.jtokm_residual_scale),
            compute_aux=compute_aux,
            backend=backend,  # type: ignore[arg-type]
            return_dynamics_checkpoints=return_dynamics_checkpoints,
        )
        # NeoLLM's decoder-layer output contract predates the richer kernel
        # diagnostics and consumes exactly (P_sum, n_sum, T).  Keep that
        # contract stable; callers that need load CV/entropy/etc. can call
        # jtokm_apply directly, which returns the complete metrics mapping.
        compact_stats = (
            (stats["p_sum"], stats["f_sum"], stats["valid_tokens"])
            if stats is not None and compute_aux
            else None
        )
        if return_dynamics_checkpoints:
            return output, compact_stats, stats["dynamics_checkpoints"]
        return output, compact_stats

    output = jtok_apply(
        delta_m,
        z_tilde,
        jtok_module.spline_coeff,
        jtok_module.W_out,
        jtok_module.W_res,
        jtok_module.scaler,
        jtok_module.knot_grid,
        valid_mask=valid_mask,
        norm_eps=float(jtok_module.norm_eps),
        backend=backend,  # type: ignore[arg-type]
        return_dynamics_checkpoints=return_dynamics_checkpoints,
    )
    if return_dynamics_checkpoints:
        output, checkpoints = output
        return output, None, checkpoints
    return output, None


__all__ = [
    "apply_neollm_jtok",
    "make_triton_leviathan_generator",
    "replace_leviathan_generator",
]
