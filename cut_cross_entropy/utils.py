# Copyright (C) 2024 Apple Inc. All Rights Reserved.
import functools
import importlib.metadata
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast, overload

import packaging.version
import torch
from torch.autograd import Function

from cut_cross_entropy.constants import IGNORE_INDEX


@torch.compile(fullgraph=True)
def softcapping(logits: torch.Tensor, softcap: float) -> torch.Tensor:
    return torch.tanh(logits / softcap) * softcap


def _handle_eps(filter_eps: float | str | None, dtype: torch.dtype) -> float | None:
    if filter_eps is None:
        return None
    elif isinstance(filter_eps, float):
        return filter_eps
    elif filter_eps == "auto":
        return torch.finfo(dtype).eps / 32
    else:
        raise RuntimeError(f"Unknown eps {filter_eps=}")


def _build_flat_valids(
    targets: torch.Tensor,
    ignore_index: int,
    shift: int,
    vocab_size: int | None = None,
) -> torch.Tensor | None:
    """Return logical input offsets for the valid next-token targets.

    Mask each sequence's prefix *before* flattening. This avoids constructing
    a [valid, ndim] coordinate matrix and reducing its columns. Dtype follows
    the largest possible flattened target offset, including the shift.
    """
    if vocab_size is None:
        valid_mask = targets != ignore_index
    else:
        valid_mask = (targets >= 0) & (targets < vocab_size)
        if 0 <= ignore_index < vocab_size:
            valid_mask &= targets != ignore_index
    if shift:
        valid_mask[..., :shift] = False
    offsets = valid_mask.reshape(-1).nonzero().flatten()
    if not shift and offsets.numel() == targets.numel():
        return None
    if targets.numel() <= 2**31:
        offsets = offsets.to(torch.int32)
    return offsets.sub_(shift) if shift else offsets


def handle_reduction_none(
    batch_shape: torch.Size, valids: torch.Tensor | None, shift: int, value: torch.Tensor
) -> torch.Tensor:
    if valids is None:
        return value.view(batch_shape)

    full_value = value.new_zeros((batch_shape.numel(),))
    full_value[(valids + shift) if shift != 0 else valids] = value

    return full_value.view(batch_shape)


@torch.compile(fullgraph=True)
def compute_z_loss(
    lse: torch.Tensor,
    targets: torch.Tensor | None = None,
    shift: bool | int = False,
    ignore_index: int = IGNORE_INDEX,
    reduction: str = "mean",
) -> torch.Tensor:
    """Computes Z Loss.

    Specifically it computes z_loss = mean(||lse||_2^2).

    With targets, exclude the shifted positions equal to ``ignore_index``.
    The masked mean returns differentiable zero when every target is ignored.
    Map any other invalid class IDs to ``ignore_index`` before calling this
    helper, which has no vocabulary-size argument.
    """

    if targets is not None:
        shift = int(shift)
        if shift != 0:
            targets = targets[..., shift:]

        is_not_ignore_index = targets != ignore_index
        # Mask before squaring so a nonfinite ignored value cannot enter the VJP.
        lse = torch.where(is_not_ignore_index, lse, 0.0)
        if reduction == "mean":
            count = is_not_ignore_index.count_nonzero().clamp_min(1)
            values = lse.float() if lse.dtype in (torch.float16, torch.bfloat16) else lse
            return (values.square().sum() / count).to(lse.dtype)

    z_loss = lse.pow(2)
    if reduction == "mean":
        z_loss = z_loss.mean()
    elif reduction == "sum":
        z_loss = z_loss.sum()
    elif reduction == "none":
        pass
    else:
        raise ValueError(f"Invalid reduction: {reduction}")

    return z_loss


@functools.cache
def is_package_greater_or_equal(package: str, version: str) -> bool:
    return packaging.version.parse(importlib.metadata.version(package)) >= packaging.version.parse(
        version
    )


@functools.cache
def is_torch_greater_or_equal_2_5() -> bool:
    return is_package_greater_or_equal("torch", "2.5")


@dataclass(slots=True)
class TensorInfo:
    dtype: torch.dtype
    requires_grad: bool


if TYPE_CHECKING or is_torch_greater_or_equal_2_5():
    import torch.distributed.tensor
    from torch.distributed.device_mesh import DeviceMesh


class _ToFullTensorAllReduceHook(Function):
    @staticmethod
    def forward(ctx, tensor: torch.Tensor, device_mesh: DeviceMesh) -> torch.Tensor:
        ctx.device_mesh = device_mesh
        return tensor

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:  # type: ignore
        device_mesh = cast("DeviceMesh", ctx.device_mesh)
        grad_output = grad_output.clone()
        grad_output.div_(device_mesh.size())

        for pg in device_mesh.get_all_groups():
            torch.distributed.all_reduce(grad_output, group=pg)

        return grad_output, None


@overload
def to_full_tensor(t: torch.Tensor) -> torch.Tensor: ...


@overload
def to_full_tensor(t: None) -> None: ...


def to_full_tensor(t: torch.Tensor | None) -> torch.Tensor | None:
    if isinstance(t, torch.distributed.tensor.DTensor):
        return _ToFullTensorAllReduceHook.apply(t.full_tensor(), t.device_mesh)
    else:
        return t


@overload
def maybe_type_as(t: torch.Tensor, other: torch.Tensor) -> torch.Tensor: ...


@overload
def maybe_type_as(t: None, other: torch.Tensor) -> None: ...


def maybe_type_as(t: torch.Tensor | None, other: torch.Tensor) -> torch.Tensor | None:
    if isinstance(t, torch.Tensor):
        return t.type_as(other)
    else:
        return None


class CCEWarning(Warning):
    pass
