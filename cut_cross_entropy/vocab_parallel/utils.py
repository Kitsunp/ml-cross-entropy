# Copyright (C) 2024 Apple Inc. All Rights Reserved.
from dataclasses import dataclass

import torch
import torch.distributed
from typing_extensions import Self


def partition_n_into_range(n: int, rank: int, world_size: int) -> tuple[int, int]:
    start = rank * (n // world_size) + min(rank, n % world_size)
    stop = start + n // world_size + (1 if rank < (n % world_size) else 0)

    return start, stop


@dataclass
class VocabParallelOptions:
    """Options to configure vocab parallel loss computation

    :param start: The start index for this rank's range in the vocab.
    :param stop: The ending index (non-inclusive).
    :param group: The distributed process group defining the world for this vocab parallel rank.
    :param reduce_e_grad: Whether or not to all_reduce/synchronize the gradient for the embedding
        matrix across all ranks. This typically should be true, but some frameworks may require setting this to false.
    :param global_vocab_size: Size of the full vocabulary. Manual ranges must partition
        [0, global_vocab_size) without gaps or overlaps. Required on every rank for
        unequal manual shards. Omitting it declares an equal-width partition.
    """

    start: int
    stop: int
    group: torch.distributed.ProcessGroup | None = None
    reduce_e_grad: bool = True
    global_vocab_size: int | None = None

    def __post_init__(self) -> None:
        if self.start < 0 or self.stop <= self.start:
            raise ValueError("Each vocabulary shard must be a nonempty range with start >= 0.")
        if self.global_vocab_size is None:
            # A single interval cannot prove equality across the group. Reject
            # locally impossible layouts at setup without a conditional collective.
            width = self.stop - self.start
            if self.start % width or (
                torch.distributed.is_initialized() and self.stop > self.vocab_size
            ):
                raise ValueError("Unequal manual shards require global_vocab_size on every rank.")
        elif self.stop > self.global_vocab_size:
            raise ValueError("Vocabulary shard exceeds global_vocab_size.")

    @property
    def vocab_size(self) -> int:
        """The same global bound on every rank, with no metadata collective."""
        if self.global_vocab_size is not None:
            return self.global_vocab_size
        return (self.stop - self.start) * torch.distributed.get_world_size(self.group)

    @classmethod
    def from_vocab(
        cls,
        vocab_size: int,
        group: torch.distributed.ProcessGroup | None = None,
        reduce_e_grad: bool = True,
    ) -> Self:
        rank = torch.distributed.get_rank(group)
        world_size = torch.distributed.get_world_size(group)
        if vocab_size < world_size:
            raise ValueError("Vocabulary must contain at least one class per rank.")

        start, stop = partition_n_into_range(vocab_size, rank, world_size)

        return cls(start, stop, group, reduce_e_grad, global_vocab_size=vocab_size)


@torch.compile(fullgraph=True)
def vp_reduce_lse(vp_lse: torch.Tensor, pg: torch.distributed.ProcessGroup | None) -> torch.Tensor:
    lse_max = vp_lse.clone()
    torch.distributed.all_reduce(lse_max, op=torch.distributed.ReduceOp.MAX, group=pg)

    lse = (vp_lse - lse_max).exp()
    torch.distributed.all_reduce(lse, group=pg)
    return lse_max + lse.log()


@torch.compile(fullgraph=True)
def vp_reduce_correct_logit(
    vp_correct_logit: torch.Tensor,
    pg: torch.distributed.ProcessGroup | None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    correct_logit = vp_correct_logit.to(dtype=dtype, copy=True)
    torch.distributed.all_reduce(correct_logit, group=pg)
    return correct_logit


@torch.compile(fullgraph=True)
def vp_reduce_mean_logit(
    vp_lse: torch.Tensor,
    vp_mean_logit: torch.Tensor,
    lse: torch.Tensor,
    pg: torch.distributed.ProcessGroup | None,
) -> torch.Tensor:
    mean_logit = (vp_lse - lse).exp() * vp_mean_logit
    torch.distributed.all_reduce(mean_logit, group=pg)
    return mean_logit


@torch.compile(fullgraph=True)
def vp_reduce_e_grad(
    e_grad: torch.Tensor,
    pg: torch.distributed.ProcessGroup | None,
) -> torch.Tensor:
    reduced_grad = e_grad.to(dtype=torch.float32, copy=True)
    torch.distributed.all_reduce(reduced_grad, group=pg)

    return reduced_grad.type_as(e_grad)


class _VocabParallelReduceEGradHook(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, e: torch.Tensor, pg: torch.distributed.ProcessGroup | None = None
    ) -> torch.Tensor:
        ctx.pg = pg
        return e

    @staticmethod
    def backward(ctx, e_grad: torch.Tensor) -> tuple[torch.Tensor, None]:
        return vp_reduce_e_grad(e_grad, ctx.pg), None


def vp_reduce_e_grad_hook(
    e: torch.Tensor, vocab_parallel_options: VocabParallelOptions
) -> torch.Tensor:
    if vocab_parallel_options.reduce_e_grad:
        return _VocabParallelReduceEGradHook.apply(e, vocab_parallel_options.group)
    else:
        return e
