"""Uneven vocabulary partitions must compact the same rows before any loss collective."""

from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from cut_cross_entropy import VocabParallelOptions, linear_cross_entropy


def test_vocabulary_range_validation() -> None:
    with pytest.raises(ValueError, match="nonempty"):
        VocabParallelOptions(2, 2)
    with pytest.raises(ValueError, match="global_vocab_size"):
        VocabParallelOptions(3, 6, global_vocab_size=5)
    with pytest.raises(ValueError, match="global_vocab_size"):
        VocabParallelOptions(3, 5)


def _check_uneven_shards(rank: int, rendezvous: str) -> None:
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        group = dist.new_group([0, 1], backend="gloo", timeout=timedelta(seconds=30))
        with pytest.raises(ValueError, match="one class per rank"):
            VocabParallelOptions.from_vocab(1, group)

        # Class 4 must survive on both ranks, class 5 must be dropped on both.
        targets = torch.tensor([[0, 4, 5, 1, -100], [4, 3, -7, 0, 2]])
        e = torch.linspace(-1, 1, 30).view(2, 5, 3).requires_grad_()
        c = torch.linspace(-0.8, 1.2, 15).view(5, 3).requires_grad_()
        bias = torch.linspace(0.3, -0.2, 5).requires_grad_()
        logits = F.linear(e[:, :-1], c, bias)
        labels = targets[:, 1:]
        valid = (labels >= 0) & (labels < 5)
        expected = F.cross_entropy(logits[valid], labels[valid])
        expected_lse = torch.logsumexp(logits, dim=-1).masked_fill(~valid, 0)
        (expected + 0.1 * expected_lse.sum()).backward()

        start, stop = [(0, 1), (1, 5)][rank]
        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
            equal = VocabParallelOptions(rank * 3, rank * 3 + 3, group, False)
            assert equal.vocab_size == 6 and not equal.reduce_e_grad
            automatic = VocabParallelOptions.from_vocab(5)
            manual = VocabParallelOptions(start, stop, group, True, global_vocab_size=5)
            assert automatic.vocab_size == manual.vocab_size == 5
            reduce.assert_not_called()

        for options in (automatic, manual):
            shard = slice(options.start, options.stop)
            inputs = e.detach().requires_grad_()
            weights = c[shard].detach().requires_grad_()
            offsets = bias[shard].detach().requires_grad_()
            loss, lse = linear_cross_entropy(
                inputs,
                weights,
                targets,
                bias=offsets,
                shift=1,
                return_lse=True,
                vocab_parallel_options=options,
                impl="torch_compile",
            )
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(lse, expected_lse)
            (loss + 0.1 * lse.sum()).backward()
            torch.testing.assert_close(inputs.grad, e.grad)
            torch.testing.assert_close(weights.grad, c.grad[shard])
            torch.testing.assert_close(offsets.grad, bias.grad[shard])
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="needs Gloo")
def test_uneven_vocab_boundaries(tmp_path: Path) -> None:
    torch.multiprocessing.spawn(
        _check_uneven_shards, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2
    )
