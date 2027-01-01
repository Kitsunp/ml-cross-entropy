"""Compaction follows input positions within each sequence, including sliced labels."""

import itertools

import pytest
import torch

from cut_cross_entropy.utils import _build_flat_valids


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("ignore", [-100, 0, 6, 9])
@pytest.mark.parametrize("vocab", [None, 7])
def test_flat_valid_offsets_match_independent_row_scan(device, ignore, vocab):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    for prefix, stride, shift in itertools.product([(), (0,), (3,), (2, 3)], [1, 2], [0, 1, 4]):
        data = torch.arange(5 * stride).repeat((*prefix, 1)).reshape((*prefix, 5 * stride))
        data = data + torch.arange(data.numel() // (5 * stride)).reshape((*prefix, 1)) - 2
        data[..., -stride] = -100
        labels = data.to(device)[..., ::stride]
        snapshot = labels.clone()
        expected = [
            i - shift
            for i, value in enumerate(labels.flatten().tolist())
            if i % 5 >= shift and value != ignore and (vocab is None or 0 <= value < vocab)
        ]
        actual = _build_flat_valids(labels, ignore, shift, vocab)
        if shift == 0 and len(expected) == labels.numel():
            assert actual is None
        else:
            assert actual is not None and actual.dtype == torch.int32
            assert actual.is_contiguous() and actual.tolist() == expected
        torch.testing.assert_close(snapshot, labels)


def test_full_unshifted_rows_need_no_index_vector():
    labels = torch.arange(12).reshape(2, 2, 3)
    assert _build_flat_valids(labels, -100, 0, 12) is None
    expected = torch.tensor([0, 1, 3, 4, 6, 7, 9, 10], dtype=torch.int32)
    torch.testing.assert_close(_build_flat_valids(labels, -100, 1, 12), expected)
