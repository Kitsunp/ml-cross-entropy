"""Check the causal-loss bridge without patching or downloading a model."""

import importlib.util
import math
from importlib.machinery import PathFinder
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from cut_cross_entropy.evaluation import CausalLMPerplexity


def test_leviathan_does_not_shadow_huggingface_transformers():
    import cut_cross_entropy.leviathan as lev

    # Check path resolution even if another test already imported Transformers.
    local_adapter = Path(lev.__file__).resolve().parents[1] / "transformers" / "__init__.py"
    spec = PathFinder.find_spec("transformers")
    if spec is not None and spec.origin:
        assert Path(spec.origin).resolve() != local_adapter


@pytest.fixture(scope="module")
def bridge():
    pytest.importorskip("transformers")
    # The package initializer imports five version-specific model classes.
    # This test exercises only the shared loss helper, independent of those classes.
    path = Path(__file__).parents[1] / "cut_cross_entropy" / "transformers" / "utils.py"
    spec = importlib.util.spec_from_file_location("cce_transformers_loss", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("ignored", [-100, 0, -9])
@pytest.mark.parametrize("reduction,items", [("mean", None), ("mean", 11), ("sum", 11)])
def test_shifted_loss_and_gradients_respect_ignore_index(bridge, ignored, reduction, items):
    generator = torch.Generator().manual_seed(42)
    hidden = torch.randn(2, 4, 8, generator=generator, requires_grad=True)
    head = torch.randn(6, 8, generator=generator, requires_grad=True)
    labels = torch.tensor([[4, 2, ignored, 1], [5, 3, 1, ignored]])
    opts = bridge.PatchOptions("torch_compile", reduction, None, False, False, True, True, False)
    kwargs = {} if ignored == -100 else {"ignore_index": ignored}
    loss = bridge.apply_lce(hidden, head, labels, opts, num_items_in_batch=items, **kwargs)
    logits = F.linear(hidden[:, :-1], head)
    expected = F.cross_entropy(
        logits.reshape(-1, 6),
        labels[:, 1:].reshape(-1),
        ignore_index=ignored,
        reduction="sum" if items is not None else reduction,
    )
    if items is not None and reduction == "mean":
        expected = expected / items
    torch.testing.assert_close(loss, expected)
    gradients = torch.autograd.grad(loss, (hidden, head))
    reference = torch.autograd.grad(expected, (hidden, head))
    torch.testing.assert_close(gradients, reference)


@pytest.mark.parametrize("chunk_size", [1, 3, 128])
def test_corpus_perplexity_is_partition_invariant(chunk_size):
    metric = CausalLMPerplexity(ignore_index=0, chunk_size=chunk_size)
    # Three valid targets in row zero, one in row one and none in row two.
    # Column zero cannot be a target. A padded label and an unknown class are excluded.
    labels = torch.tensor([[1, 1, 2, 0, 2], [1, 0, 1, -100, 3], [2, 0, 0, 0, 0]])
    scores = torch.arange(45, dtype=torch.float64).view(3, 3, 5).transpose(1, 2) / 10
    scores.requires_grad_()
    logp = scores.log_softmax(-1)
    nll = -(logp[0, 0, 1] + logp[0, 1, 2] + logp[0, 3, 2] + logp[1, 1, 1])
    expected = nll.detach().item() / 4
    rows = metric.preprocess_logits_for_metrics((scores, None), labels)
    assert rows.shape == (3, 2) and rows.dtype == torch.float64 and not rows.requires_grad
    assert rows[:, 1].tolist() == [3.0, 1.0, 0.0]
    full = metric(SimpleNamespace(predictions=rows))
    assert full["token_count"] == 4
    assert full["token_ce"] == pytest.approx(expected, abs=1e-13)
    assert full["perplexity"] == pytest.approx(math.exp(expected), abs=1e-13)
    for i in (2, 0, 1):
        local = metric.preprocess_logits_for_metrics(scores[i : i + 1], labels[i : i + 1])
        result = metric(local, compute_result=i == 1)
        assert result == (pytest.approx(full) if i == 1 else {})


def test_uniform_binary_corpus_resets_and_excludes_empty_intervals():
    metric = CausalLMPerplexity()
    score = torch.zeros(2, 3, 2, dtype=torch.bfloat16)
    labels = torch.zeros(2, 3, dtype=torch.int32)
    rows = metric.preprocess_logits_for_metrics(score, labels)
    result = metric(rows)
    assert result["token_count"] == 4
    assert result["perplexity"] == pytest.approx(2.0)
    assert metric(rows, compute_result=False) == {}
    metric.reset()
    for length in (0, 1, 3):
        empty = metric.preprocess_logits_for_metrics(
            score[:, :length], torch.full_like(labels[:, :length], -100)
        )
        assert metric(empty) == {"token_count": 0}


def test_corpus_evaluator_rejects_invalid_metadata_and_nonfinite_scores():
    with pytest.raises(ValueError, match="chunk_size"):
        CausalLMPerplexity(chunk_size=0)
    metric = CausalLMPerplexity()
    scores = torch.zeros(1, 3, 2)
    with pytest.raises(ValueError, match="unshifted"):
        metric.preprocess_logits_for_metrics(scores, torch.zeros(1, 2, dtype=torch.long))
    with pytest.raises(TypeError, match="int32"):
        metric.preprocess_logits_for_metrics(scores, torch.zeros(1, 3))
    with pytest.raises(ValueError, match="preprocess"):
        metric(SimpleNamespace(predictions=scores))
    scores[0, 1, 0] = float("nan")
    rows = metric.preprocess_logits_for_metrics(scores, torch.ones(1, 3, dtype=torch.long))
    with pytest.raises(ValueError, match="NLL"):
        metric(rows)
    assert metric(torch.zeros(0, 2, dtype=torch.float64)) == {"token_count": 0}
