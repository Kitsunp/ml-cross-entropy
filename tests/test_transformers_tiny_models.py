"""Offline, single-layer CPU comparisons with the pinned Transformers adapters."""

from copy import deepcopy
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version

import pytest
import torch
import torch.nn.functional as F


@pytest.fixture(scope="module")
def hf_adapter():
    try:
        installed = version("transformers")
    except PackageNotFoundError:
        pytest.skip("Transformers is optional")
    if installed != "4.48.2":
        pytest.skip(f"The model adapters require transformers==4.48.2, found {installed}")

    with pytest.MonkeyPatch.context() as env:
        env.setenv("HF_HUB_OFFLINE", "1")
        env.setenv("TRANSFORMERS_OFFLINE", "1")
        env.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
        import transformers

        from cut_cross_entropy.transformers import cce_patch

        assert transformers.__version__ == installed
        yield transformers, cce_patch


@pytest.mark.parametrize("family", ["llama", "phi3", "gemma2", "mistral", "qwen2"])
def test_tiny_causal_model_matches_shifted_ce(hf_adapter, family, monkeypatch):
    hf, patch = hf_adapter
    # Instance overrides share options at module scope. Restore them after each test.
    adapter = import_module(f"cut_cross_entropy.transformers.{family}")
    monkeypatch.setattr(adapter, "_PATCH_OPTS", None)
    options = {}
    if family == "gemma2":
        # Disable the generation cache too. A small cap makes its effect measurable.
        options = dict(
            head_dim=8,
            query_pre_attn_scalar=8,
            cache_implementation=None,
            final_logit_softcapping=0.4,
        )
    cfg = hf.AutoConfig.for_model(
        family,
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        use_cache=False,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        **options,
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(37)
        reference = hf.AutoModelForCausalLM.from_config(cfg, attn_implementation="eager").eval()
    model = patch(deepcopy(reference), impl="torch_compile", filter_eps=None)

    tokens = torch.tensor([[1, 4, 6, 3, 2], [1, 7, 5, 2, 0]])
    mask = tokens.ne(0).long()
    labels = tokens.masked_fill(mask.eq(0), -100)
    # Native logits include Gemma2's final softcap. Seven shifted labels are valid.
    logits = reference(tokens, attention_mask=mask).logits
    expected = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, cfg.vocab_size), labels[:, 1:].reshape(-1)
    )
    output = model(tokens, attention_mask=mask, labels=labels)
    assert output.logits is None
    torch.testing.assert_close(output.loss, expected, rtol=2e-5, atol=2e-6)
    output.loss.backward()
    expected.backward()
    for name, parameter in reference.named_parameters():
        actual = model.get_parameter(name).grad
        torch.testing.assert_close(actual, parameter.grad, rtol=2e-4, atol=2e-5, msg=name)

    with torch.no_grad():
        torch.testing.assert_close(model(tokens, attention_mask=mask).logits, logits)
        patch(model, impl="torch_compile", reduction="none")
        losses = model(tokens, attention_mask=mask, labels=labels).loss
        per_token = F.cross_entropy(logits[:, :-1].transpose(1, 2), labels[:, 1:], reduction="none")
        torch.testing.assert_close(losses, per_token, rtol=2e-5, atol=2e-6)

        # Evaluation with train_only must still supply logits for corpus metrics.
        patch(model, impl="torch_compile", train_only=True)
        evaluation = model(tokens, attention_mask=mask, labels=labels)
        torch.testing.assert_close(evaluation.logits, logits)
        torch.testing.assert_close(evaluation.loss, expected, rtol=2e-5, atol=2e-6)
