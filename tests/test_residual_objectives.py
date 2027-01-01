"""Check optional, label-dependent MiLe variants against dense FP64."""

import math

import pytest
import torch

from cut_cross_entropy import LinearCrossEntropy, linear_cross_entropy, linear_mile_loss

RULES = ("target_residual", "confidence_residual")
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _dense(e, c, y, b, mask, rule, reduction, shift=1, softcap=None):
    vocab = c.size(0)
    targets = y[..., shift:]
    keep = (targets >= 0) & (targets < vocab)
    logits = e[..., : targets.size(-1), :][keep].double() @ c.double().T
    # Native CCE rounds each GEMM result to input precision before bias
    # addition. Keep the score, normalization and entropy oracle in FP64.
    if e.is_cuda:
        logits = logits.to(e.dtype)
    if b is not None:
        logits = logits + b.to(logits.dtype)
    logits = logits.double()
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    lse = logits.logsumexp(-1)
    lp = logits.log_softmax(-1)
    nll = -lp.gather(1, targets[keep].long()[:, None]).flatten()
    with torch.no_grad():
        residual = 1 - (-nll).exp()
        if rule == "confidence_residual" and vocab > 1:
            residual *= 1 + (lp * lp.exp()).sum(1) / math.log(vocab)
        score = 1 + 2 * residual
        if mask is None:
            weight = score / score.mean()
        else:
            selected = mask[..., : targets.size(-1)][keep]
            weight = torch.empty_like(score)
            for members in (selected, ~selected):
                if members.any():
                    weight[members] = score[members] / score[members].mean()
    loss = nll * weight
    if reduction == "none":
        loss = loss.new_zeros(targets.shape).masked_scatter(keep, loss)
    elif reduction == "mean" and loss.numel():
        loss = loss.mean()
    else:
        loss = loss.sum()
    return loss, nll.sum() / max(1, nll.numel()), lse


def _inputs(device, vocab=41, dtype=torch.float32):
    generator = torch.Generator().manual_seed(683)
    e, c, b = (
        (torch.randn(shape, generator=generator) * scale).to(device, dtype).requires_grad_()
        for shape, scale in [((3, 13, 32), 0.45), ((vocab, 32), 0.75), ((vocab,), 0.2)]
    )
    y = torch.randint(vocab, (3, 13), generator=generator).to(device)
    y[0, 2:5] = -100
    y[1, 4] = vocab
    y[2, 1] = -2
    mask = torch.rand((3, 13), generator=generator).to(device) < 0.4
    return e, c, y, b, mask


@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("vocab,chunk", [(1, 1), (41, 3), (41, 50)])
def test_reference_and_vjp(rule, reduction, vocab, chunk):
    e, c, y, b, mask = _inputs("cpu", vocab)
    got = linear_mile_loss(
        e, c, y, b, shift=2, reduction=reduction, rule=rule, group_mask=mask, chunk_size=chunk
    )
    ref, _, _ = _dense(e, c, y, b, mask, rule, reduction, shift=2)
    coeff = torch.linspace(0.1, 2.0, ref.numel()).reshape(ref.shape)
    torch.testing.assert_close(got, ref.float(), atol=4e-6, rtol=2e-6)
    got_grads = torch.autograd.grad((got * coeff).sum(), (e, c, b))
    ref_grads = torch.autograd.grad((ref * coeff).sum(), (e, c, b))
    torch.testing.assert_close(got_grads, ref_grads, rtol=2e-5, atol=3e-6)


@pytest.mark.parametrize("rule", RULES)
def test_reject_unsupported_compositions(rule):
    e, c, y, b, _ = _inputs("cpu")
    for kwargs in (
        {"mile_enabled": False},
        {"mile_enabled": True, "mile_gamma": 2.0},
        {"mile_enabled": True, "mile_min_ess_fraction": 0.5},
        {"mile_enabled": True, "impl": "torch_compile"},
    ):
        with pytest.raises(ValueError, match="mile_rule"):
            linear_cross_entropy(e, c, y, b, mile_rule=rule, **kwargs)
    with pytest.raises(ValueError, match="mile_rule"):
        linear_cross_entropy(
            e, c, y[..., None], b, mile_rule=rule, mile_enabled=True, patch_training_enabled=True
        )
    with pytest.raises(ValueError, match="mile_rule"):
        linear_mile_loss(e, c, y, b, rule=rule, gamma=0)
    with pytest.raises(ValueError, match="Unknown mile_rule"):
        linear_mile_loss(e, c, y, b, rule="typo")


@cuda
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("reduction", ["mean", "sum", "none"])
@pytest.mark.parametrize("shift,cap", [(0, None), (1, 2.5)])
def test_native_matches_independent_dense_oracle(rule, reduction, shift, cap):
    e, c, y, b, mask = _inputs("cuda", 269, torch.float16)
    ref, _, _ = _dense(e, c, y, b, mask, rule, reduction, shift=shift, softcap=cap)
    got = linear_cross_entropy(
        e,
        c,
        y,
        b,
        shift=shift,
        softcap=cap,
        mile_group_mask=mask,
        reduction=reduction,
        impl="cce_exact",
        mile_enabled=True,
        mile_rule=rule,
    )
    torch.testing.assert_close(got, ref.float(), atol=4e-4, rtol=3e-4)
    coeff = torch.linspace(0.1, 2.0, ref.numel(), device="cuda").reshape(ref.shape)
    actual = torch.autograd.grad((got * coeff).sum(), (e, c, b))
    expected = torch.autograd.grad((ref * coeff).sum(), (e, c, b))
    torch.testing.assert_close(actual, expected, rtol=3e-3, atol=3e-3)


@cuda
@pytest.mark.parametrize("rule", RULES)
@pytest.mark.parametrize("compiled", [False, True])
def test_fused_metrics_and_compiler_contract(rule, compiled):
    module = LinearCrossEntropy(
        shift=True, mile_enabled=True, mile_rule=rule, return_loss_metrics=True, impl="cce_exact"
    )
    if compiled:
        module = torch.compile(module, fullgraph=True, backend="aot_eager")
    e, c, y, b, mask = _inputs("cuda", 257, torch.bfloat16)
    for n_empty in (0, 1, 3):
        y[:n_empty] = -100
        got, stats = module(e, c, y, b, mile_group_mask=mask, return_topk=True)
        expected, mean_ce, _ = _dense(e, c, y, b, mask, rule, "mean")
        torch.testing.assert_close(got, expected.float(), atol=8e-4, rtol=5e-4)
        torch.testing.assert_close(
            stats["ntp_ce_unweighted"], mean_ce.float(), atol=8e-4, rtol=5e-4
        )
        torch.testing.assert_close(
            stats["mile_reweighting_delta"], got - stats["ntp_ce_unweighted"]
        )
        assert stats["topk_counts"].shape == (5,)
        assert not any(t.requires_grad for t in stats.values())
        actual = torch.autograd.grad(got, (e, c, b))
        ref = torch.autograd.grad(expected, (e, c, b))
        torch.testing.assert_close(actual, ref, rtol=0.02, atol=0.001)


@cuda
@pytest.mark.parametrize("rule", RULES)
def test_returned_lse_has_no_residual_multiplier(rule):
    e, c, y, b, _ = _inputs("cuda", 257, torch.float16)
    loss, lse = linear_cross_entropy(
        e, c, y, b, impl="cce_exact", mile_enabled=True, mile_rule=rule, return_lse=True, shift=1
    )
    ref, _, ref_lse = _dense(e, c, y, b, None, rule, "mean")
    got = torch.autograd.grad(loss + 0.03 * lse.sum(), (e, c, b))
    want = torch.autograd.grad(ref + 0.03 * ref_lse.sum(), (e, c, b))
    torch.testing.assert_close(got, want, rtol=0.01, atol=8e-5)


@cuda
@pytest.mark.parametrize("rule", [None, "entropy", *RULES])
@pytest.mark.parametrize("step", [1, 2])
def test_compiled_strided_labels_rebuild_the_forward_rows(rule, step):
    e, c, y, b, _ = _inputs("cuda", 257, torch.bfloat16)
    # A rectangular crop with row padding and a subsampled last dimension.
    storage = y.new_full((3, 13 * step + 4), -100)
    labels = storage[:, 1 : 1 + 13 * step : step]
    labels.copy_(y)
    assert not labels.is_contiguous()
    module = LinearCrossEntropy(
        shift=1, mile_enabled=rule is not None, mile_rule=rule or "entropy", impl="cce_exact"
    )
    compiled = torch.compile(module, fullgraph=True, backend="aot_eager")
    got = compiled(e, c, labels, b)
    ref = module(e, c, y, b)
    torch.testing.assert_close(got, ref)
    actual = torch.autograd.grad(got, (e, c, b))
    expected = torch.autograd.grad(ref, (e, c, b))
    torch.testing.assert_close(actual, expected, rtol=0.01, atol=1e-4)


@cuda
@pytest.mark.parametrize("reduction", ["lock", "split"])
def test_f2_uses_ce_projection_precision_in_both_passes(monkeypatch, reduction):
    monkeypatch.setenv("CCE_FORWARD_REDUCTION", reduction)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        e, c, y, b, _ = _inputs("cuda", 269)
        y = y.clamp(0, 268)
        # CE evaluated by the same preset supplies the recomputed logits.
        ce = linear_cross_entropy(e, c, y, b, impl="cce_exact", reduction="none")
        scaled = 3 - 2 * torch.exp(-ce.detach())
        weighted = (ce * (scaled / scaled.mean())).sum()
        f2 = linear_cross_entropy(
            e,
            c,
            y,
            b,
            impl="cce_exact",
            reduction="sum",
            mile_enabled=True,
            mile_rule="target_residual",
        )
        torch.testing.assert_close(f2, weighted, rtol=3e-6, atol=1e-5)
        ref = torch.autograd.grad(weighted, (e, c, b))
        actual = torch.autograd.grad(f2, (e, c, b))
        # Bias sees the probability before either additional TF32 gradient GEMM.
        torch.testing.assert_close(actual[-1], ref[-1], rtol=1e-5, atol=1e-5)
    finally:
        torch.set_float32_matmul_precision(previous)
