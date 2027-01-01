"""Isolate the classifier mean penalty from the FP16-scaled CE gradient."""

import math

import pytest
import torch

from cut_cross_entropy import linear_cross_entropy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("impl", ["cce", "cce_kahan_full_c"])
@pytest.mark.parametrize("scaling", ["off", "auto"])
@pytest.mark.parametrize("fused", ["0", "1"])
@pytest.mark.parametrize("coefficient", [1e-4, 1.0])
def test_explicit_fp16_accumulation_preserves_mu_gradient(
    monkeypatch: pytest.MonkeyPatch, impl: str, scaling: str, fused: str, coefficient: float
) -> None:
    for name, value in {
        "CCE_DE_ACCUM_DTYPE": "fp16",
        "CCE_DC_ACCUM_DTYPE": "fp16",
        "CCE_FP16_ACCUM_SCALE": scaling,
        "CCE_MU_FUSED_CAST": fused,
    }.items():
        monkeypatch.setenv(name, value)

    # Eight predictions make the automatic CE accumulation scale eight.
    # Every classifier row is identical, so dE = 0. E = 0 makes dC_CE = 0.
    rows, vocab, width = 8, 32, 64
    e = torch.zeros(rows, width, device="cuda", dtype=torch.float32, requires_grad=True)
    c = torch.ones(vocab, width, device="cuda", dtype=torch.float32, requires_grad=True)
    targets = torch.arange(rows, device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, metrics = linear_cross_entropy(
            e,
            c,
            targets,
            impl=impl,
            reduction="mean",
            mu_loss_enabled=True,
            mu_loss_lambda=coefficient,
            return_loss_metrics=True,
        )

    # The penalty is lambda * ||mean(C)||^2, independent of the row count.
    ce = loss.new_tensor(math.log(vocab))
    mu = loss.new_tensor(coefficient * width)
    torch.testing.assert_close(loss, ce + mu)
    torch.testing.assert_close(metrics["ntp_ce_unweighted"], ce)
    torch.testing.assert_close(metrics["mu_loss"], mu)
    torch.testing.assert_close(metrics["mile_reweighting_delta"], torch.zeros_like(ce))
    de, dc = torch.autograd.grad(loss, (e, c))
    torch.testing.assert_close(de, torch.zeros_like(e), atol=1e-5, rtol=0)
    # Allow a single low-precision rounding, never an absolute tolerance
    # that could hide a zero or an eightfold error at the default lambda.
    torch.testing.assert_close(dc, torch.full_like(c, 2 * coefficient / vocab), atol=0, rtol=5e-3)
