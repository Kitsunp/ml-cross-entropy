"""Optional positions, sliced features and broadcast output gradients for REPO-GRAPE."""

import pytest
import torch
from test_repo_grape import _reference

from cut_cross_entropy.repo_grape import repo_grape, repo_grape_supported
from cut_cross_entropy.repo_grape import triton as kernels


def _interleave(x):
    # Fill skipped elements with a distinct finite value to expose unit-stride reads.
    return torch.stack((x, torch.full_like(x, -2.0)), -1)[..., 0]


@pytest.mark.parametrize("head_p, sliced", [(1, False), (1, True), (2, True)])
def test_cpu_launch_metadata(monkeypatch, head_p, sliced):
    """Capture both launch plans through real autograd, without running a kernel."""
    calls = {}

    class Capture:
        def __init__(self, kernel):
            self.kernel = kernel

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                calls[self.kernel.__name__] = dict(zip(self.kernel.arg_names, args)) | kwargs

            return launch

    monkeypatch.setattr(torch.library, "wrap_triton", Capture)
    q = torch.arange(192.0).view(2, 3, 4, 8).transpose(1, 2)
    k = q[:, :2]
    if sliced:
        q, k = _interleave(q), _interleave(k)
    q.requires_grad_()
    k.requires_grad_()
    heads = 4 // head_p
    z = torch.zeros(1, heads, 3).expand(2, -1, -1)
    alpha = torch.ones(heads)
    scale = torch.zeros(heads, 2)
    positions = torch.arange(3) if sliced else None
    outputs = repo_grape(q, k, z, positions, torch.ones(2), alpha, scale, 1.0)
    grad_q = torch.ones(()).expand_as(q)
    grad_k = _interleave(torch.ones_like(k))
    torch.autograd.grad(outputs, (q, k), (grad_q, grad_k))

    kernel = "_repo_grape_bwd_row_kernel" if head_p == 2 else "_repo_grape_bwd_tile_common_kernel"
    backward = calls[kernel]
    assert backward["HAS_POSITION_IDS"] == (positions is not None)
    for name, value in (("q_ptr", q), ("k_ptr", k)):
        torch.testing.assert_close(backward[name], value)
        assert backward[name].stride(-1) == 1
        if not sliced:
            assert backward[name].data_ptr() == value.data_ptr()
    for name, grad in (("q", grad_q), ("k", grad_k)):
        assert backward[f"g{name}o_stride_d"] == grad.stride(-1)
        assert backward[f"grad_{name}_out_ptr"].data_ptr() == grad.data_ptr()
    if head_p == 1:
        assert backward["grad_z_ptr"].stride(0) != 0


@pytest.mark.parametrize("train_q", [False, True])
@pytest.mark.parametrize("momentum", [0.0, 0.1])
def test_rms_only_notices(monkeypatch, train_q, momentum):
    seen = []
    monkeypatch.setattr(kernels, "_announce", seen.append)
    monkeypatch.setattr(kernels, "_repo_grape_forward_op", lambda q, k, *args: (q, k))
    q = torch.ones(1, 2, 3, 8)
    repo_grape(
        q,
        q[:, :1],
        torch.zeros(1, 2, 3),
        None,
        torch.ones(2),
        torch.ones(2),
        torch.zeros(2, 2),
        1.0,
        momentum_gamma=momentum,
        q_norm_weight=torch.ones(8, requires_grad=train_q),
        k_norm_weight=torch.ones(8, requires_grad=not train_q),
    )
    assert seen == (["repo_grouped", "repo_momentum"] if momentum else ["repo_grouped"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    "head_p, norm, layout",
    [
        (1, False, "contiguous"),
        (1, True, "sum"),
        (2, False, "sum"),
        (1, True, "sliced"),
        (2, True, "sliced"),
    ],
)
def test_forward_and_vjp_against_oracle(head_p, norm, layout):
    generator = torch.Generator(device="cuda").manual_seed(1745)

    def sample(*shape, scale=1.0, bias=0.0, grad=True):
        x = torch.randn(shape, device="cuda", generator=generator) * scale + bias
        return (_interleave(x) if layout == "sliced" else x).requires_grad_(grad)

    heads = 4 // head_p
    q, k = sample(2, 4, 5, 32), sample(2, 2, 5, 32)
    z = sample(1, heads, 5).expand(2, -1, -1)
    inv_freq = sample(8, scale=0.05, grad=False)
    alpha = sample(heads, scale=0.1, bias=0.8)
    log_scale = sample(heads, 16, scale=0.02)
    qw = sample(32, scale=0.02, bias=1.0) if norm else None
    kw = sample(32, scale=0.02, bias=1.0) if norm else None
    positions = torch.arange(5, device="cuda").unsqueeze(0) if layout == "contiguous" else None
    assert repo_grape_supported(q, k, z, inv_freq, alpha, log_scale)
    assert not repo_grape_supported(q, k, z[:1], inv_freq, alpha, log_scale)
    assert not repo_grape_supported(q[:, :0], k, z, inv_freq, alpha, log_scale)

    inputs = (q, k, z, positions, inv_freq, alpha, log_scale)
    options = dict(attention_scaling=0.9, momentum_gamma=0.1, rms_norm_eps=1e-6)
    expected = _reference(
        *inputs, qw, kw, sequence_pseudo_factor=1, output_dtype=torch.float32, **options
    )
    actual = repo_grape(*inputs, q_norm_weight=qw, k_norm_weight=kw, **options)
    torch.testing.assert_close(actual, expected, rtol=8e-6, atol=8e-6)
    variables = (q, k, z, alpha, log_scale) + ((qw, kw) if norm else ())
    if layout == "sum":
        expected_grads = torch.autograd.grad(expected[0].sum() + expected[1].sum(), variables)
        actual_grads = torch.autograd.grad(actual[0].sum() + actual[1].sum(), variables)
    else:
        upstream = tuple(sample(*out.shape, grad=False) for out in expected)
        expected_grads = torch.autograd.grad(expected, variables, upstream)
        actual_grads = torch.autograd.grad(actual, variables, upstream)
    torch.testing.assert_close(actual_grads, expected_grads, rtol=5e-5, atol=5e-5)
