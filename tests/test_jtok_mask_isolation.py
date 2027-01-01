"""A masked row must have an identity VJP and no shared-parameter contribution."""

import pytest
import torch

from cut_cross_entropy.leviathan import jtok


def _run(*, device, width, mixture, poison, masked):
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    experts, coordinates, knots = (3 if mixture else 1), 64, 5
    n = 2 if masked else 1
    delta = torch.ones(n, width)
    z = torch.zeros(n, coordinates)
    state = torch.ones(n, width)
    coeff = torch.ones(experts, 2, coordinates, knots)
    # At z=0 the central knot has no support. At z=0.5 the finite inputs
    # below generate a product of 4.75**64, which overflows FP32.
    coeff[..., 2] = 6.0
    if masked:
        z[1] = 0.5 if poison == "overflow" else torch.nan
        if poison == "nonfinite":
            state[1] = torch.nan
    spline_out = torch.linspace(0.5, 1.5, experts * 2 * width).view(experts, 2, width)
    residual = torch.full((experts, coordinates, width), 0.001)
    scale = torch.linspace(0.5, 1.5, width)
    router = torch.linspace(-0.5, 0.5, experts)[:, None].expand(-1, width).contiguous() / width

    def train(x):
        return x.to(device=device, dtype=dtype).requires_grad_()

    delta, z, coeff, spline_out, residual, scale = map(
        train, (delta, z, coeff, spline_out, residual, scale)
    )
    params = (coeff, spline_out, residual, scale)
    inputs = (delta, z, *params)
    grid = torch.linspace(0.0, 1.0, knots, device=device)
    mask = torch.tensor([True, False], device=device) if masked else None
    options = dict(valid_mask=mask, backend="torch" if device == "cpu" else "triton")
    if mixture:
        state, router = train(state), train(router)
        inputs += (state, router)
        result, stats = jtok.jtokm_apply(
            delta, z, state, *params, router, grid, top_k=2, compute_aux=True, **options
        )
        auxiliary = jtok.jtokm_auxiliary_loss(stats, num_experts=experts, top_k=2, weight=1.0)
        assert torch.isfinite(stats["router_entropy"]) and torch.isfinite(auxiliary)
        loss = result.float().sum() + auxiliary
    else:
        result = jtok.jtok_apply(delta, z, *params, grid, **options)
        loss = result.float().sum()
    gradients = torch.autograd.grad(loss, inputs)
    if masked:
        torch.testing.assert_close(result[1], delta[1])
        torch.testing.assert_close(gradients[0][1], torch.ones_like(delta[1]))
        torch.testing.assert_close(gradients[1][1], torch.zeros_like(z[1]))
        if mixture:
            torch.testing.assert_close(gradients[6][1], torch.zeros_like(state[1]))
    return (result[0], *(g[0] if i in (0, 1, 6) else g for i, g in enumerate(gradients)))


def _check_isolation(device, width, mixture, poison):
    args = dict(device=device, width=width, mixture=mixture, poison=poison)
    clean = _run(**args, masked=False)
    actual = _run(**args, masked=True)
    torch.testing.assert_close(actual, clean, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mixture", [False, True])
@pytest.mark.parametrize("poison", ["overflow", "nonfinite"])
def test_torch_shared_gradients_exclude_invalid_rows(mixture, poison):
    _check_isolation("cpu", 8, mixture, poison)


@pytest.mark.parametrize("all_invalid", [False, True])
def test_routing_diagnostics_and_auxiliary_ignore_nonfinite_logits(all_invalid):
    logits = torch.tensor([[0.0, 0.0], [torch.nan, torch.inf]], requires_grad=True)
    selected = torch.tensor([[-1 if all_invalid else 0], [999]])
    mask = torch.tensor([not all_invalid, False])
    stats = jtok.jtokm_routing_stats(logits, selected, mask)
    expected = jtok.jtokm_routing_stats(logits[mask], selected[mask], None)
    for name in stats.keys() - {"invalid_fraction"}:
        torch.testing.assert_close(stats[name], expected[name], msg=name)
    aux = jtok.jtokm_auxiliary_loss(stats, num_experts=2, top_k=1, weight=1.0)
    assert aux.item() == (0.0 if all_invalid else 1.0)
    aux.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[~mask].count_nonzero() == 0


@pytest.mark.parametrize("invalid_id", [-1, 999])
def test_public_stats_reject_invalid_expert_ids_on_active_rows(invalid_id):
    logits = torch.zeros(2, 2)
    indices = torch.tensor([[invalid_id], [0]])
    with pytest.raises((IndexError, RuntimeError)):
        jtok.jtokm_routing_stats(logits, indices, torch.tensor([True, False]))


@pytest.mark.parametrize("tokens", [0, 2])
@pytest.mark.parametrize("mixture", [False, True])
def test_empty_or_all_padding_is_identity(tokens, mixture):
    experts = 2 if mixture else 1
    valid = torch.zeros(tokens, dtype=torch.bool)
    delta = torch.ones(tokens, 4, requires_grad=True)
    z = torch.full((tokens, 3), torch.nan, requires_grad=True)
    params = [
        torch.ones(shape, requires_grad=True)
        for shape in ((experts, 2, 3, 5), (experts, 2, 4), (experts, 3, 4), (4,))
    ]
    options = dict(valid_mask=valid, backend="torch")
    grid = torch.linspace(0, 1, 5)
    if mixture:
        state = torch.full_like(delta, torch.nan, requires_grad=True)
        router = torch.ones(experts, 4, requires_grad=True)
        result, stats = jtok.jtokm_apply(
            delta, z, state, *params, router, grid, top_k=1, compute_aux=True, **options
        )
        params.extend([state, router])
        assert stats["valid_tokens"].item() == 0
        aux = jtok.jtokm_auxiliary_loss(stats, num_experts=experts, top_k=1, weight=1.0)
        assert aux.item() == 0
    else:
        result = jtok.jtok_apply(delta, z, *params, grid, **options)
        aux = 0.0
    grads = torch.autograd.grad(result.sum() + aux, (delta, z, *params))
    torch.testing.assert_close(result, delta)
    torch.testing.assert_close(grads[0], torch.ones_like(delta))
    assert all(g.count_nonzero() == 0 for g in grads[1:])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("all_valid", [False, True])
def test_masked_router_preserves_gradient_rounding_and_compact_saved_state(dtype, all_valid):
    generator = torch.Generator().manual_seed(131)
    valid = torch.tensor([True, all_valid, True, all_valid])
    h = torch.randn(4, 32, generator=generator, dtype=dtype)
    h[~valid] = torch.nan
    original = h.clone()
    h.requires_grad_()
    upstream = torch.randn(h.shape, generator=generator)
    clean = h[valid].detach().requires_grad_()
    expected = clean * torch.rsqrt(clean.float().square().mean(-1, keepdim=True) + 1e-6)
    (expected_grad,) = torch.autograd.grad(expected, clean, upstream[valid])
    inputs = {x.untyped_storage().data_ptr() for x in (h, valid)}
    retained = {}

    def pack(x):
        storage = x.untyped_storage()
        if storage.data_ptr() not in inputs:
            retained[storage.data_ptr()] = storage.nbytes()
        return x

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
        actual = jtok._router_rms(h, valid, 1e-6)
    (grad,) = torch.autograd.grad(actual, h, upstream)
    assert sum(retained.values()) <= 4 * h.shape[0]
    torch.testing.assert_close(h, original, equal_nan=True)
    torch.testing.assert_close(actual[valid], expected, rtol=0, atol=0)
    torch.testing.assert_close(grad[valid], expected_grad, rtol=0, atol=0)
    assert actual[~valid].count_nonzero() == grad[~valid].count_nonzero() == 0


def test_masked_router_higher_derivatives_forward_ad_and_compilation():
    valid = torch.tensor([True, False, True])
    h = torch.linspace(-1, 1, 12).reshape(3, 4)
    h[1] = torch.nan
    h.requires_grad_()
    tangent = torch.ones_like(h)

    def reference(x):
        clean = x.masked_fill(~valid[:, None], 0.0)
        return clean * torch.rsqrt(clean.square().mean(-1, keepdim=True) + 1e-6)

    def masked(x):
        return jtok._router_rms(x, valid, 1e-6)

    def vjp(fn):
        return torch.autograd.grad(fn(h).sum(), h)[0]

    def hessian(fn):
        return torch.autograd.functional.hessian(lambda x: fn(x).sum(), h)

    torch.testing.assert_close(hessian(masked), hessian(reference))
    torch.testing.assert_close(
        torch.func.jvp(masked, (h,), (tangent,)),
        torch.func.jvp(reference, (h,), (tangent,)),
    )
    compiled = torch.compile(masked, backend="aot_eager", fullgraph=True)
    torch.testing.assert_close(vjp(compiled), vjp(reference))


@pytest.mark.parametrize("masked", [False, True])
def test_formula_matches_reference_with_explicit_routes(masked):
    generator = torch.Generator().manual_seed(41)
    delta = torch.randn(2, 4, generator=generator)
    z = torch.tensor([[0.1, 0.3], [0.5, 0.9]])
    modes = 3 if masked else 2
    coeff = torch.randn(1, modes, 2, 5, generator=generator) + 1.0
    out = torch.randn(1, modes, 4, generator=generator)
    residual = torch.randn(1, 2, 4, generator=generator)
    scale = torch.randn(4, generator=generator)
    grid = torch.linspace(0, 1, 5)
    indices = torch.zeros(2, 1, dtype=torch.long)
    weights = torch.ones(2, 1)
    valid = torch.tensor([True, False]) if masked else None
    if masked:
        z[1] = torch.nan
        weights[1] = torch.nan
        indices[1] = -1
    args = (delta, z, coeff, out, residual, scale)
    for tensor in (*args, weights):
        tensor.requires_grad_()
    output = jtok.jtokm_reference(
        *args,
        torch.ones(1, 4),
        grid,
        top_k=1,
        expert_idx=indices,
        selected_weights=weights,
        valid_mask=valid,
    )[0]
    expected = torch.autograd.grad(output.sum(), (*args, weights))
    direct = jtok._run_jtok_backward_formula(
        torch.ones_like(delta),
        *args,
        indices,
        weights,
        grid,
        valid if masked else torch.empty(0, dtype=torch.bool),
        norm_eps=1e-6,
        residual_scale=1.0,
        mixture=True,
    )
    torch.testing.assert_close(direct, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("mixture", [False, True])
@pytest.mark.parametrize(
    "width,poison,split",
    [
        (32, "overflow", False),
        (32, "nonfinite", False),
        (512, "nonfinite", False),
        (512, "nonfinite", True),
    ],
)
def test_triton_shared_gradients_exclude_invalid_rows(monkeypatch, mixture, width, poison, split):
    monkeypatch.setenv("JTOK_PROJECTION_SPLIT", str(int(split)))
    _check_isolation("cuda", width, mixture, poison)
