"""The routing flag stays on the host and unused outputs have no dense cotangents."""

import pytest
import torch

from cut_cross_entropy.leviathan import LeviathanConfig, LeviathanGenerator
from cut_cross_entropy.leviathan.compiler import (
    leviathan_embedding_compiler_safe,
    leviathan_embedding_with_seed_compiler_safe,
)

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _module():
    torch.manual_seed(341)
    generator = LeviathanGenerator(LeviathanConfig()).cuda()
    ids = torch.tensor([[23, 1, 23, 1, 1], [49, 23, 1, 3, 60000]], device="cuda")
    return generator, ids


@cuda
@pytest.mark.parametrize("with_seed", [False, True])
def test_checkpoint_route_does_not_read_a_cuda_scalar(with_seed):
    model, ids = _module()
    mask = torch.zeros_like(model.head_out_weight[0, 0], requires_grad=True)
    call = (
        leviathan_embedding_with_seed_compiler_safe
        if with_seed
        else leviathan_embedding_compiler_safe
    )
    result = call(
        ids,
        dict(model.named_parameters()),
        model.config,
        model.knot_grid,
        mask_embedding=mask,
        mask_token_id=60000,
    )
    output = result[0] if with_seed else result
    flag = output.grad_fn.saved_tensors[-1]
    assert flag.device.type == "cpu" and flag.dtype == torch.int64
    assert int(flag) // 3 == 60001
    output.sum().backward()
    torch.testing.assert_close(mask.grad, torch.ones_like(mask))
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@cuda
@pytest.mark.parametrize("compiled", [False, True])
def test_seed_only_keeps_embedding_grad_zero(compiled):
    model, ids = _module()
    mask = torch.zeros_like(model.head_out_weight[0, 0], requires_grad=True)
    params = dict(model.named_parameters())

    def seed_loss(ids, mask):
        _, seed = leviathan_embedding_with_seed_compiler_safe(
            ids, params, model.config, model.knot_grid, mask_embedding=mask, mask_token_id=60000
        )
        return seed.float().sum()

    call = torch.compile(seed_loss, fullgraph=True) if compiled else seed_loss
    call(ids, mask).backward()
    digits = model._base_k_decompose(ids).reshape(-1, model.k)
    expected = torch.zeros_like(model.codebooks)
    for j in range(model.k):
        counts = torch.bincount(digits[:, j], minlength=model.b)
        expected[j] = counts[:, None]
    torch.testing.assert_close(model.codebooks.grad, expected, rtol=0, atol=0)
    for name, p in model.named_parameters():
        if name != "codebooks":
            assert p.grad is not None and torch.count_nonzero(p.grad) == 0
    torch.testing.assert_close(mask.grad, torch.zeros_like(mask))
