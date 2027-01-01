"""The worked example in assets/leviathan_kernel.svg."""

import torch

from cut_cross_entropy.leviathan.core import LeviathanConfig, LeviathanGenerator


@torch.no_grad()
def test_leviathan_diagram():
    cfg = LeviathanConfig(
        vocab_size=64,
        hidden_size=4,
        generator_d_seed=2,
        generator_num_modes=2,
        generator_num_knots=3,
        generator_k=3,
        generator_krank=2,
        dtype=torch.float32,
    )
    gen = LeviathanGenerator(cfg)
    for p in gen.parameters():
        p.zero_()
    gen.head_norm_weight.fill_(1)
    gen.codebooks[0, 1, 0] = 0.5
    gen.codebooks[1, 2] = torch.tensor([0.5, -0.5])
    gen.codebooks[2, 3, 1] = -0.5
    gen.head_spline_delta[0, 0, 1, 0] = 0.4
    gen.head_spline_delta[0, 1, :, 0] = -0.2
    gen.head_spline_delta[0, 1, :, 1] = -0.4
    gen.head_spline_delta[1, 1, :, 1] = -0.5
    gen.head_out_weight[0] = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]])
    gen.head_out_weight[1] = torch.tensor([[-0.04, 0, -1.04, 0], [0, 0.8, 0, 0.8]])
    ids = torch.tensor([27])
    coords = gen._base_k_decompose(ids)
    assert coords.tolist() == [[1, 2, 3]]
    z = gen.codebooks[torch.arange(3), coords[0]].sum(0)
    torch.testing.assert_close(z, torch.tensor([1.0, -1.0]))
    basis = gen._bspline_basis(torch.tensor([[0.5, 0.5]]))
    torch.testing.assert_close(basis[0, 0], torch.tensor([0.125, 0.75, 0.125]))
    for i, pair in enumerate(([1.04, 0.6], [1.0, 0.5])):
        m = gen._tensor_product(basis, 1 + gen.head_spline_delta[i])
        torch.testing.assert_close(m[0], torch.tensor(pair))
    torch.testing.assert_close(gen(ids)[0], torch.tensor([1.0, 1.0, 0.0, 1.0]))
