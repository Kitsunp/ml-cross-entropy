"""CPU contracts for the legacy adapter and generators with their own dispatch."""

import copy

import pytest
import torch
from torch import nn

from cut_cross_entropy.leviathan import (
    LeviathanConfig,
    LeviathanGenerator,
    make_triton_leviathan_generator,
    replace_leviathan_generator,
)


def _config():
    return LeviathanConfig(
        vocab_size=64,
        hidden_size=8,
        generator_d_seed=4,
        generator_num_modes=2,
        generator_num_knots=5,
        generator_krank=3,
        dtype=torch.float32,
    )


class _ModernGenerator(LeviathanGenerator):
    """The caller owns masking, the shared coordinate and an instance switch."""

    def __init__(self, config):
        super().__init__(config)
        self.use_leviathan_triton = False

    def forward(
        self,
        token_ids,
        *,
        meap_mask_embedding=None,
        meap_mask_token_id=None,
        return_jtok_geometry=False,
        dynamics_valid_mask=None,
    ):
        self.observed_mask = dynamics_valid_mask
        out = super().forward(token_ids)
        if meap_mask_embedding is not None:
            out = torch.where(
                token_ids.eq(meap_mask_token_id).unsqueeze(-1), meap_mask_embedding, out
            )
        if not return_jtok_geometry:
            return out
        digits = self._base_k_decompose(token_ids)
        seed = sum(self.codebooks[i][digits[..., i]] for i in range(self.k))
        return out, torch.sigmoid(seed)


def _outputs_and_grads(module):
    ids = torch.tensor([[27, 0, 63], [2, 27, 19]])
    valid = ids.ne(27)
    mask = torch.arange(module.hidden_size, dtype=torch.float32, requires_grad=True)
    out, x = module(
        ids,
        return_jtok_geometry=True,
        meap_mask_embedding=mask,
        meap_mask_token_id=27,
        dynamics_valid_mask=valid,
    )
    assert module.observed_mask is valid
    torch.testing.assert_close(out[~valid], mask.to(out.dtype).expand(2, -1))
    parameters = [p for p in module.parameters() if p.requires_grad]
    grads = torch.autograd.grad(out.sum() + x.sum(), [mask, *parameters])
    torch.testing.assert_close(grads[0], torch.full_like(mask, 2))
    assert grads[1].count_nonzero()  # Codebooks receive the shared-seed gradient.
    return out, x, grads


@pytest.mark.parametrize("enabled", [True, False])
def test_instance_dispatch_preserves_model_parameters_and_extended_calls(enabled):
    model = nn.Module()
    model.model = nn.Module()
    original = _ModernGenerator(_config()).eval()
    model.model.token_generator = original
    original.head_norm_bias.requires_grad_(False)
    original.head_out_weight = nn.Parameter(original.head_out_weight.detach().double())
    reference = copy.deepcopy(original)
    parameters = dict(original.named_parameters())
    grid = original.knot_grid

    assert replace_leviathan_generator(model, use_kernel=enabled) is model
    assert model.model.token_generator is original
    assert original.use_leviathan_triton is enabled
    assert not original.training and original.knot_grid is grid
    assert original.state_dict().keys() == reference.state_dict().keys()
    for name, p in original.named_parameters():
        ref = reference.get_parameter(name)
        assert p is parameters[name] and p.requires_grad == ref.requires_grad
        assert p.device == ref.device and p.dtype == ref.dtype
    torch.testing.assert_close(
        _outputs_and_grads(original), _outputs_and_grads(reference), rtol=0, atol=0
    )
    replace_leviathan_generator(model, use_kernel=not enabled)
    assert model.model.token_generator is original
    assert original.use_leviathan_triton is not enabled


def test_factory_delegates_extended_calls_to_the_reference():
    reference = _ModernGenerator(_config()).eval()
    adapted = make_triton_leviathan_generator(_ModernGenerator)(_config()).eval()
    adapted.load_state_dict(reference.state_dict())
    adapted.use_leviathan_triton = True
    torch.testing.assert_close(
        _outputs_and_grads(adapted), _outputs_and_grads(reference), rtol=0, atol=0
    )


def test_legacy_generator_is_adapted_once_and_can_be_reenabled():
    model = nn.Module()
    original = LeviathanGenerator(_config()).eval()
    model.token_generator = original
    replace_leviathan_generator(model, use_kernel=False)
    adapted = model.token_generator
    assert adapted is not original and not adapted.use_leviathan_triton
    replace_leviathan_generator(model, use_kernel=True)
    assert model.token_generator is adapted and adapted.use_leviathan_triton
    ids = torch.tensor([0, 27, 63])
    torch.testing.assert_close(adapted(ids), original(ids), rtol=0, atol=0)
    with pytest.raises(TypeError, match="unexpected keyword"):
        adapted(ids, unsupported=True)
