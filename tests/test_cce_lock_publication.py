"""Check all rows of the shared forward reduction, including the last warp."""

import pytest
import torch

from cut_cross_entropy.cce_lse_forward import cce_lse_forward_kernel


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("topk", [False, True])
def test_lock_forward_preserves_all_tiles(monkeypatch, topk):
    # With the default schedule, two vocabulary tiles compete per row tile.
    # The 3-column tail runs separately. Check against dense logits, since two
    # lock-based invocations could both lose the same contribution.
    monkeypatch.setenv("CCE_FORWARD_REDUCTION", "lock")
    generator = torch.Generator(device="cuda").manual_seed(917)
    e = torch.randint(-1, 2, (257, 128), generator=generator, device="cuda").bfloat16() / 4
    c = torch.randint(-1, 2, (259, 128), generator=generator, device="cuda").bfloat16() / 4
    targets = torch.arange(257, device="cuda")
    targets[::17] = -100
    valids = torch.where(targets != -100)[0].int()
    logits = e[valids].float() @ c.float().T
    lse = logits.logsumexp(-1)
    moment = (logits.softmax(-1) * logits).sum(-1)
    errors = []
    for _ in range(32):
        result = cce_lse_forward_kernel(
            e, c, valids=valids, targets=targets, return_mean_logit=True, return_topk=topk
        )
        errors.extend([(result.lse - lse).abs().max(), (result.mean_logit - moment).abs().max()])
    worst = torch.stack(errors).max()
    assert worst.item() < 2e-6
