"""CPU controls for the local gradient and hypothetical optimizer experiment."""

import copy

import pytest
import torch
import torch.nn.functional as F

from benchmark.mile_alignment import ARMS, adamw_delta, diagnose


def _model():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return torch.nn.Sequential(torch.nn.Embedding(6, 3), torch.nn.Linear(3, 6))


def _optimizer(model):
    return torch.optim.AdamW(
        model.parameters(),
        lr=0.003,
        betas=(0.6, 0.93),
        eps=1e-4,
        weight_decay=0.025,
        foreach=False,
    )


def _loss(model, b):
    logits = model(b[:, :-1]).reshape(-1, 6)
    return F.cross_entropy(logits, b[:, 1:].reshape(-1), reduction="none")


def test_adamw_bias_correction_decay_and_state_are_exact():
    model = _model().double()
    opt = _optimizer(model)
    for step in range(3):
        for p in model.parameters():
            p.grad = p.detach().sin() + step
        opt.step()
    before = copy.deepcopy(opt.state_dict())
    old = [p.detach().clone() for p in model.parameters()]
    grads = [p.cos() * -0.3 for p in old]
    delta = adamw_delta(opt, grads)
    torch.testing.assert_close(opt.state_dict(), before, rtol=0, atol=0)
    for p, g in zip(model.parameters(), grads):
        p.grad = g
    opt.step()
    for p, start, change in zip(model.parameters(), old, delta):
        torch.testing.assert_close(p, start + change, rtol=1e-12, atol=1e-14)


def test_frozen_probe_matches_real_step_and_leaves_trajectory_untouched():
    model = _model()
    opt = _optimizer(model)
    train = torch.tensor([[[0, 1, 2, 3], [1, 2, 3, 4]], [[5, 4, 0, 1], [2, 1, 5, 1]]])
    valid = train.flip(-1)
    _loss(model, train[0]).mean().backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    saved = copy.deepcopy((model.state_dict(), opt.state_dict()))
    report = diagnose(model, opt, train, valid)
    torch.testing.assert_close((model.state_dict(), opt.state_dict()), saved, rtol=0, atol=0)
    assert all(p.grad is None for p in model.parameters())
    assert list(report["probes"]) == list(ARMS)
    assert all(len(v) == len(train) for v in report["probes"].values())

    def validation(net):
        return torch.cat([_loss(net, b) for b in valid]).double().mean()

    original = validation(model)
    assert report["val_ce"] == pytest.approx(original.item())
    gv = torch.autograd.grad(original, tuple(model.parameters()))
    for i, batch in enumerate(train):
        net, optimizer = copy.deepcopy((model, opt))
        nll = _loss(net, batch)
        raw = 3 - 2 * (-nll.detach()).exp()
        (nll * raw / raw.mean()).mean().backward()
        dot = sum((g * p.grad).sum().item() for g, p in zip(gv, net.parameters()))
        optimizer.step()
        pred = sum(
            (g * (p - new)).sum().item()
            for g, p, new in zip(gv, model.parameters(), net.parameters())
        )
        expected = original.item() - validation(net).item()
        row = report["probes"]["F2"][i]
        assert row["dot"] == pytest.approx(dot, abs=1e-7)
        assert row["predicted_gain"] == pytest.approx(pred, abs=1e-7)
        assert row["observed_gain"] == pytest.approx(expected, abs=2e-7)
