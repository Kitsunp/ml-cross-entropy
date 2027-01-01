"""Independent CPU controls for held-out scalar temperature fitting."""

import json
import math

import pytest
import torch
import torch.nn.functional as F

from benchmark import mile_temperature as temp
from benchmark.mile_text import ByteLM


class Lookup(torch.nn.Module):
    def __init__(self, table):
        super().__init__()
        self.table = torch.nn.Parameter(table)
        self.head = torch.nn.Identity().eval()
        self.calls = []

    def forward(self, ids):
        assert not self.training and not torch.is_grad_enabled()
        assert not torch.is_autocast_enabled("cpu")
        self.calls.append(ids.clone())
        return self.table[ids]


def _constant(gap=1.0):
    return Lookup(torch.tensor([[gap, 0.0], [gap, 0.0]]))


def test_known_optimum_and_no_tuning_on_the_evaluation_suffix():
    # Four calibration targets with class-0 frequency 3/4, logit gap = 1.
    prefix = [1, 0, 0, 0, 1]
    results = [
        temp.compare_temperature(_constant(), torch.tensor(prefix + [i] * 15), 3, 2) for i in (0, 1)
    ]
    for result in results:
        assert result["beta"] == pytest.approx(math.log(3), abs=1e-8)
        assert result["n_cal"] == 4 and result["n_eval"] == 14
        assert result["nll_cal_scaled"] == pytest.approx(math.log(4) - 0.75 * math.log(3))
        assert result["nll_cal_raw"] > result["nll_cal_scaled"]
        assert result["confidence_scaled"] == pytest.approx(0.75)
        json.dumps(result, allow_nan=False)
    for field in ("beta", "nll_cal_raw", "nll_cal_scaled"):
        assert results[0][field] == results[1][field]
    assert results[0]["ce_scaled"] < results[0]["ce_raw"]
    assert results[1]["ce_scaled"] > results[1]["ce_raw"]
    assert [r["accuracy"] for r in results] == [1.0, 0.0]


def test_calibration_and_scoring_independent_of_pair_order_and_batch_boundaries():
    data = torch.tensor([0, 1, 0, 0, 0] + [1, 0, 1] * 5, dtype=torch.uint8)
    # The constant predictor makes permutations of targets preserve the sample.
    permuted = torch.cat((data[:1], data[1:5].flip(0), data[5:6], data[6:].flip(0)))
    original = temp.compare_temperature(_constant(), data, length=1, batch_size=1)
    other = temp.compare_temperature(_constant(), permuted, length=3, batch_size=3)
    assert original == pytest.approx(other, rel=1e-12)


@pytest.mark.parametrize("gap,target,optimal", [(1.0, 0, 2.0), (1.0, 1, 0.5), (0.0, 1, 1.0)])
def test_constrained_endpoints_and_flat_case(gap, target, optimal):
    result = temp.compare_temperature(_constant(gap), torch.full((8,), target))
    assert result["beta"] == optimal
    assert result["nll_cal_scaled"] <= result["nll_cal_raw"]


def test_brier_preserves_both_terms_for_a_nearly_certain_prediction():
    out = temp.compare_temperature(_constant(20.0), torch.zeros(8, dtype=torch.long))
    for tag, beta in (("raw", 1.0), ("scaled", out["beta"])):
        expected = 2 / (1 + math.exp(beta * 20)) ** 2
        assert out["brier_" + tag] == pytest.approx(expected, rel=1e-12, abs=0)


@pytest.mark.parametrize("size", [8, 20, 33, 36, 51, 55, 56])
def test_disjoint_targets_exact_tail_and_per_token_means(size):
    data = torch.arange(size)
    table = torch.randn(size, size, generator=torch.Generator().manual_seed(53))
    model = Lookup(table)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out = temp.compare_temperature(model, data, length=4, batch_size=2)
    cut = size // 4
    assert out["n_cal"] == cut - 1 and out["n_eval"] == size - cut - 1
    assert all(t.size(0) <= 2 and t.size(1) <= 4 for t in model.calls)
    seen = torch.cat([ids.flatten() for ids in model.calls])
    torch.testing.assert_close(seen, torch.cat((data[: cut - 1], data[cut:-1])))
    for tag, beta in (("raw", 1.0), ("scaled", out["beta"])):
        expected = F.cross_entropy(table[data[: cut - 1]].double() * beta, data[1:cut])
        assert out["nll_cal_" + tag] == pytest.approx(float(expected), abs=1e-12)
        z = table[data[cut:-1]].double() * beta
        y = data[cut + 1 :]
        p = z.softmax(-1)
        brier = (p - F.one_hot(y, size)).square().sum(1)
        assert out["ce_" + tag] == pytest.approx(float(F.cross_entropy(z, y)), abs=1e-12)
        assert out["brier_" + tag] == pytest.approx(float(brier.mean()), abs=1e-12)
        assert out["confidence_" + tag] == pytest.approx(float(p.max(-1).values.mean()))
        assert out["accuracy"] == pytest.approx(float(z.argmax(1).eq(y).double().mean()))
    assert model.training and not model.head.training and model.table.grad is None


def test_fitted_scale_folds_into_an_untied_fp32_linear_head_without_model_changes():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(17)
        model = ByteLM()
    ids = torch.arange(73)
    ids[: len(ids) // 4] = 6  # Interior optimum, not a power-of-two rescaling.
    model.head.eval()
    model.head.weight.grad = torch.ones_like(model.head.weight)
    before = [p.detach().clone() for p in model.parameters()]
    result = temp.compare_temperature(model, ids, length=8, batch_size=2)
    beta = result["beta"]
    assert 0.5 < beta < 2.0 and beta != 1
    assert model.training and not model.head.training
    for current, saved in zip(model.parameters(), before):
        assert torch.equal(current, saved)
        if current is model.head.weight:
            assert torch.all(current.grad == 1)
        else:
            assert current.grad is None
    with torch.inference_mode():
        h = model(ids[18:34].view(2, 8))
        raw = model.head(h)
        folded = F.linear(h, beta * model.head.weight)
        torch.testing.assert_close(folded, beta * raw, atol=1e-6, rtol=1e-5)
        assert torch.equal(raw.argsort(-1), (beta * raw).argsort(-1))
        assert torch.equal(raw.argmax(-1), folded.argmax(-1))
        scores = []
        suffix = ids[len(ids) // 4 :]
        for chunk in suffix[:-1].split(8):
            scores.append(F.linear(model(chunk[None, :]), beta * model.head.weight)[0])
        folded_ce = F.cross_entropy(torch.cat(scores).double(), suffix[1:])
        assert result["ce_scaled"] == pytest.approx(float(folded_ce), abs=1e-6)


def test_cache_limit_and_failure_restore_mixed_modes(monkeypatch):
    model = _constant()
    data = torch.zeros(20, dtype=torch.long)
    monkeypatch.setattr(temp, "_CACHE_BYTES", 32)  # Four targets x two FP32 logits.
    temp.compare_temperature(model, data, length=2, batch_size=1)
    monkeypatch.setattr(temp, "_CACHE_BYTES", 31)
    with pytest.raises(ValueError, match="cache limit"):
        temp.compare_temperature(model, data, length=2, batch_size=1)
    assert model.training and not model.head.training


def test_rejects_bad_data_or_nonfinite_outputs():
    data = torch.zeros(8, dtype=torch.long)
    for bad in (data[:7], data[None, :]):
        with pytest.raises(ValueError):
            temp.compare_temperature(_constant(), bad)
    for value in (-1, 256):
        with pytest.raises(ValueError, match="Byte IDs"):
            temp.compare_temperature(_constant(), torch.full_like(data, value))
    with pytest.raises(TypeError):
        temp.compare_temperature(_constant(), data.float())
    for args in ({"length": 0}, {"batch_size": -1}):
        with pytest.raises(ValueError):
            temp.compare_temperature(_constant(), data, **args)
    with pytest.raises(TypeError, match="FP32"):
        temp.compare_temperature(_constant().half(), data)
    with pytest.raises(ArithmeticError, match="calibration"):
        temp.compare_temperature(_constant(float("nan")), data)
    model = Lookup(torch.tensor([[0.0, 0.0], [0.0, torch.inf]]))
    data[-2] = 1
    with pytest.raises(ArithmeticError, match="evaluation"):
        temp.compare_temperature(model, data)
    assert model.training and not model.head.training
