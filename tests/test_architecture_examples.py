"""Read the cells displayed in the diagrams, then check their arithmetic."""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import torch

from cut_cross_entropy.mile import linear_mile_loss


def labels(asset):
    root = ET.parse(Path(__file__).parents[1] / "assets" / f"{asset}.svg").getroot()
    return ["".join(node.itertext()).strip() for node in root.findall(".//{*}text")]


def test_leviathan_square_modes_example():
    values = [float(t) for t in labels("leviathan_backward") if t.isdigit()]
    m, upstream, shown_correct, shown_former = torch.tensor(values).reshape(4, 2, 2)
    weight = torch.eye(2, requires_grad=True)
    actual = torch.autograd.grad(m @ weight, weight, upstream)[0]
    assert torch.equal(actual, shown_correct)
    assert torch.equal(shown_former, m @ upstream)
    assert (actual != shown_former).sum() == 2


def test_mile_residual_example():
    text = labels("mile_residual")
    q = torch.tensor([float(t[4:]) for t in text if t.startswith("q = ")])
    assert q.tolist() == torch.tensor([0.99, 0.01]).tolist()
    probs = q.expand(2, 2)
    entropy = -(probs * probs.log()).sum(-1)
    assert f"H ≈ {entropy[0]:.3f} nats" in text
    unweighted = probs - torch.eye(2)
    norms = unweighted.abs().sum(1)
    digits = [t for t in text if re.fullmatch(r"\d\.\d\d", t)]
    assert digits[:2] == [f"{x:.2f}" for x in norms]
    shown = digits[2:]
    for i, rule in enumerate(("entropy", "target_residual", "confidence_residual")):
        z = probs.log().clone().requires_grad_()
        loss = linear_mile_loss(z, torch.eye(2), torch.arange(2), rule=rule, chunk_size=1)
        grad = torch.autograd.grad(loss, z)[0]
        weights = grad.abs().sum(1) * 2 / norms
        assert [f"{v:.2f}" for v in weights] == shown[2 * i : 2 * i + 2]
        torch.testing.assert_close(grad, unweighted * weights[:, None] / 2)
