"""Paired CPU classification control for the MiLe ESS floor. See docs/mile-ess-toy.md."""

import torch
import torch.nn.functional as F

from cut_cross_entropy import linear_mile_loss

SEEDS = (17, 53, 91)
STEPS, BATCH, FEATURES, CLASSES = 96, 128, 12, 8
ARMS = (("CE", 0, 0.0), ("MiLe", 16, 0.0), ("Projected", 16, 0.8))


def data(seed):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    teacher = F.normalize(torch.randn(CLASSES, FEATURES, generator=rng), dim=1)

    def sample(rows):
        hard = torch.arange(rows) % 4 == 0
        x = torch.randn(rows, FEATURES, generator=rng)
        x *= torch.where(hard, 0.5, 2.0)[:, None]
        prob = (x @ teacher.T).softmax(-1)
        y = torch.multinomial(prob, 1, generator=rng).squeeze(1)
        return x, y, hard

    x, y, hard = sample(STEPS * BATCH)
    train = x.view(STEPS, BATCH, FEATURES), y.view(STEPS, BATCH), hard.view(STEPS, BATCH)
    return train, sample(4096)


def train_arm(train, validation, gamma, rho):
    classifier = torch.zeros(CLASSES, FEATURES, requires_grad=True)
    history = []
    for x, y, hard in zip(*train):

        def losses(power, floor):
            return linear_mile_loss(
                x,
                classifier,
                y,
                gamma=power,
                min_ess_fraction=floor,
                group_mask=hard,
                reduction="none",
            )

        objective = losses(gamma, rho)
        with torch.no_grad():
            # Identical logits and labels. The ratio recovers the actual detached weight.
            plain = losses(0, 0.0) if gamma else objective
            assert (plain > 0).all()
            applied = objective / plain
            raw = losses(gamma, 0.0) / plain if rho else applied
            for mask in (~hard, hard):
                w, u = applied[mask].double(), raw[mask].double()
                ess = w.mean().square() / w.square().mean()
                before = u.mean().square() / u.square().mean()
                assert abs(w.mean() - 1) < 1e-5 and ess >= rho - 1e-5
                history.append([float(before), float(ess), float(w.max()), int(before < rho)])
        (grad,) = torch.autograd.grad(objective.mean(), classifier)
        with torch.no_grad():
            classifier.add_(grad, alpha=-0.3)

    x, y, hard = validation
    ce = F.cross_entropy(x @ classifier.detach().T, y, reduction="none")
    stats = torch.tensor(history, dtype=torch.float64).view(STEPS, 2, 4)
    print(f"all={ce.mean():.7f}", end=" ")
    for name, mask, series in zip(("easy", "hard"), (~hard, hard), stats.unbind(1)):
        pre, post, peak, _ = series.mean(0)
        print(
            f"{name} CE={ce[mask].mean():.7f} ESS={pre:.6f}->{post:.6f} "
            f"min={series[:, 1].min():.4f} peak={peak:.3f} active={int(series[:, 3].sum())}",
            end=" ",
        )
    print()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(f"PyTorch {torch.__version__}, CPU, {STEPS} steps, batch {BATCH}")
    for seed in SEEDS:
        training, held_out = data(seed)
        for arm, gamma, rho in ARMS:
            print(seed, arm, end=" ")
            train_arm(training, held_out, gamma, rho)
