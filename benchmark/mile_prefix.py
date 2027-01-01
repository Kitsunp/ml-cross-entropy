"""Dense reference for two prefix-dependent CE weights and their sign controls.

Fit HX metadata once on the selected training windows. Neither score uses the
realized target to set its weight, or divides by a sampled batch weight sum.
"""

from __future__ import annotations

import torch

PREFIX_ARMS = ("HX125", "HXN125", "PX25", "PXN25")


@torch.no_grad()
def fit_prefix(
    windows: torch.Tensor, vocab: int = 256, *, block_rows: int = 4096
) -> tuple[torch.Tensor, float]:
    """Estimate high successor entropy and its prevalence on CPU byte windows.

    Each [N,T+1] row contributes exactly T transitions. Pass the windows seen
    by training, including their multiplicities where sampling is nonuniform.
    Memory beyond the supplied windows is O(block_rows * T + 256**2).
    """
    if type(vocab) is not int or vocab != 256:
        raise ValueError("HX fitting is limited to a 256-symbol byte vocabulary.")
    if type(block_rows) is not int or block_rows < 1:
        raise ValueError("block_rows must be a positive integer.")
    if windows.ndim != 2 or windows.size(0) == 0 or windows.size(1) < 2:
        raise ValueError("Expected nonempty training windows [N,T+1] with T >= 1.")
    if windows.device.type != "cpu" or windows.dtype not in (torch.uint8, torch.int32, torch.long):
        raise ValueError("Use CPU training windows with uint8, int32 or int64 IDs.")

    counts = torch.zeros(vocab * vocab, dtype=torch.long)
    for start in range(0, len(windows), block_rows):
        block = windows[start : start + block_rows].long()
        lo, hi = torch.aminmax(block)
        if lo < 0 or hi >= vocab:
            raise ValueError("Training IDs must be in [0, 255].")
        pairs = block[:, :-1] * vocab + block[:, 1:]
        counts += torch.bincount(pairs.reshape(-1), minlength=vocab * vocab)

    counts = counts.view(vocab, vocab)
    mass = counts.sum(1)
    p = counts.double() / mass.clamp_min(1)[:, None]
    high = -torch.special.xlogy(p, p).sum(1) >= 2.6
    pi = float(mass[high].sum().double() / mass.sum())
    return high, pi


@torch.no_grad()
def prefix_weights(
    arm: str,
    inputs: torch.Tensor,
    high: torch.Tensor | None = None,
    pi: float | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Weights for aligned [B,T] input IDs. Pass the frozen HX mask on-device."""
    if arm not in PREFIX_ARMS:
        raise ValueError(f"Unknown prefix score {arm!r}.")
    if inputs.ndim != 2 or not inputs.numel() or inputs.dtype != torch.long:
        raise ValueError("Expected nonempty [B,T] long input IDs.")
    if not dtype.is_floating_point:
        raise ValueError("Weights require a floating-point dtype.")
    if arm in ("HX125", "HXN125"):
        if high is None or high.shape != (256,) or high.dtype != torch.bool:
            raise ValueError("HX requires a fixed boolean high mask of shape [256].")
        if high.device != inputs.device:
            raise ValueError("Input IDs and high must be on the same device.")
        if type(pi) not in (float, int) or not 0 <= pi <= 1:
            raise ValueError("HX requires a fixed training prevalence pi in [0,1].")
        flag = high.expand(inputs.size(0), -1).gather(1, inputs)
        sign = 1 if arm == "HX125" else -1
        return 1 + (sign / 8) * (flag.to(dtype) - pi)

    size = inputs.size(1)
    if size % 4:
        raise ValueError("PX requires a window length divisible by four.")
    quarter = size // 4
    shift = 0.25 if arm == "PX25" else -0.25
    w = torch.ones(size, dtype=dtype, device=inputs.device)
    w[:quarter] = 1 - shift
    w[-quarter:] = 1 + shift
    return w.expand_as(inputs)


def prefix_loss(
    arm: str,
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    inputs: torch.Tensor,
    high: torch.Tensor | None = None,
    pi: float | None = None,
) -> torch.Tensor:
    """Mean weighted NLL from [B,T,V] logits and shifted long targets [B,T].

    Use inputs=batch[:, :-1] and targets=batch[:, 1:] without padding.
    Validation uses ordinary unweighted CE, including any final partial window.
    """
    if targets.shape != inputs.shape or targets.dtype != torch.long:
        raise ValueError("Expected long targets aligned with the input windows.")
    if logits.ndim != 3 or logits.shape[:2] != targets.shape or not logits.is_floating_point():
        raise ValueError("Expected floating-point logits [B,T,V] aligned with targets.")
    if logits.device != inputs.device or targets.device != inputs.device:
        raise ValueError("Inputs, logits and targets must be on the same device.")
    if arm in ("HX125", "HXN125") and logits.size(-1) != 256:
        raise ValueError("HX requires byte logits with V=256.")
    z = logits if logits.dtype == torch.float64 else logits.float()
    w = prefix_weights(arm, inputs, high, pi, dtype=z.dtype)
    nll = -z.log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return (w * nll).mean()
