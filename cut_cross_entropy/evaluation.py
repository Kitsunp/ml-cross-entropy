"""Token-weighted validation from causal LM logits, without a Transformers import."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .constants import IGNORE_INDEX
from .metrics import finalize_lm_metrics


class CausalLMPerplexity:
    """Accumulate unweighted NLL and valid next-token counts across evaluation batches.

    Pass this instance as `compute_metrics` and its `preprocess_logits_for_metrics`
    method as the matching Trainer hook. Enable `batch_eval_metrics` for streaming
    evaluation. The hook reduces each example before gathering across workers.
    The caller supplies logits and unshifted labels, masking segment starts when
    packing sequences. Without Trainer, pass the reduced rows directly to this
    instance. A completed call resets the accumulator.
    """

    def __init__(self, *, ignore_index: int = IGNORE_INDEX, chunk_size: int = 128) -> None:
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        self.ignore_index = ignore_index
        self.chunk_size = chunk_size
        self.reset()

    def reset(self) -> None:
        """Discard any unfinished interval before starting another evaluation."""
        self._totals: torch.Tensor | None = None

    @torch.no_grad()
    def preprocess_logits_for_metrics(self, logits, labels) -> torch.Tensor:
        """Reduce [batch, time, vocabulary] to [batch, 2] FP64 sums and counts."""
        if isinstance(logits, tuple):
            logits = logits[0]
        scores = torch.as_tensor(logits)
        targets = torch.as_tensor(labels, device=scores.device)
        if scores.ndim != 3 or targets.shape != scores.shape[:2] or scores.shape[2] < 1:
            raise ValueError("expected logits [B, T, V] and unshifted labels [B, T]")
        if not scores.is_floating_point() or targets.dtype not in (torch.int32, torch.int64):
            raise TypeError("expected floating logits and int32 or int64 labels")
        batch, length, vocab = scores.shape
        rows = scores.new_zeros((batch, 2), dtype=torch.float64)
        # Slice before flattening or casting. Even strided inputs need at most
        # chunk_size rows of additional vocabulary-sized work at a time.
        block = max(1, self.chunk_size // max(1, length - 1))
        for first in range(0, batch, block):
            b = slice(first, first + block)
            for start in range(0, length - 1, self.chunk_size):
                end = min(start + self.chunk_size, length - 1)
                y = targets[b, start + 1 : end + 1].long()
                valid = (y != self.ignore_index) & (y >= 0) & (y < vocab)
                x = scores[b, start:end].reshape(-1, vocab)
                if x.dtype in (torch.float16, torch.bfloat16):
                    x = x.float()
                nll = F.cross_entropy(
                    x,
                    y.masked_fill(~valid, IGNORE_INDEX).reshape(-1),
                    ignore_index=IGNORE_INDEX,
                    reduction="none",
                )
                rows[b, 0] += nll.view_as(y).sum(-1, dtype=torch.float64)
                rows[b, 1] += valid.sum(-1)
        return rows

    @torch.no_grad()
    def __call__(self, eval_pred, compute_result: bool = True) -> dict[str, float | int]:
        """Consume gathered rows once. Empty intervals report only the token count."""
        rows = torch.as_tensor(getattr(eval_pred, "predictions", eval_pred))
        if rows.ndim != 2 or rows.shape[1] != 2 or rows.dtype != torch.float64:
            raise ValueError("use preprocess_logits_for_metrics to obtain FP64 [B, 2] totals")
        if self._totals is None:
            self._totals = rows.new_zeros(11)
        sums = rows.sum(0)
        self._totals[0] += sums[0]
        self._totals[2] += sums[1]
        if not compute_result:
            return {}

        totals = self._totals
        self.reset()
        values = finalize_lm_metrics(totals).tolist()
        count, ce, ppl = values[2], values[11], values[12]
        if not count.is_integer() or count < 0 or not math.isfinite(values[0]):
            raise ValueError("invalid accumulated token count or NLL")
        if not count:
            return {"token_count": 0}
        return {"token_count": int(count), "token_ce": ce, "perplexity": ppl}
