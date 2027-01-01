# Finalizing accumulated language-model metrics

`finalize_lm_metrics` is an explicit reporting-time API. It finalizes detached
CCE/MiLe and Top-1/3/5 sufficient statistics without another vocabulary
projection or dense logits. CUDA uses one Triton kernel with one warp. Other
devices have a Torch reference; ordinary CCE forwards do not invoke it.

[![Vocabulary tiles, packed ranking keys, the eleven input totals and an example of pooled perplexity](../assets/metrics_kernel.svg)](../assets/metrics_kernel.svg)

<details>
<summary>How Top-k and perplexity are combined</summary>

**(a) Rank the same logits.** IDs 1 and 4 tie at score 4. The smaller ID
wins because the low bits encode the complemented ID. Target 4 contributes
`[0, 1, 1, 1, 0]` to the five counters. The diagram shows the decoded
IDs of real candidates. The [ranking kernel](../cut_cross_entropy/cce_lse_forward.py)
merges sorted keys, excludes empty and nonfinite sentinels from hits and
flags valid targets on rows with nonfinite logits. It can use 32-bit keys
for FP16 or BF16 embeddings with at most 65,536 classes, no softcap and
absent or same-dtype bias. Otherwise global winners use 64-bit keys.

**(b) Finalize once.** For native CCE, request `return_loss_metrics=True`
with mean reduction and an unsharded vocabulary for Top-k. Set
`return_topk=3` for ranks 1 and 3, `5` or `True` to include rank 5, or
`False` to disable ranking. The [finalizer](../cut_cross_entropy/metrics.py)
copies the 11 totals and appends 4 token statistics, 4 patch statistics
and 3 accuracies. Here `C` and `M` are sums of unweighted CE and the MiLe
objective. Each phase uses its own valid-target count.

**(c) Pool in log space.** One target at CE `ln(2)` and three at `ln(8)`
give `exp((ln(2) + 3 ln(8)) / 4) ≈ 5.657`. Averaging the two perplexities
gives 5, and weighting those perplexities by token count gives 6.5.
Exponentiate only after averaging the token losses.

</details>

## Accumulation and reporting

For valid target count `N`, accumulate `N * ntp_ce_unweighted` and
`N * (ntp_ce_unweighted + mile_reweighting_delta)` over microbatches. Exclude
mu-loss and other auxiliary losses. Accumulate the existing `topk_counts`
returned by `return_topk=True`. Keep ordinary-token and patch K>1 totals
separate; do not collect ordinary-token Top-k for K>1 patches.

`return_topk=3` requests only Top-1/3 and reduces candidate workspace from
five keys to three. Its compatible `topk_counts` vector is `(hits1,hits3,0,N,bad)`;
the hits5 slot and final accuracy5 slot are inactive placeholders. Do not
publish them as a measured zero accuracy. In this mode validate only
`0 <= hits1 <= hits3 <= N`, plus a zero placeholder and zero nonfinite flag.
The PPL finalizer and its wire format need no change.

Use FP64 scalar accumulators from the start of the interval to preserve large
counts. Sum them across workers before finalization. The helper neither runs
a collective nor changes the model's arithmetic/gradients.

```python
import torch
from cut_cross_entropy import finalize_lm_metrics

# All inputs below are detached scalar tensors already accumulated on device.
# token_sums/patch_sums: (sum_CE, sum_MiLe_objective, valid_targets).
# topk_sums: (hits1, hits3, hits5, valid_targets, nonfinite_targets).
# Use device zeros for inactive phases and disabled Top-k.
totals = torch.cat((token_sums, patch_sums, topk_sums)).to(torch.float64)
# If distributed: perform SUM on totals here, before normalizing.
packed = finalize_lm_metrics(totals)
# One optional host copy at the reporting boundary, not inside the helper.
values = packed.cpu().tolist()
```

Input is a contiguous, detached FP64 vector of length 11; output is a new FP64
vector of length 22 on the same device:

| Slice | Contents |
|---|---|
| `0:11` | Original totals, unchanged, for validation and reporting counts |
| `11:15` | Token CE, PPL, MiLe objective, exp-MiLe |
| `15:19` | Patch CE, exp-CE, MiLe objective, exp-MiLe |
| `19:22` | Ordinary-token accuracy at 1, 3, 5 |

PPL is `exp(sum_CE / sum_N)`. Averaging per-microbatch PPLs is incorrect.
Exp-MiLe describes microbatch-normalized weighted objectives and is **not**
conventional autoregressive perplexity. Patch exp-CE is also reported
separately. MiLe weights do not change the logits/rankings: Top-k is shared,
not recalculated as a post-MiLe variant.

Empty phases produce zero placeholders; omit their fields when publishing.
Validate raw counts as finite, nonnegative integers, ensure
`hits1 <= hits3 <= hits5 <= topk_N`, and reject nonzero nonfinite-target flags.
When both ordinary-token CE and Top-k are collected, their target counts must
match. The kernel preserves raw values/health flags rather than sanitizing
them. Value checks belong at the reporting boundary to avoid a device-to-host
synchronization in the helper. Exponentials can overflow to infinity, as with
Python-float `exp`; scalar FP64 preserves its range, including CE=100.

The helper allocates 176 bytes of output payload; it does not allocate
per-token/per-vocabulary storage. This is not a whole-training VRAM or speed
claim: allocator pools, compiled graphs and pre-existing Top-k workspace have
their own costs. Compilation/capture setup is separate from steady execution.

Tests cover CPU/CUDA reference parity, large counts, empty phases, health
flags, exponential range, invalid inputs, fullgraph `max-autotune`, changed
data replay and a warm profiler check of three calls producing three kernels,
without `item`, host scalar reads or device-to-host copies in finalization.
