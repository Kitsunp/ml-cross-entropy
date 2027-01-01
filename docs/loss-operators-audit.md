# What changes the training signal?

[MiLe results](mile-research.md) · [Training diagram](../assets/training_architecture.svg) · [Weight formulas](research/formulations.md)

## Why CE can win

The [paired byte experiment](../benchmark/mile_text.py) used clean inputs, a
single vocabulary head and no auxiliary penalty. At 880 updates, validation CE
averaged **2.19469 nats per byte** for CE, **2.21187** for MiLe with γ = 1,
**2.46507** for γ = 16 and **2.29277** with the 0.8 ESS floor at γ = 16.
The small early lead of γ = 1 reversed. None of the optional operators below
can explain that run directly. Their interactions require separate controls.

The original MiLe goal was to improve learning on infrequent tokens. On
the Pile, Su et al. reported validation perplexity of 5.473 for CE, 5.467
for γ = 0.5, 5.492 for γ = 1 and 6.317 for γ = 5. At γ = 1 the medium and
difficult frequency groups improved while the common group regressed.
The paper also flags sensitivity to noise. The local γ = 16 arm deliberately
exceeds that sweep. [MiLe, Table 7, Figure 3 and limitations](https://aclanthology.org/2024.findings-naacl.18.pdf#page=8)

For a valid token let $p$ be the predictive distribution, $y$ its target
and $g_i$ its CE gradient in parameter space. With detached weights of
mean one in each group $G$, the change in the mean gradient is exactly

$$
g_{\rm weighted}-g_{\rm CE}
= \sum_G \frac{n_G}{N}\,\operatorname{Cov}_G(w_i,g_i).
$$

Here covariance uses divisor $n_G$. For a small SGD step, extra progress on
clean validation CE depends on the dot product of this change with the
validation gradient. ESS constrains concentration but leaves that sign open.
AdamW also transforms the update through its running moments. A confident
wrong prediction and a confident correct prediction can have the same
entropy, while their logit gradients have very different magnitudes
$\|p-e_y\|_1=2(1-p_y)$. Conversely, high uncertainty can persist with
inherently ambiguous labels.

**Diagnostic** — Bin targets using training counts alone, with cumulative
mass boundaries of 80% and 95%. Report the mass of each bin on held-out
data, its unweighted CE, mean weight and gradient alignment on a separate
probe batch. Compare projected and unprojected scores at the same checkpoint.
If all bins regress, frequency redistribution alone is insufficient.

## Which choices change the objective?

### MiLe and tiled CE

[MiLe, Eq. 6](https://aclanthology.org/2024.findings-naacl.18.pdf#page=5)
multiplies CE by $(1+H)^\gamma$.
The [authors' implementation](https://github.com/suu990901/LLaMA-MiLe-Loss/blob/e4a2edb5467ccd1b6ec5fcbf6bb758549bb538b7/utils/trainer.py#L16-L47)
detaches entropy, floors each probability at $10^{-8}$ and averages inverse
normalizers across ranks. The [local kernel](../cut_cross_entropy/cce_mile.py)
uses the entropy identity without a per-class floor and normalizes over
local valid rows. Groups and ESS alter the weights. Subtracting each
group's log maximum, accumulating separate sums and reusing scalar storage
preserve the intended formula. [Guide](mile.md) · [Diagram](../assets/mile_kernel.svg) · [Tests](../tests/test_mile_population.py)

The [original CCE paper, §5.2](https://arxiv.org/pdf/2411.09009#page=9)
reports pretraining sensitivity to classifier-gradient filtering and
accumulation precision. The [local preset](../cut_cross_entropy/cce_utils.py)
called `cce_kahan_full_c` retains full classifier gradients and filters
embedding gradients. It uses the fork's accumulation policy. The
[backward kernel](../cut_cross_entropy/cce_backward.py) applies MiLe weights
before its block test. Repeat the comparison with `cce_exact` to separate
this numerical interaction from a change in the intended objective.

### MEAP and group masks

[MEAP, §3](https://arxiv.org/html/2502.07490v3) corrupts 15% of inputs in
its pretraining recipe and predicts the clean next tokens. Its supervised
fine-tuning recipe duplicates examples with answers longer than 50 tokens
and uses 10% masking with different answer supervision.
[The masking helper](../cut_cross_entropy/meap.py)
alone does not implement that fine-tuning protocol. It selects fixed counts
per eligible row, including at least one for a positive ratio on a nonempty
eligible set. Log the realized ratio on short sequences.

Apply the dedicated vector after embedding composition. Under a one-token
shift, the group at $t$ follows the input at $t$ predicting $y_{t+1}$.
Separate means preserve the number of selected and unselected targets in
weight mass. A corrupted prefix can also affect later unselected positions.
Pair the same masks across CE, global MiLe and grouped MiLe. Evaluate clean
CE and retrieval separately. [Guide](meap.md) · [Diagram](../assets/meap_kernel.svg) · [Tests](../tests/test_meap.py)

### Patch training and fractional groups

[Patch training, §§2–3 and Appendices A–B](https://arxiv.org/html/2407.12665v3)
averages current input embeddings, predicts the next patch with one
distribution and finishes on ordinary tokens. Its patch fraction $\lambda$
counts data. [The schedule](../cut_cross_entropy/patch.py) counts completed
optimizer updates. For $K$ times more raw tokens per patch update, the
matching step fraction is $\lambda/[K(1-\lambda)+\lambda]$. With $K=4$
and $\lambda=2/3$, that is one third. Recompute from actual token counts
when accumulation or padding differs.

Let $m_i$ count valid future target slots and $f_i$ denote the fraction
of valid **current inputs** corrupted. Define $a_{i0}=1-f_i$, $a_{i1}=f_i$
and $r_i=(1+H_i)^\gamma$. The
[fractional reducer](../cut_cross_entropy/cce_patch.py) gives each slot
of row $i$ the same weight

$$
w_i=\sum_{g=0}^1
 a_{ig} r_i\frac{\sum_j m_j a_{jg}}{\sum_j m_j a_{jg} r_j},
$$

where empty populations contribute zero. Repeated targets count repeatedly.
For empirical target frequencies $q_i$, the row's mean CE is
$H(q_i)+D_{\rm KL}(q_i\|p_i)$. Even perfect prediction of $q_i$ leaves
positive CE when targets differ. Report patch metrics separately, compare
after the token phase, and include a single-slot control. Fractional groups
extend the original objective. The token ESS option does not apply.
[Guide](patch-training.md) · [Diagram](../assets/patch_kernel.svg) · [Tests](../tests/test_cce_patch.py)

### Copy-Paste, sparse ranking and μ

[Copy-Paste, §2.2 and Appendix H](https://arxiv.org/html/2610.19247v1)
trains the mixture by next-token CE alone. The paper's byte-level control
found little gain even with frequent copying. The [sparse implementation](../cut_cross_entropy/copy_paste.py)
combines duplicate IDs, including all visible occurrences of the target.
Its gate $c=\sigma(g-\operatorname{LSE}(z))$ matches an extra classifier
logit. With sink mass $s$ and matching pointer mass $R_y$ from the softmax
including the sink, the target probability is
$[1-c(1-s)]p_y+cR_y$. A high gate can coincide with almost no copying.
Log effective gate $c(1-s)$, availability and responsibility separately.

Use observed source IDs and exclude masked positions from the pointer.
Even excluded source IDs must be in range for the candidate lookup.
Supplying original IDs at visible corrupted positions leaks hidden context.
Pooled patch keys, weighting by mixture entropy and μ are extensions.
Compare mixture CE with and without each, stratified by target availability.

Two implementation fixes preserve the intended objective on valid metadata.
Fractional supervision now rejects trainable metadata, ignores invalid values
on empty rows and yields a nonfinite objective for invalid active fractions.
Ranking excludes the target ID from both candidate lists. With repeated
copies, the segment sum and log-space probability can round differently.
An isolated CPU Triton interpreter check with two scores of 32, eight
uniform vocabulary logits, $g=\log 8$ and sink logit −20 changed Top-1
from 2/4 to 4/4 with unchanged NLL. Both packed key widths gave 4/4 after
the fix. The interpreter required a process-local NumPy compatibility
adjustment for an unsigned constant. The [CUDA regression](../tests/test_copy_paste_contracts.py)
checks the public API independently. [Guide](copy_paste.md) · [Diagram](../assets/copy_paste_kernel.svg) · [Sparse oracle](../tests/test_copy_paste_sparse.py) · [Metrics](../tests/test_copy_paste_metrics.py)

### Separate penalties

| Term | What the source specifies | What to verify here |
| --- | --- | --- |
| [μ-loss, Eqs. 14–15](https://arxiv.org/pdf/2601.02031v3#page=4) | Penalize the squared norm of the mean classifier row, usually with coefficient $10^{-4}$. | [μ](../cut_cross_entropy/mu_loss.py) contributes $2\lambda\mu/V$ to every classifier row. Apply it once, including with tied weights. A common logit shift leaves ordinary softmax unchanged but moves the Copy-Paste gate if $g$ stays fixed. Softcapping also breaks shift invariance. [Guide](mu_loss.md) · [Diagram](../assets/mu_loss_kernel.svg) · [Tests](../tests/test_cce_mu_loss.py) |
| [PaLM z-loss](https://arxiv.org/pdf/2204.02311#page=10) | Add $10^{-4}\operatorname{mean}(\operatorname{LSE}(z)^2)$. | [The helper](../cut_cross_entropy/utils.py) leaves the coefficient to the caller. It masks before squaring and returns differentiable zero for an all-ignored mean. Map other invalid IDs to `ignore_index` first. Ordinary CE retains its own empty-batch semantics. [Tests](../tests/test_compute_z_loss.py) |
| [JTok-M, Eq. 27](https://arxiv.org/html/2602.00800v1#A2) | Average the expert balance penalty $\lambda E\sum_j p_j f_j$ over layers. | [The helper](../cut_cross_entropy/leviathan/jtok.py) keeps probability sums differentiable and detaches hard route counts. Use geometry-valid rows. The fork's generated modulation surfaces extend token-indexed tables. [Guide](leviathan-jtok.md) · [Diagram](../assets/leviathan_jtok_kernel.svg) |

## Cost and reporting

- [Gemma 2, §2](https://arxiv.org/pdf/2408.00118#page=2) softcaps output
  logits with $s\tanh(z/s)$. This changes the probabilities and the entropy.
  Match the cap in evaluation. The patch and Copy-Paste APIs omit this option.
- MiLe retains per-row statistics and adds moment arithmetic inside the
  vocabulary pass. Group masks use linear storage. The ESS reduction uses
  scalar second moments. μ reads the classifier and uses partial sums of
  width $D$. Vocabulary shards must reduce the totals.
- Copy-Paste always forms $BTS$ pointer scores for batch size $B$, queries
  $T$ and sources $S$. MiLe or Top-3 adds candidate logits and source sorting.
  Sparse vocabulary handling still permits quadratic context memory. The
  rank fix adds comparisons inside the existing kernel. Fraction checks
  use device operations only on the fractional path.
- Use the [direct loss API](../cut_cross_entropy/linear_cross_entropy.py)
  for custom objectives and verify which options the [Transformers adapter](../cut_cross_entropy/transformers/utils.py)
  forwards. Equal averaging of means from unequal batches changes the
  training mass. Sum counts and CE numerators before reporting perplexity.
  Exclude μ, z-loss and router penalties. Copy-Paste Top-3 measures token
  slot zero and leaves Top-5 inactive. [Metric guide](metrics.md) · [Diagram](../assets/metrics_kernel.svg)

## Pending controls

These are proposals, with no result claimed here. Use the same starts,
training windows and optimizer. Track clean CE, calibration, memory and
elapsed time. Keep the test set separate from recipe selection.

| Control | Formula and decision |
| --- | --- |
| Late CE | Use $w_i(t)=1+(1-t/U)(u_i-1)$ for normalized MiLe weights $u_i$ and updates $t=0,\ldots,U$. Compare with fixed MiLe and CE. Reject the schedule if the final CE gap persists. |
| CE plus quadratic score | For $\beta\in\{0.1,1\}$ use $-\log p_y+\beta(1-2p_y+\sum_j p_j^2)/2$. This [proper scoring rule](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf) adds a second probability moment, with no extra head. Check its full derivative against a dense reference. Keep only if calibration improves without worse held-out CE. |
| μ and copy gate | Hold the μ penalty fixed and compare $g$ with $g'=g+h^\top\mu$ for hidden state $h$. This cancels the gate's response to a common shift of classifier rows. Preserve gradients through $\mu$. Drop the variant if gate drift and availability-stratified CE do not improve. |
