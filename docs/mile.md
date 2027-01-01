# MiLe loss in Cut Cross Entropy

[MiLe Loss](https://aclanthology.org/2024.findings-naacl.18/) uses predictive
entropy to assign a weight to each valid next-token loss. CCE detaches the
weights and normalizes them to mean one. This fork also supports independent
populations and an optional lower bound on effective sample size (ESS).

See the [research note](mile-research.md) for the derivation and experiments
and the [implementation history](history/README.md) for changes by commit.

[![Three panels show streaming CCE statistics, per-population MiLe normalization with an optional ESS floor, and the weighted backward pass](../assets/mile_kernel.svg)](../assets/mile_kernel.svg)

### Optional target-dependent rules

Use `mile_enabled=True, mile_rule="target_residual"` for F2 or
`mile_enabled=True, mile_rule="confidence_residual"` for R2 with
`linear_cross_entropy`. The matching argument of `linear_mile_loss` is `rule`.
Both use γ = 1, a zero ESS floor and one target per position. F2 uses
$1+2(1-p_y)$. R2 multiplies the residual by $1-H/\log V$. They share the
group normalization and detach the multiplier. F2 needs no entropy moment.
The original MiLe objective uses the entropy rule. See the [two-row example](../assets/mile_residual.svg),
[bias derivation](research/residual-theory.md) and [long runs](research/long-runs.md).
Evaluate with ordinary CE and the same valid targets.

<details>
<summary>How two weights become 0.5 and 1.5</summary>

- **Panel (a)** streams a token block $n$ against vocabulary tile $v$. CCE
  retains compact FP32 statistics after reducing across the vocabulary.
- **Panel (b)** uses entropy to weight each token. The NLL bypasses the
  weight calculation. It enters only the final product. Each population
  has its own normalizer and optional projection coefficient.
- **Panel (c)** recomputes one logit tile and multiplies its gradient by
  the saved weight. The illustration omits bias and soft-capping.

### Worked example

Consider three valid tokens with entropies 0, 8 and 4 nats and
`mile_gamma=1`. The first two share a population. Their raw weights 1 and 9
become 0.2 and 1.8. The other population contains only one token, so its raw
weight 5 becomes 1. A floor of 0.8 on **relative** ESS moves the first pair
to 0.5 and 1.5, preserving its sum of 2. The singleton keeps weight 1.

</details>

## Token objective

Let $N$ be the number of valid tokens, $p_i$ the softmax of logits $z_i$,
and $y_i$ the target. Without `mile_group_mask` all valid tokens form one
population. With the mask, $G_i$ contains valid tokens with the same boolean
value as token $i$. Within each nonempty population,

$$
\begin{aligned}
H_i &= \operatorname{logsumexp}(z_i)-\sum_j p_{ij}z_{ij}, \\
a_i &= (1+H_i)^\gamma, \\
u_i &= \frac{|G_i|a_i}{\sum_{k\in G_i}a_k}.
\end{aligned}
$$

The default weight is $w_i=u_i$. For `mile_min_ess_fraction` equal to
$\rho>0$, CCE limits concentration **within each population**. For a group
$G$ of size $n$, it moves the weights toward one just enough to satisfy

$$
\operatorname{ESS}_G(w)=
\frac{(\sum_{i\in G} w_i)^2}{\sum_{i\in G} w_i^2}
\ \ge\ \rho n.
$$

The projected weights have the form $w_i=1+\alpha_G(u_i-1)$ with
$0\le\alpha_G\le1$. A group already meeting the bound keeps its weights.
At $\rho=1$ all weights are one. At $\rho=0$ the token kernels skip the
sum-of-squares reduction entirely. Two sufficient tests let the implementation skip that same reduction for
a positive floor. Either $\rho N\le1$ or
$\rho\le4R/(1+R)^2$ with $R=(1+\log V)^\gamma$. The former uses the
minimum ESS of one in a nonempty group. The latter uses the bounded ratio
of the largest to the smallest raw weight. At $\rho=1$, a separate shortcut
assigns unit weights directly without the general power or second moment.

The mean-reduced objective and its gradient use the same detached weights.

$$
\begin{aligned}
\mathcal L &= \frac{1}{N}\sum_i
\operatorname{stopgrad}(w_i)\,(-\log p_{i,y_i}), \\
\nabla_\theta\mathcal L &= \frac{1}{N}\sum_i
w_i\,\nabla_\theta\mathrm{CE}_i.
\end{aligned}
$$

Every group contributes its count to the sum of weights. Its contribution
to the loss and gradient also depends on the individual cross-entropies and
derivatives. At $\gamma=0$ every weight is one.

## CCE execution path

MiLe is integrated into the existing CCE pipeline and never materializes the
`tokens x vocabulary` logit matrix in global memory.

1. CCE compacts `shift`, padding, and `ignore_index` into the valid-token domain.
2. The blockwise LSE forward kernel computes `logsumexp(z_i)`, the correct logit,
   and the probability-weighted mean logit `sum_j p_ij z_ij`.
3. `cce_mile_forward_kernel` constructs the detached, mean-normalized weights and
   weighted token losses.
4. The ordinary CCE reduction produces `mean`, `sum`, or unreduced output.
5. The CCE backward kernel reconstructs each logit block, forms
   `p_i - one_hot(y_i)`, loads one scalar MiLe weight per token, and scales the
   block before accumulating classifier and embedding gradients.

The entropy identity in step 2 is exact for the logits processed by CCE:

$$
H(p_i)=\mathrm{logsumexp}(z_i)-\mathbb E_{p_i}[z_i].
$$

No probability or full-logit matrix is stored.

### Numerical contract at extreme values

The token kernel clips the entropy estimate to $[0,\log V]$, where $V$ is
the global vocabulary size. The bounded `gamma=1` path uses $1+H$ directly.
For general powers, let $b_i=\log(1+H_i)$. Each nonempty group uses

$$
q_i=\exp\!\left(\gamma\left[b_i-\max_{j\in G_i}b_j\right]\right).
$$

The common factor cancels in normalization. Each group's largest $q_i$ is
one, so a large exponent in another group cannot erase this group's entire
weight sum. Each group also gets its own FP32 sum. For instance, subtracting
1 from the FP32 sum of 1 and $10^{-8}$ would lose the smaller contribution.
This protection assumes finite input statistics. Clipping cannot repair a
NaN produced upstream.

For `reduction="mean"`, CCE evaluates `(NLL / valid_tokens) * weight` before
the final sum. Scaling before multiplication preserves a finite mean when an
individual unscaled product would exceed FP32. The unweighted NTP diagnostic is
accumulated as a mean for the same reason. The backward still applies the same
detached MiLe weight and `1 / valid_tokens` gradient scale.

Class-index targets outside `[0, V)`, excluding the configured `ignore_index`,
are removed by the existing valid-token compaction. They therefore cannot
reach indexed classifier loads and are handled consistently by forward and
backward without a host synchronization.

## Fused MiLe weight kernels

For up to 16,384 valid tokens, one Triton program computes the statistics,
normalizes weights and writes the weighted NLL. Larger vectors use blocks
of 256 tokens. For $\gamma=0$ or $1$, one launch accumulates sums and one
normalizes the loss. General exponents first reduce the log-base maxima.
The grouping and ESS options reuse these launches. A fixed ESS fraction
avoids introducing new compile-time specializations as training progresses.

## Memory contract

The token path uses FP32 vectors for the mean logit, detached weight and
weighted loss. Only the weight vector is needed by backward in addition to
ordinary CCE state. The compiled boundary can pad saved rows to the capacity
determined by the shifted input shape. A supplied group mask also takes one
boolean per input position and may be compacted to valid rows.

The multi-block kernels share **one zero-initialized buffer of 1–7 four-byte
slots**. Maxima, weight sums and optional second moments use FP32.

| Token populations | Sums and count | Extra for active ESS | Extra for general powers |
| --- | ---: | ---: | ---: |
| One | 1 | 1 | 1 |
| Two | 3 | 2 | 2 |

Two populations store two independent sums and one int32 count. Subtracting
that count from $N$ before conversion to FP32 preserves a singleton even
above $2^{24}$ rows. Uniform weights skip grouping.
General powers reuse the weight vector for log bases. The log maxima
occupy the final slots of the shared reduction buffer.
Requesting the unweighted NLL metric adds a scalar. No step allocates a
token-by-vocabulary matrix. With `mile_enabled=False` ordinary CCE skips
the mean-logit statistic.

## Usage

```python
from cut_cross_entropy import linear_cross_entropy

loss = linear_cross_entropy(
    embeddings,
    classifier,
    labels,
    shift=1,
    impl="cce_kahan_full_c",
    mile_enabled=True,
    mile_gamma=1.0,
)
```

For [MEAP](meap.md), pass the selected **input** positions to token CCE.
The mask must be boolean with the same shape and device as `labels`. For
`shift=1`, position $t$ belongs to the input group at $t$ and predicts the
clean label at $t+1$. Ignored and out-of-range targets are excluded.

```python
loss = linear_cross_entropy(
    embeddings,
    classifier,
    labels,
    shift=1,
    impl="cce_kahan_full_c",
    mile_enabled=True,
    mile_gamma=1.0,
    mile_group_mask=selected,
    mile_min_ess_fraction=0.8,  # illustrative, default 0.0
)
```

`mile_min_ess_fraction` lies in $[0,1]$. Positive values and
`mile_group_mask` require **token-level** MiLe. For
[patch training](patch-training.md), use `mile_group_fraction` instead. It
accepts detached floating-point membership fractions in $[0,1]$, one per
hidden row, on the embeddings' device. A row contributes its valid slot
count split between the two populations. The patch API rejects a positive
ESS floor. Fractions outside the interval on active rows yield a nonfinite
objective. Rows with no valid slots contribute nothing.

The chunked [PyTorch reference](../cut_cross_entropy/mile.py) accepts
`group_mask` and `min_ess_fraction` for token comparisons. Its temporary logit
block scales with `valid_tokens * chunk_size`. MiLe can be combined with
[mu loss](mu_loss.md) on the CCE backends. The `impl="torch_compile"`
backend rejects these extensions.

Setting `return_loss_metrics=True` with `reduction="mean"` returns the loss and
a dictionary containing `ntp_ce_unweighted`, `mile_reweighting_delta`, and
`mu_loss`. These compact device scalars satisfy
$\mathcal L=\mathcal L_{\mathrm{NTP}}+\Delta_{\mathrm{MiLe}}+\mathcal L_\mu$; the unweighted
NLL mean is reduced inside the MiLe kernel rather than reconstructed from logits.

## Precision and gradient filtering

When MiLe requests the probability-weighted logit moment, the forward logit dot
products use IEEE precision. The backward uses aligned precision so that the
reconstructed probabilities correspond to the forward LSE. For pretraining,
`cce_kahan_full_c` keeps the full classifier gradient while retaining CCE's
embedding-gradient filtering; `cce_exact` is the audit path when exact gradient
comparison is required.

## Source and validation

- Weight kernel: [`cut_cross_entropy/cce_mile.py`](../cut_cross_entropy/cce_mile.py)
- CCE integration: [`cut_cross_entropy/cce.py`](../cut_cross_entropy/cce.py)
- Weighted backward: [`cut_cross_entropy/cce_backward.py`](../cut_cross_entropy/cce_backward.py)
- Dense and kernel equivalence tests: [`tests/test_cce_mile.py`](../tests/test_cce_mile.py)
- Population and ESS tests in [`tests/test_mile_population.py`](../tests/test_mile_population.py)
- Extreme-value tests: [`tests/test_cce_numerical_extremes.py`](../tests/test_cce_numerical_extremes.py)
- Reproducible probes: [`benchmark/cce_numerical_extremes.py`](../benchmark/cce_numerical_extremes.py),
  [`benchmark/cce_full_extremes.py`](../benchmark/cce_full_extremes.py), and
  [`benchmark/cce_compile_extreme_profile.py`](../benchmark/cce_compile_extreme_profile.py)

The tests cover gamma values `0`, `0.5`, `1`, and `2`; both kernel-size paths;
bias, soft-capping, shift, padding/ignore entries, reductions, returned LSE, and
forward/backward agreement with a dense formulation.

### Historical numerical baseline

These results predate population-local maxima and ESS projection. They do
not measure the cost or training effect of either change.

The numerical-hardening run used an RTX 5090, PyTorch `2.13.0+cu130`, CUDA
`13.0`, and Triton `3.7.1`. The production-like compiled profile used BF16,
`32,704` valid tokens, `V=151,936`, `D=512`, and
`torch.compile(mode="max-autotune")`:

| 500-step result | main baseline | hardened |
|---|---:|---:|
| Mean forward+backward step | 82.445 ms | 81.721 ms |
| Minimum / maximum | 80.866 / 82.727 ms | 79.612 / 82.474 ms |
| Peak allocated | 767,428,608 B | 767,428,608 B |
| Incremental peak | 578,029,568 B | 578,029,568 B |
| Finite extreme MiLe cases | 3 / 24 | 24 / 24 |

Reproduce the checks without changing library compile flags:

```bash
PYTHONPATH=. python benchmark/cce_numerical_extremes.py --steps 500
PYTHONPATH=. python benchmark/cce_full_extremes.py --steps 500
PYTHONPATH=. python benchmark/cce_compile_extreme_profile.py --steps 500
PYTHONPATH=. python -m pytest -q tests/test_cce_numerical_extremes.py tests/test_cce_mile.py tests/test_mile_population.py tests/test_cce_compile.py
```
