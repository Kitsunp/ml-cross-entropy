# Mu Loss in Cut Cross Entropy

[Output Embedding Centering](https://arxiv.org/abs/2601.02031) identifies the
common component of output embeddings as a source of logit growth. Mu loss adds
a differentiable penalty on that common component without explicitly replacing
or centering the classifier during the forward pass.

[MiLe research](mile-research.md) covers the token weights that can accompany
this penalty. The [implementation history](history/README.md) tracks the
partial reduction and the gradient cast.

[![Mu loss reduces classifier tiles in FP32, combines shards when needed, and adds one common gradient vector to all classifier rows](../assets/mu_loss_kernel.svg)](../assets/mu_loss_kernel.svg)

<details>
<summary>How vocabulary shards share one classifier mean</summary>

The classifier $C$ has $V$ vocabulary rows and embedding width $D$.
A shard with $V_{\mathrm{local}}$ rows contributes one FP32 vector of length
$D$. The left panel illustrates a split reduction. The middle panel shows
how vocabulary-parallel ranks agree on the sum and row count. The right
panel shows two ways to apply the same row correction. Each backward call
uses only one route.

</details>

## Objective

For output classifier $C$ with vocabulary size $V$ and embedding width $D$:

$$
\mu=\frac{1}{V}\sum_{v=1}^{V}C_v,
\qquad
\mathcal L_\mu=\lambda\lVert\mu\rVert_2^2.
$$

The derivative is identical for every vocabulary row:

$$
\frac{\partial\mathcal L_\mu}{\partial C_v}
=\frac{2\lambda}{V}\mu.
$$

This is the classifier's common-row direction. It is complementary to ordinary
cross-entropy and detached MiLe gradients, which act primarily through
differences between vocabulary rows.

Geometrically, each classifier row can be decomposed as:

$$
C_v=\mu+\delta_v,
\qquad
\sum_{v=1}^{V}\delta_v=0.
$$

The direct mu-loss gradient acts only on the shared $\mu$ component. It does not
directly change the centered row differences $\delta_v$, which continue to learn
from CCE or MiLe. Repeated optimizer steps tend to shrink the common component,
but other loss gradients can rebuild it, so the result is a soft correction
rather than an exact projection onto $\mu=0$.

## Triton forward

Each program processes $128\times32$ classifier tiles. The scheduler selects
a power-of-two split count $S$ using the number of local vocabulary tiles,
the number of 32-column blocks and the GPU's multiprocessor count. It caps
$S$ at 32 and at the number of available vocabulary tiles.

- For $S=1$, `_output_embedding_sum_kernel` writes the local row sum directly.
- For $S>1$, `_output_embedding_partial_sum_kernel` assigns every $S$-th
  vocabulary tile to the same split. `_reduce_embedding_partial_sums_kernel`
  then reduces the $S\times D$ FP32 partials to a single length-$D$ sum.

With vocabulary parallelism, two `all_reduce` operations add the local sums
and the local row counts across ranks. Unsharded execution skips both.
`_mu_loss_finalize_kernel` divides by the global $V$, writes $\mu$, and
returns the penalty. The local forward uses two kernel launches in the
direct case and three in the split case, excluding any collectives.

The scalar mu loss is added to the mean-reduced CCE or MiLe loss:

$$
\mathcal L_{\mathrm{total}}
=\mathcal L_{\mathrm{CCE\ or\ MiLe}}+\mathcal L_\mu.
$$

Mu loss currently requires `reduction="mean"`; this keeps its scale independent
of the number of valid training tokens.

## Triton backward

The CCE backward first computes the ordinary classifier gradient $\mathrm dC$.
The conservative path uses `_add_mu_loss_gradient_kernel`, which visits
$\mathrm dC$ in $32\times32$ tiles and adds

$$
\mathrm{dOut}\,\frac{2\lambda}{V}\mu
$$

to every vocabulary row in place. There is no separate dense gradient tensor.
The direct mu-loss term does not modify the hidden-state gradient $\mathrm dE$ or the
bias gradient because its objective depends only on `C`.

When input and output embeddings are tied, the shared parameter can still
receive other gradients through its input-embedding role. The statement above
describes only the direct derivative of `L_mu`.

### Fused cast and accumulator precision

The final cast and the choice of accumulator precision are separate decisions.
With `CCE_MU_FUSED_CAST` enabled (the default), a non-FP32 classifier output
and either an FP32 accumulator or the guarded FP16 path,
`_scaled_gradient_cast_mu_kernel` reads the accumulated gradient $A$ once.
For accumulation scale $s$ the stored value is

$$
\mathrm dC_v=\operatorname{cast}_{C}\left(
A_v/s+\mathrm{dOut}\,\frac{2\lambda}{V}\mu
\right).
$$

The kernel adds the correction in FP32 **after** unscaling and **before**
the output cast. The FP32 accumulator route can use this fusion even on
shapes ineligible for automatic FP16. An FP32 destination or
`CCE_MU_FUSED_CAST=0` selects the separate in-place update.

Automatic FP16 accumulation is deliberately guarded. The supported dispatch
families are Blackwell compute capability CC10.x and CC12.x (for example,
B100/B200 and RTX 50/PRO Blackwell). The CC10.x path is enabled at the code
level but still requires validation on the target B100/B200 system. Hopper
CC9.x devices such as H100, H200, and GH200 are not validated for this route
and remain on FP32. The automatic `cce_kahan_full_c` route requires contiguous BF16
embeddings and classifier weights that both need gradients, no external
`dLSE`, no vocabulary-parallel reduction, and a sufficiently large work
surface. MiLe must also have a finite weight bound. The current shape gates are

```text
D >= 256 and (B_effective + V) * D >= 8,388,608
or
min(B_effective, V) * D >= 1,048,576
```

For a controlled stress test of `cce_kahan_full_c`, an expert caller can set
both accumulation overrides explicitly in the benchmark process.

```bash
export CCE_MU_FUSED_CAST=1
export CCE_DE_ACCUM_DTYPE=fp16
export CCE_DC_ACCUM_DTYPE=fp16
```

Explicit dtype overrides bypass automatic eligibility checks. To reproduce
the separate correction with FP32 accumulation, set `CCE_MU_FUSED_CAST=0`
and both dtypes to `fp32`. Remove the overrides to restore automatic dispatch.
Validate precision and training stability on the target GPU before relying
on the mixed-precision route.

## Memory contract

The penalty reads classifier rows directly. The following sizes exclude
ordinary CCE gradients and any distributed communication workspace.

| FP32 state | Elements | Lifetime |
| --- | ---: | --- |
| Partial row sums | $S D$ only when $S>1$ | Local forward |
| Local or global sum | $D$ | Forward |
| Mean vector $\mu$ | $D$ | Saved for backward |
| Global row count | $1$ | Saved for backward |
| Penalty | $1$ | Scalar output |

The partial workspace is at most $32D$ FP32 elements, or $128D$ bytes.
The separate backward visits the existing classifier gradient with an extra
read and write per element. The fused route writes the usual cast destination
from the accumulator in a single pass. Neither route constructs a dense
$V\times D$ correction tensor.

## Soft centering

A coefficient such as `1e-4` penalizes the common component at each loss
evaluation. Its effect depends on the optimizer, learning rate and training
duration. The classifier retains its learned mean during the forward pass.

## Usage

```python
from cut_cross_entropy import linear_cross_entropy

loss = linear_cross_entropy(
    embeddings,
    classifier,
    labels,
    shift=1,
    impl="cce_kahan_full_c",
    mu_loss_enabled=True,
    mu_loss_lambda=1e-4,
)
```

Combined with MiLe:

```python
loss = linear_cross_entropy(
    embeddings,
    classifier,
    labels,
    shift=1,
    impl="cce_kahan_full_c",
    mile_enabled=True,
    mile_gamma=1.0,
    mu_loss_enabled=True,
    mu_loss_lambda=1e-4,
)
```

Mu loss is supported by CCE implementations and is intentionally rejected by
`impl="torch_compile"`. Setting `mu_loss_enabled=False` keeps the ordinary CCE
path and does not allocate the mean-embedding state.

## Source and validation

- Kernels: [`cut_cross_entropy/mu_loss.py`](../cut_cross_entropy/mu_loss.py)
- Gradient finalization in [`cut_cross_entropy/cce_backward.py`](../cut_cross_entropy/cce_backward.py)
- CCE integration: [`cut_cross_entropy/cce.py`](../cut_cross_entropy/cce.py)
- Tests: [`tests/test_cce_mu_loss.py`](../tests/test_cce_mu_loss.py)

The tests compare loss and gradients with a dense FP32 reference, cover MiLe
composition and vocabulary parallelism, verify the explicit disabled path, and
check that invalid coefficients and unsupported reductions are rejected.
