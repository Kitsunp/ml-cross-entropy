# Stable MiLe weights in a tiled loss

[Architecture](architecture.md) · [Kernel diagram](../assets/mile_kernel.svg) · [Derivation and prior work](mile-related-work.md) · [Synthetic training control](mile-ess-toy.md) · [Commit index](history/README.md)

The numerical corrections apply to existing calls. The experimental concentration constraint is **off by default**. Use it only for a deliberate change to token weighting. The measurements below concern one CUDA device and a defined workload.

## Does less concentration improve prediction?

**It helped at γ = 16. Ordinary CE won this 880-step screen.** See [the 14,080-step comparisons](research/long-runs.md) for the later reversal and the second corpus. The table shows mean unweighted validation loss in nats per byte on [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare). Lower is better. We used the same initialization and training windows for each objective within a seed.

| Training objective | 220 updates | 880 updates |
|---|---:|---:|
| CE | 2.46353 | **2.19469** |
| MiLe, γ = 1 | **2.46165** | 2.21187 |
| MiLe, γ = 16 | 2.53011 | 2.46507 |
| MiLe, γ = 16, ρ = 0.8 | 2.47996 | 2.29277 |

At 880 updates, the floor reduced loss by 0.17230 nats per byte (6.99%) relative to the same high exponent without a floor. All three seeds favored ordinary CE over every MiLe setting at this budget. The small early advantage of γ = 1 over CE reversed. This short byte-level experiment supports keeping the floor optional. It cannot predict the result of longer pretraining with a large tokenizer.

<details>
<summary>Training setup, per-seed results and reproduction</summary>

The [script](../benchmark/mile_text.py) runs a two-layer causal Transformer with four heads, width 128, a byte vocabulary of 256 and learned positions. Each update uses 16 windows of 128 next-byte targets, BF16 autocast, fused AdamW at 0.001 and `cce_kahan_full_c`. There is no masking, μ penalty or dropout. Within each budget the four runs share training offsets and initial weights for seeds 17, 53 and 91. The longer run was added after the short one. It restarts from the seed.

The first 1,003,854 bytes provide training windows. Evaluation uses the remaining 111,540 bytes, scoring all 111,539 next-byte targets once with dense FP32 CE. Paths, corpus digest, individual results and a concentration diagnostic are in the [24 run records](../benchmark-results/mile-rtx5070ti/tinyshakespeare.json). The diagnostic asks whether γ = 16 *would* trigger the bound on a validation batch. It does not count activations during training. For measured activation counts, see the [synthetic control](mile-ess-toy.md).

~~~sh
curl -fsSL https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt -o tinyshakespeare.txt
export OMP_NUM_THREADS=2 CCE_AUTOTUNE=0 CCE_FORWARD_REDUCTION=auto PYTHONPATH=.
python3 -B benchmark/mile_text.py tinyshakespeare.txt --steps 220
python3 -B benchmark/mile_text.py tinyshakespeare.txt --steps 880
~~~

</details>

## A failure with only two tokens

Consider two valid tokens, one in each Boolean population, with entropies 0 and 9 and NLLs both equal to 1. Regardless of the exponent, each singleton must have normalized weight 1. The earlier token kernel scaled both groups by a shared maximum and found one sum by subtracting the other from the total. At exponent 8 the rescaled weights were approximately $10^{-8}$ and 1. Their FP32 sum rounded to 1. Subtracting 1 left zero. A denominator clamp of $10^{-20}$ then gave a weight near $10^{12}$. At exponent 80 the small raw weight had already underflowed.

| Controlled input | Original result | Corrected result | Expected |
|---|---:|---:|---:|
| Singleton weight, 2 rows, γ = 8 | ≈10¹² | 1 | 1 |
| Singleton weight, 16,385 rows, γ = 80 | 0 | 1 | 1 |
| Patch mean, 2 and 129 rows, H = NLL = 9, γ = 80 | NaN | 9 | 9 |
| Five equal logits at 2²⁴, chunk size 2, γ = 1 | 2 | 1.609438 | ln 5 |
| Five equal logits at 0, chunk size 2, γ = 500 | NaN | 1.609438 | ln 5 |

The first three rows test the weight and patch reducers with injected statistics. The last two exercise the public chunked reference. These are adversarial examples, not estimates of their prevalence in corpora. The baseline is [d8905f3](https://github.com/Kitsunp/ml-cross-entropy/commit/d8905f3dc69952880c9bd159952be109b72d85a7).

### Population-local normalization

For each nonempty population $G$, let $b_i=\log(1+H_i)$ and $m_G=\max_{j\in G} b_j$. Compute

$$
r_i=\exp(\gamma(b_i-m_G)), \qquad
u_i=|G|\frac{r_i}{\sum_{j\in G} r_j}.
$$

The maximum-weight member contributes one even if every smaller weight underflows. Distinct accumulators remove subtraction of nearly equal totals. The large token kernel counts members in an integer lane before computing the complement. A single zero-initialized buffer also holds both maxima. The ordinary bounded exponent-one path can sum $1+H_i$ directly. No extra pass over the vocabulary is needed. The [implementation](../cut_cross_entropy/cce_mile.py) covers both sides of the 16,384-row threshold.

The non-fractional [patch path](../cut_cross_entropy/cce_patch.py) uses the peak over **active rows** for general powers. Its denominator weights each row by the number of valid target slots. An empty row must never determine the peak. Fractional patch grouping already used independent maxima and retains its existing semantics. Populations on separate data-parallel workers are not normalized jointly.

### Centered streaming reference

A maximum shift protects the exponential, but adding an enormous maximum back before subtracting the target or the mean can lose the small residual. The [chunked reference](../cut_cross_entropy/mile.py) now maintains a maximum $m$, normalizer $S=\sum e^{z-m}$ and centered moment $T=\sum e^{z-m}(z-m)$. For a new tile $B$, write $m'=\max(m,\max B)$ and $d=m-m'$. With the old value of $S$,

$$
T'=e^d(T+dS)+\sum_{z\in B} e^{z-m'}(z-m'), \qquad
S'=e^d S + \sum_{z\in B} e^{z-m'}.
$$

An empty prefix contributes zero. The results are $H=\log S-T/S$, $\ell=(m-z_y)+\log S$ and $p_j=\exp((z_j-m)-\log S)$. The implementation gathers $z_y$ from the tile used in the reduction, reuses tile storage, and avoids data-dependent host branches in the backward loop. It retains one additional FP32 scalar per valid row for backward. Temporary storage remains proportional to the tile, with full parameter and gradient buffers accounted for separately.

This improvement applies to the reference. The fused CCE loss still consumes its ordinary FP32 LSE, mean-logit and target statistics. Final subtraction cannot recover information already rounded out of those statistics. Equal logits with a huge offset on the reference do not establish invariance of the fused path. Neither route promises correct results for nonfinite projected logits or a mathematically unrepresentable reduction.

## Optional experiment with a bound on concentration

For $n$ valid rows in a group, $u$ has mean one. With $v=\operatorname{mean}((u-1)^2)$, the relative effective sample size of the weights is $1/(1+v)$. The nearest feasible weights in squared Euclidean distance are

$$
w_i=1+\alpha(u_i-1),\qquad
\alpha=\min\left(1,\sqrt{\frac{1/\rho-1}{v}}\right), \quad 0<\rho<1.
$$

Uniform weights remain uniform. At $\rho=0$ retain ordinary MiLe, at $\rho=1$ force uniform weights. This preserves group mass and weak ordering. Weights are detached. At unit upstream gradient and mean reduction, the contribution to an uncapped logit derivative is $w_i(p_{ij}-\mathbf{1}_{j=y_i})/N$. No derivative of $\alpha$ is added. Compare with the [independent FP64 bisection oracle](../tests/test_mile_population.py).

The implementation uses the ratio $n\sum r_i^2/(\sum r_i)^2$ to obtain $1+v$. FP32 reduction order affects the last bits, especially close to uniformity. A fixed fraction avoids repeatedly specializing the kernel. For $R=(1+\log V)^\gamma$, the lower bound $4R/(1+R)^2$ allows an inactive constraint to be eliminated before launch. The calculation uses $1/R$ to avoid overflow. A nontrivial active threshold adds second-moment arithmetic and at most two four-byte slots across the entire large-token reduction. No new weight vector or extra CCE backward launch is needed.

This is a proposed combination of prior ideas for detached MiLe training. Its [mathematical precedents](mile-related-work.md) include earlier ESS measures and adaptive power tempering. The concentration constraint alone proves nothing about gradient norms, convergence or downstream quality.

~~~python
from cut_cross_entropy import linear_cross_entropy

loss, metrics = linear_cross_entropy(
    hidden, classifier, clean_ids, shift=1, impl="cce_kahan_full_c",
    mile_enabled=True, mile_gamma=1.0, mile_group_mask=input_mask,
    mile_min_ess_fraction=0.8,  # Experimental. Omit to keep ordinary MiLe.
    return_loss_metrics=True,
)
loss.backward()
~~~

The separate reference uses `linear_mile_loss(..., group_mask=input_mask, min_ess_fraction=0.8)`. Positive floors require token MiLe. The patch and Copy-Paste APIs do not inherit this experimental policy. The reference now excludes out-of-range class indices like native CCE and returns a differentiable zero for an all-ignored batch. Supply integer targets and an exponent representable in FP32.

## Store, synchronize, release

A scalar lock release cannot stand in for the completion of stores by all warps in a block. The lock-based [forward](../cut_cross_entropy/cce_lse_forward.py) now synchronizes the block after the LSE, optional moment and Top-k stores and before releasing the lock. This matches the [Triton reduction example](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html) and the repository's backward lock helper. The barrier adds synchronization within a block. It allocates no global buffer and launches no kernel. The staged split path is unchanged.

One pre-fix BF16 comparison returned 5.5813999 for a dense reference of 5.6241589. Omitting columns 0–127 from the normalizer and mean of the final 17 active rows reproduces that discrepancy to about $4\times10^{-7}$. This is a diagnostic reconstruction, not a trace of a lost write. Ordinary repeated runs also passed before the fix. The [stress regression](../tests/test_cce_lock_publication.py) checks each row directly against dense logits, with and without Top-k.

## Matched measurements

On one RTX 5070 Ti the six fused cases had identical allocation peaks in both checkouts. The FP32 **chunked reference** reduced its additional peak by 67.1% and was faster in all eight pairs. Timing differences on the fused paths varied in sign. The short Transformer run showed a slowdown, so we repeated it with longer blocks. Both runs are included.

| Workload | Original ms | Revised ms | Paired change | Pair range | Extra MiB, old → new |
|---|---:|---:|---:|---:|---:|
| CE | 87.523 | 87.241 | −0.39% | −0.92 to +3.63% | 158.10 → 158.10 |
| MiLe + μ | 90.044 | 86.995 | −1.99% | −18.02 to +1.96% | 158.21 → 158.21 |
| Grouped + μ, γ = 1 | 90.642 | 90.544 | −0.13% | −3.58 to +3.77% | 158.23 → 158.23 |
| Grouped + μ, γ = 8 | 91.416 | 90.721 | −0.11% | −2.77 to +1.39% | 158.23 → 158.23 |
| Patches + μ, γ = 2 | 38.012 | 38.289 | −0.25% | −9.71 to +6.38% | 205.24 → 205.24 |
| Chunked reference | 3.641 | 3.124 | −14.75% | −27.37 to −4.19% | 28.97 → 9.52 |
| Transformer, 8 × 10 steps | 5.104 | 5.314 | +2.15% | −4.48 to +8.68% | 118.29 → 118.29 |
| Transformer, 20 × 64 steps | 5.163 | 5.181 | −0.24% | −2.72 to +11.53% | 118.29 → 118.29 |

Each time column is the median of block medians. **Paired change** takes the median of the within-pair ratios minus one. These summaries can differ in sign. Negative means faster. For the longer run, the revision was faster in 12 of 20 pairs. The median paired wall-time change was −0.53%. This does not establish a speedup or rule out a small slowdown on other runs.

With the **same revised code** on both sides, requesting ρ = 0.8 instead of 0 gave +0.31% for the grouped γ = 8 head and +0.19% for the Transformer, with unchanged measured peaks. These random batches measure the cost of enabling the calculation. They do not establish how often it changes the weights. The [synthetic classification control](mile-ess-toy.md) deliberately triggers it.

<details>
<summary>Workloads, memory accounting and reproduction commands</summary>

[Main comparison](../benchmark-results/mile-rtx5070ti/paired.json) · [Longer Transformer run](../benchmark-results/mile-rtx5070ti/transformer.json) · [ESS on and off](../benchmark-results/mile-rtx5070ti/ess.json)

The [driver](../benchmark/compare_mile_population.py) alternates the order in each pair. Each process verifies the checkout it imports and records a digest of the measured sources. The baseline is `d8905f3` and the implementation is `d25b0cf`. Both used WSL, PyTorch 2.14.0+cu132, CUDA 13.2, Triton 3.8.0 and seed 2027. CUDA events time each step after warmup. A separate synchronized step measures peak allocated bytes above the resident allocation after clearing gradients. This excludes allocator reserve and other processes. A small change below allocation granularity can be invisible.

The [workloads](../benchmark/mile_population.py) use generated tensors. The BF16 head runs forward and backward with `cce_kahan_full_c`, B = 64, T = 512, D = 512, V = 64,402 and 27,310 valid next-token targets. The Boolean mask has probability 0.15. Patches use 128 rows of four slots per sequence. The FP32 reference uses B = 4, T = 256, D = 128, V = 8,192 and 1,024-column tiles.

The Transformer step includes two causal layers, learned positions, a separate classifier, grouped MiLe + μ, backward and fused AdamW. It uses B = 16, T = 256, D = 256, four heads, V = 16,384, FP32 parameters and BF16 autocast. A mask replaces 15% of inputs in expectation. Maximum recorded absolute loss differences were below 0.000005 in the head tests and 0.0001 at the sampled Transformer endpoints. These timings do not test distributed training or a production model.

Run in a Git clone with the baseline available. The [history snapshot](history/README.md) stops at the baseline.

~~~sh
git worktree add --detach ../cce-baseline d8905f3
export OMP_NUM_THREADS=2
python3 -B benchmark/compare_mile_population.py ../cce-baseline --output paired.json --pairs 8 --steps 10 --warmup 4
python3 -B benchmark/compare_mile_population.py ../cce-baseline --output transformer.json --cases train --pairs 20 --steps 64 --warmup 8
python3 -B benchmark/compare_mile_population.py . --output ess.json --cases group8 train --pairs 8 --steps 16 --warmup 6 --ess 0.8
~~~

</details>
