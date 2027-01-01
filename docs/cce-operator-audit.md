# Auditing the linear cross-entropy operator

Use [the CCE diagram](../assets/cce_kernel.svg) to follow a single row. Let $B$ count valid predictions after shifting, $D$ be the hidden width and $V$ the global vocabulary size. Bare CE here means single-target CE with MiLe, μ, patch training, metrics, Top-k and returned LSE switched off. Record the gradient preset separately.

## From the papers to this checkout

Wijmans et al. tile the output projection, reduce log-sum-exp (LSE) online, retain the correct score and recompute tiles during backward. Their implementation study also sorts vocabulary rows by average logit to cluster small gradient blocks. [ICLR 2025, `4 and Table 1](https://proceedings.iclr.cc/paper_files/paper/2025/file/aa963ac256590bb7ad5fc26c68229a3a-Paper-Conference.pdf) [Authors' implementation](https://github.com/apple-aiml-research/ml-cross-entropy)

[This fork](../cut_cross_entropy/cce.py) preserves the tiled objective, clamps the computed NLL at zero and requests neither average logits for sorting nor a vocabulary permutation. The [dense fallback](../cut_cross_entropy/torch_compile.py) forms logits for all compacted predictions and local classes. On an unsharded head that is a $B\times V$ intermediate. A third benchmark control is chunked linear CE. PyTorch's development documentation describes a chunked path that precomputes gradients in forward, so compare whole forward-plus-backward intervals and record availability in the tested version. [PyTorch linear cross-entropy](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.linear_cross_entropy.html)

[MiLe](mile.md) uses detached weights proportional to $(1+H_i)^\gamma$, with $H_i=L_i-\sum_j p_{ij}z_{ij}$ and $L_i=\log\sum_j\exp z_{ij}$. The released trainer floors probabilities and averages reciprocal normalizers across ranks. Here weights average one within each local valid population. Optional grouping and the ESS constraint extend the published recipe. Grouping follows the input position through a shift. [Su et al., NAACL 2024](https://aclanthology.org/2024.findings-naacl.18/) [Authors' trainer](https://github.com/suu990901/LLaMA-MiLe-Loss/blob/e4a2edb5467ccd1b6ec5fcbf6bb758549bb538b7/utils/trainer.py#L22-L43) [Derivation and limits](mile-related-work.md)

## What actually runs

| Stage | Behavior and review point |
| --- | --- |
| [Compaction](../cut_cross_entropy/utils.py) | Pair input $t$ with target $t+s$ inside each sequence. Exclude ignored and out-of-range labels before computing $B$. A fully ignored batch has no empirical mean. Skip empty contributions when reporting token metrics. |
| [Forward with locks](../cut_cross_entropy/cce_lse_forward.py) | Programs merge row statistics under a lock. A block barrier publishes all stores before release. With `CCE_AUTOTUNE=0` the single-target path computes an indexed diagonal separately. Patch scores come from the projected tiles. |
| [Split forward](../cut_cross_entropy/cce_lse_forward_split.py) | Programs write partial statistics, then a second kernel merges them. $S$ splits require $S B$ partial LSE values, plus any moments or ranking keys. Automatic selection requires $0<B\le512$, multiple splits, non-FP32 inputs and no MiLe moment. Explicit `split` can compute that moment. |
| [Backward](../cut_cross_entropy/cce_backward.py) | Recompute probabilities from LSE, use eligible atomic adds or locks to accumulate gradients. With one target, no softcap and $B V_{\rm local}\ge2^{24}$, apply the target correction separately. Low-precision rounding can vary with this choice and reduction order. |
| [Presets](../cut_cross_entropy/cce_utils.py) | `cce` defaults to filtering both products at `finfo(compute_dtype).eps / 32`. `cce_kahan_full_c` protects the classifier product and `cce_kahan_full_e` protects the embedding product. These names describe buffer and filter policies. There is no Kahan compensation tensor. `cce_exact` disables both filters and requests FP32 buffers. |
| [Compilation](../cut_cross_entropy/linear_cross_entropy.py) | The [custom operator](../cut_cross_entropy/cce_compile.py) covers compiled CUDA FP16/BF16 compute with mean reduction, no vocabulary sharding, no returned LSE and either positive shift or patches. It pads saved row statistics to shape capacity. Shifted backward rebuilds valid indices. Stable graph shapes still entail this work. |

For a precision control, set both `CCE_DE_ACCUM_DTYPE` and `CCE_DC_ACCUM_DTYPE` to `fp32`, choose `cce_exact` and set FP32 matmul precision to `highest`. This leaves input quantization and tile rounding intact. On eligible Blackwell BF16 shapes, `cce_kahan_full_c` can accumulate in scaled FP16. Check [dispatch guards](../cut_cross_entropy/cce_backward.py) and [precision tests](../tests/test_cce_fp16_extensions.py) before attributing differences to the loss.

## Two regression cases

**An independent LSE gradient.** With detached weight $w_i$, upstream CE multiplier $a_i$ including reduction and upstream LSE multiplier $b_i$, the score derivative before the softcap chain rule is

$$
g_i=a_i w_i(p_i-e_{y_i})+b_i p_i .
$$

For a confident correct prediction, the first term can vanish while the second remains large. The kernel bypasses the CE filter when an LSE gradient is supplied. [The CUDA regression](../tests/test_cce_lse_gradient_filter.py) compares gradients of inputs, weights and bias against dense CE plus summed LSE across four presets. Separately, rounding $p_y$ to one can itself erase a small target gradient. Test that effect with FP64 margin sweeps and score-gradient row sums before drawing conclusions about training. [Barron et al., 2026](https://arxiv.org/abs/2610.31642) [Sun and Wang, 2026](https://arxiv.org/abs/2612.21198)

**Uneven vocabulary shards.** For $V=5$ split into widths 3 and 2, doubling local width gives limits 6 and 4. The two ranks disagree on both label 4 and invalid label 5 before collectives. Use `VocabParallelOptions.from_vocab(5, group)` or pass `global_vocab_size=5` on every manual shard. Omitting it declares equal widths. The [options](../cut_cross_entropy/vocab_parallel/utils.py) check local contradictions at setup. Callers must ensure nonempty, disjoint, exhaustive intervals and identical labels and masks across the group. The bound requires no collective. Group reductions merge LSE, probability-weighted local moments and target scores. Set `reduce_e_grad=False` only if the caller handles the embedding gradient. [Two-rank Gloo regression](../tests/test_vocab_boundaries.py)

## How to isolate a timing difference

The [original profiler](../benchmark/cce_profile.py) compares `ce` with `mile_mu`. That pair changes two objectives. [Earlier revisions](history/README.md#scaled-fp16-gradients) also changed accumulation and scheduling. Test the following hypotheses on identical inputs and labels, with μ disabled.

1. **Dispatch explains the gap.** Replay CE and MiLe under `auto`, then pin `CCE_FORWARD_REDUCTION=lock` and FP32 buffers for both. A persistent gap within the same kernel family weakens this explanation.
2. **Entropy work explains the gap.** Compare bare CE, MiLe at $\gamma=0$ and MiLe at $\gamma=1$. Uniform weights are a mathematical control. The current MiLe path still requests the moment at zero. A candidate shortcut must preserve rounding policy, empty-batch behavior and reported metrics.
3. **Reporting explains the gap.** Repeat each pair with metrics off, detached means only, then Top-3 and Top-5. [Top-k](../assets/metrics_kernel.svg) ranks existing scores with smaller IDs winning ties. It requires unsharded mean loss metrics. The inactive hits@5 slot in Top-3 mode holds zero. Exclude flagged intervals from published accuracy. [Finalize](metrics.md) summed counts and token-weighted losses once per interval. Only the exponential of pooled unweighted token CE is ordinary token perplexity.

Record checkout and imported module path, hardware, software, shape, valid count, precision, autotuning and graph recompilations. Warm each variant separately, alternate paired order and report dispersion, synchronized forward and backward times, peak allocated memory and gradient error. Kernel timings alone cannot establish full-model throughput or validation quality.
