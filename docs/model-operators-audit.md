# Model operators around cross-entropy

[Training overview](architecture.md) · [Loss audit](loss-operators-audit.md) · [Loss experiments](research/formulations.md)

These components can change the hidden states seen by the classifier. Only the language-model
wrappers below call the loss. Installing the package leaves the choice of embedding, residual
streams and position encoding to the model.

| Operator | Original objective | What to check here |
|---|---|---|
| [Leviathan](../assets/leviathan_kernel.svg) | Share input parameters across token IDs while keeping a separate output head. [§3.1](https://arxiv.org/html/2601.22040v3#S3.SS1) | The spline scale is fixed. Replacing the generator creates new parameters. |
| [JTok and JTok-M](../assets/leviathan_jtok_kernel.svg) | Modulate each layer with token-indexed tables. [§§3.2–3.3](https://arxiv.org/html/2602.00800v1#S3.SS2) | Here splines replace table lookups. Set the mixture residual scale explicitly. |
| [PolyNorm](../assets/normalization_kernels.svg) | Learn a mixture of separately normalized powers. [PolyCom, Eq. 3](https://arxiv.org/html/2411.03884v1#S2) | The implementation uses RMS normalization. Match coefficient scales before comparing. |
| [SiameseNorm](../assets/normalization_kernels.svg) | Couple two streams through a shared residual block. [§4.2](https://arxiv.org/html/2602.08064v1#S4.SS2) | The operator mixes streams. The surrounding model owns the two updates and depth scaling. |
| [REPO-GRAPE](../assets/repo_grape_kernel.svg) | Predict continuous positions and encode them geometrically. [RePo, Eq. 6](https://arxiv.org/html/2512.14391v1#S3.SS2) · [GRAPE](https://arxiv.org/abs/2512.07805) | Supply learned positions. Check shared keys and packed boundaries separately. |

## What changes for CE and MiLe?

With plain CE the valid target rows have unit weight. With [token MiLe](mile-research.md) the
weights depend on predictive entropy and are detached. A change upstream can alter both the
prediction and the weights of **other rows in its group**. A router's valid inputs,
[MEAP](meap.md) replacements and shifted CE labels are three different masks. For example, an
input at $t$ can feed a supervised prediction even when the label at $t$ is ignored. With shift
one, check the label at $t+1$.

<details>
<summary>Proposed experiment · does an operator help more with MiLe?</summary>

For one operator at a time, train the baseline and the variant with CE and with the same MiLe
rule. Let $L_{a,b}$ be held-out **unweighted** mean NLL with operator $a$ and loss $b$. Evaluate

$$
I = (L_{1,\mathrm{MiLe}}-L_{0,\mathrm{MiLe}}) - (L_{1,\mathrm{CE}}-L_{0,\mathrm{CE}}).
$$

A negative value means a more favorable change in NLL under MiLe. Pair seeds, tokenizer,
batches, mask draws, update budget and decoder. Report absolute NLL, frequency slices, effective
sample size, parameter count, full-step time and peak allocation. A paired interval spanning
zero leaves the interaction unresolved. This control has no training result yet.

</details>

<details>
<summary>Leviathan · parameters, modes and checkpoints</summary>

[Execution diagram](../assets/leviathan_execution.svg) · [Implementation](../cut_cross_entropy/leviathan/core.py) · [Dispatch](leviathan-triton.md) · [Integration tests](../tests/test_leviathan_integration.py)

For vocabulary $V$, $k$ digits in base $b=\lceil V^{1/k}\rceil$ select rows of $k$ codebooks.
Their sum $z$ feeds $h$ heads of seed width $d$. Each computes $\sigma(\mathrm{LN}(Wz)/2)$,
normalized quadratic splines on $G$ knots, $r$ product modes and a projection to width $D$. The
generator has $kbd+h(d^2+2d+dGr+rD)$ trainable scalars. The
[example LM](../cut_cross_entropy/leviathan/model.py) adds its own $V D$ classifier and
LayerNorm. It demonstrates shifted CE without a transformer stack.

The paper learns the spline scale per head and coordinate. Here the distance is $(G-1)|x-c_g|$
and the basis remains quadratic. Products use sign parity and $\exp\sum_i\log(|\phi_i|+10^{-9})$.
A zero factor has zero derivative by the absolute-value convention. Large products can still
overflow. Validate IDs upstream. With $V=64$ and $k=3$, the reference maps ID 64 to the same
digits as 0.

* **Execution.** The [dispatcher](../cut_cross_entropy/leviathan/dispatch.py) checks geometry and BF16. The low-level `exact` path uses FP32 spline arithmetic. `fast` is approximate. The [automatic dot policy](../cut_cross_entropy/leviathan/runtime_policy.py) requires compute capability ≥ 12.0 and $(d,G,r)=(128,16,64)$. The scalar path covers other supported geometries.
* **Storage.** For $N$ input positions the [native training path](../cut_cross_entropy/leviathan/forward_impl.py) keeps seed, normalized coordinates, row statistics and modes. The normalized coordinates alone cost $4hNd$ bytes by default. Inference can skip these checkpoints. A shared-seed call also returns $z$ to JTok. An observed call requires native training checkpoints.
* **Masking.** A reserved MEAP input receives the learned replacement. Its LEV output gradient is blocked. The shared seed can still receive a JTok gradient. Set `valid_mask` for that consumer explicitly. [Numerical controls](../tests/test_leviathan_mask_numerics.py)

Install the [NeoLLM replacement](../cut_cross_entropy/leviathan/neollm.py) before the optimizer.
A CPU check found zero shared parameter objects between the original generator and its first
replacement. The adapter preserves state-dict names. For a learned-scale control, start with
$s_i=(G-1)\exp(a_i)$ at $a_i=0$ and use the dense basis. Reject this change if the rare-token
NLL gain fails to repeat at equal budget. A smaller scale widens the support, so the
[four-slot compact stencil](../cut_cross_entropy/leviathan/spline_support.py) would need a new
bound.

</details>

<details>
<summary>JTok and JTok-M · routing and the cost of a surface</summary>

[Formulas and gradients](leviathan-jtok.md) · [Code](../cut_cross_entropy/leviathan/jtok.py) · [Input controls](../tests/test_jtok_input_contract.py)

Write $u_e=M_e(x)W_e+xR_e$ for a generated surface at the caller's coordinate $x$, and
$q(u)=u/(\Vert u\Vert_2+\epsilon)$. Plain JTok returns $\Delta\odot(1+s\odot q(u_1))$. JTok-M
returns $\Delta+\lambda s\odot q(\sum_e \pi_e u_e)$. The top-$K$ logits from an RMS-normalized
router input select the experts. Their sigmoid scores are divided by the selected sum with an
epsilon floor. Invalid rows retain $\Delta$.

The [paper, Eq. 12](https://arxiv.org/html/2602.00800v1#S3.SS3) and the
[integration probe](../benchmark/leviathan_jtok_integration.py) use $\lambda=1/\sqrt{2L}$ for
$L$ layers. The low-level `jtokm_apply` default is 1. The adapter reads the model's scale. The
caller adds the [expert balance loss](loss-operators-audit.md#separate-penalties) separately.
Its probability sums cover all experts. An empty population reports zero loss and zero invalid
fraction. A nonempty fully masked population reports invalid fraction one.

The Torch baseline forms $N E D$ expert values. The Triton path caches $N K M$ mode products for
$M$ modes, plus route indices and weights. Routing still needs $N E$ logits. Compare the same
surfaces across backends before comparing them with table lookup. Align $x$'s width with the
spline coefficients. `auto` selects Triton on available CUDA inputs, where the kernel requires
matching FP16 or BF16 updates and coordinates.

</details>

<details>
<summary>Execution experiments · what remains optional</summary>

These experiments change how the derivatives are computed. Compare rounding errors when changing
precision or reduction order. Historical timings apply to their recorded shapes. Each comparison
needs forward and gradient parity, then a matched full step.

| Experiment | Change and decision |
|---|---|
| [LEV compact](LEVIATHAN_COMPACT_ANALYSIS_20261006.md) | Evaluate local support including a rounding halo. Opt-in for canonical grids on the validated dot geometry. Short comparisons leave long-run behavior open. |
| [LEV coefficient gradient](../cut_cross_entropy/leviathan/backward_kernels.py) | The dot path can combine coefficient and coordinate derivatives. Splitting the token sum into $S=2,4,8$ parts adds $4ShdGr$ bytes of FP32 partials before reduction. The default uses one part. |
| [LEV saved tensors](../cut_cross_entropy/leviathan/forward_impl.py) | FP16 normalized coordinates halve that buffer. A saved sigmoid coordinate adds $2hNd$ bytes. Both are optional. [BF16 premultiplication](leviathan-triton.md) of the mode and its gradient lost accuracy without an end-to-end gain. |
| [Sparse coefficient updates](JTOK_SPARSE_VJP_ANALYSIS_20261006.md) | Skip zero-support atomic updates. The measured JTok-M backward regressed. |
| [Compact spline derivative](JTOK_COMPACT_SPLINE_VJP.md) | Evaluate and differentiate only the local support. Mutually exclusive with sparse updates. Short runs missed the adoption targets. |
| [Projection split](JTOK_PROJECTION_REDUCTION_HYPOTHESIS.md) | Sum token partitions in fixed order. For $S$ splits the FP32 workspace costs $4ES(M+d)D$ bytes, capped at 128 MiB by the [planner](../cut_cross_entropy/leviathan/jtok_projection.py). Targets remain unmet. |
| [Route factorization](JTOK_ROUTE_VJP_FACTORIZATION_HYPOTHESIS.md) | Compute $\langle g,u_e\rangle$ by contracting $g$ with $W_e,R_e$ first. Avoid division by tiny $\pi_e$. A stable full-step gain remains unproven. |

</details>

<details>
<summary>Normalization · coefficient transfer and stream ownership</summary>

[PolyNorm](polynorm-cute.md) · [Source](../cut_cross_entropy/polynorm/reference.py) · [Tests](../tests/test_polynorm.py)

Define $R(x)=x/\sqrt{\mathrm{mean}(x^2)+\epsilon}$. Local PolyNorm computes
$b+\sum_{j=1}^3 w_j R(x^j)$ with weights stored in descending order. For nonzero rows and
negligible epsilon, matching the paper's Euclidean normalization requires $w_j=a_j/\sqrt D$ and
$b=a_0/\sqrt D$. Test small rows separately, where epsilon matters. Optional exclusive logits
remove a learned fraction of the projection onto $R(x)$ from the higher branches before
renormalizing.

[CuTe dispatch](../cut_cross_entropy/polynorm/compiler.py) requires widths divisible by four and ordinary branches. Small compiled expressions below $2^{23}$ elements stay visible to the compiler. CuTe saves four FP32 statistics per training row and replays dropout. Its exceptional scale protects the sixth moment. In a CPU FP32 reference check, a constant row of $10^7$ with only the cubic weight active returned zero instead of approximately one. Include a scaled FP64 oracle for such rows.

[SiameseNorm](siamesenorm.md) · [Source](../cut_cross_entropy/siamesenorm/reference.py) · [Tests](../tests/test_siamesenorm.py)

The operator mixes $s\odot w_x\odot R(x)+w_y\odot R(y)$ with optional outer affine RMSNorm. The
paper's practical topology normalizes the sum and scales the residual update to the HybridNorm
stream by $1/\sqrt{\ell+1}$. A fixed post-scale on the mixed input acts at a different location.
Compare both stream gradients and their updates over multiple layers. Torch is the default. The
custom paths store three FP32 row statistics. Triton supports eligible contiguous CUDA widths
through 4096, CuTe multiples of 32 through 1024.

</details>

<details>
<summary>REPO-GRAPE · shared keys and sequence boundaries</summary>

[Geometry](repo-grape-triton.md) · [Kernel](../cut_cross_entropy/repo_grape/triton.py) · [Torch oracle](../tests/test_repo_grape.py)

The caller supplies $z=f_\phi(h)$ from its position predictor. The kernel rotates fixed channel
pairs by $[P(i+\alpha(z-i))+p]\omega_r\exp(s_r)$ for slot $p$ of $P$. This selects a specific
family of planes within multiplicative GRAPE. Grouped queries share a key direction through a
normalized circular mean. For squared resultant at most $2^{-23}$ the key rotation uses the
identity. The phase contribution through this mean vanishes. Gradients still reach the key
input.

The fused path avoids a stored phase table. Its backward reduces FP32 parameter partials. Keep
frequencies fixed and learn the log scales. The operator requires CUDA. In the CPU oracle the
optional update $y_t=x_t+\gamma(x_t-x_{t-1})$ produced a derivative of $-0.25$ through a reset
position with $\gamma=0.25$. Resetting position IDs alone leaves this dependency intact. For
independent packed segments disable momentum or process the segments separately. Compare a
packed run with the concatenated isolated outputs and gradients.

</details>

<details>
<summary>Transformers · where the loss is connected</summary>

[Adapters](../cut_cross_entropy/transformers/patch.py) · [Loss bridge](../cut_cross_entropy/transformers/utils.py) · [CPU checks](../tests/test_transformers_loss_contract.py)

The [pinned dependency](../pyproject.toml) is Transformers 4.48.2. The Llama, Mistral, Phi-3,
Qwen2 and Gemma 2 adapters call shifted CE with labels. Gemma 2 also passes its final logit
softcap. The loss path omits logits. Use `train_only=True` when evaluation needs logits. Options
are shared by model family, so independently patched instances in one process can affect each
other.

The bridge honors `ignore_index`. For mean reduction with `num_items_in_batch` it divides summed
loss by the supplied count, following
[Transformers 4.48.2](https://github.com/huggingface/transformers/blob/v4.48.2/src/transformers/loss/loss_utils.py).
Supply a positive count consistent with the shifted targets. To test MiLe call
[linear_cross_entropy](../cut_cross_entropy/linear_cross_entropy.py) explicitly. The bridge
tests compare hidden-state and classifier gradients against dense shifted CE. They exercise the
helper independently of the five model classes.

</details>

<details>
<summary>Evaluation · one perplexity for the whole corpus</summary>

The [legacy training example](../training/train.py) flattens the batch NLL before dividing by
each sequence's count. For two sequences with two uniform binary predictions each this gives 4
per sequence. The correct pooled perplexity is 2. Averaging batch perplexities would still
depend on the partition.

The [external evaluator](../cut_cross_entropy/evaluation.py) sums unweighted NLL and valid
next-token counts, then calls [finalize_lm_metrics](metrics.md) once. Pass both hooks to a
[Trainer](https://github.com/huggingface/transformers/blob/v4.48.2/src/transformers/trainer.py)
you construct. The legacy script remains unchanged.

```python
from transformers import Trainer
from cut_cross_entropy.evaluation import CausalLMPerplexity

metric = CausalLMPerplexity(chunk_size=128)
training_args.batch_eval_metrics = True
trainer = Trainer(
    model=model, args=training_args, eval_dataset=validation,
    preprocess_logits_for_metrics=metric.preprocess_logits_for_metrics,
    compute_metrics=metric,
)
```

Use unshifted labels, masking the first token of each packed segment. The hook pairs logits at
$t$ with labels at $t+1$, excluding ignored and out-of-range IDs. It consumes already computed
logits in chunks and returns two FP64 values per example before Trainer gathers them. The
accumulator keeps 11 scalars between batches. It performs no collective. For standalone use,
pass the reduced rows directly to `metric(rows, compute_result=last_batch)` after gathering each
example once. Empty intervals omit CE and PPL. Call `metric.reset()` after an interrupted
interval.

[Partition controls](../tests/test_transformers_loss_contract.py) cover unequal lengths, an empty row, a custom ignore index and independent chunks. With an existing CCE pass, prefer its [scalar statistics](metrics.md) to avoid materializing logits solely for evaluation.

</details>
