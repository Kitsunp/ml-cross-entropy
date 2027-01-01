# Can we change token emphasis without changing the scale gradient?

[Register](formulations.md) · [F2 and R2](residual-theory.md) · [Implementation](../../benchmark/mile_variants.py)

**Exploratory study after the two byte confirmations.** At 14,080 steps F2 changed mean confidence minus accuracy from +0.0516 to +0.0076 on the play text and from −0.0002 to −0.0431 on the story text. This single signed gap can hide large errors within bins. It motivates an intervention on the logit scale.

## An update with two constraints

Consider one population of valid labels. Scale every logit by $\beta$ and hold the network fixed. At $\beta=1$,

$$
d_i=\partial_\beta[-\log\mathrm{softmax}(\beta z_i)_{y_i}]
    =\sum_v p_{iv}z_{iv}-z_{iy_i}=\ell_i-H_i.
$$

CCE already provides these last two scalars on its entropy path. Write $D=d-\bar d$ and $S=\operatorname{sign}(D)$. For any scores $x_i\in[0,1]$ define

$$
b=\frac{\overline{D(x-\bar x)}}{\overline{|D|}},
\qquad
P(x)=\frac{x-\bar x-b(S-\bar S)}{1+2|b|}.
$$

Use $P=0$ for constant $d$ or mean absolute deviation below machine epsilon. Use detached weights $w=1+\alpha P$. OR05 uses $x=1-p_y$, OH05 uses $x=H/\log V$, OB05 uses their confidence-gated product $(1-H/\log V)(1-p_y)$. All use $\alpha=1/2$. ORN05 reverses OR05 with $\alpha=-1/2$.

* **Mass.** Both terms in the numerator have mean zero.
* **Scale.** $\overline{D(S-\bar S)}=\overline{|D|}$, so $\overline{(w-1)d}=0$. Weighted and ordinary CE have the same derivative along the shared logit scale, before optimizer transforms. The projection is oblique. The sign direction bounds the correction even for an extreme loss.
* **Bounds.** $|x-\bar x|\le1$ and $|S-\bar S|\le2$ give $|P|\le1$, hence $w\in[0.5,1.5]$ and $\mathrm{ESS}/n\ge1/1.25=0.8$. The sign pair has the same ESS on the same logits. These facts say nothing about every parameter gradient or later calibration.

This is a new hypothesis in this checkout. No claim of priority. It needs additional reductions over rows. Only the research implementation pays for them. A native candidate would have to justify its cost in paired tests.

## How to falsify the explanation

The design below is fixed before running these projections or calibrating a checkpoint. It uses previously inspected texts and **development seeds 17, 53 and 91**. The six-seed native confirmation remains a separate result.

1. Train the dense byte model for 14,080 updates at the original constant rate, with the same 16 × 128 sampling and AdamW as the development screen. Compare CE, M1, F2, R2, OR05, ORN05, OH05 and OB05. Evaluate ordinary CE at 7,040 and 14,080. Compare against CE within each text and seed.
2. Use Tiny Shakespeare, the 9 MiB TinyStories training prefix, and a shorter TinyStories prefix with the same byte count as the training split of Tiny Shakespeare. Keep exactly the same story validation segment for both training sizes. The shorter prefix changes which stories are available as well as how often sequences recur. The comparison tests sensitivity to that combined change. Sampling is with replacement. Tokens divided by corpus size is an average exposure, not an exact epoch count.
3. **CAL** at both checkpoints uses the first quarter of the held-out bytes to fit a single positive inverse temperature $\beta\in[0.5,2]$ by minimizing ordinary CE. Reset context at the split and score the remaining bytes, excluding the single transition across it. Apply the identical procedure to CE. Compare raw and scaled NLL, Brier score, confidence and top-1 accuracy on that same suffix. Scaled and original full-segment CE have different target sets.
4. A smaller residual gap after calibration is evidence that a **global** scale explains a component of the gap. A persistent gap points to other changes. No ranking change is expected for positive scales in exact arithmetic. Neither the policy nor the scale may be selected on the evaluation suffix. Report all arms and keep this diagnostic out of the production loss.

## Sources and limits

[Guo et al.](https://proceedings.mlr.press/v70/guo17a.html) fit one post-training temperature. Here the same direction also constrains detached token weights during training. [Muennighoff et al.](https://arxiv.org/abs/2305.16264) study repeated training data. [Training-time augmentation](https://arxiv.org/abs/2606.16246) changes inputs under data constraints. This study keeps inputs clean. [TF-IDF weighted CE](https://arxiv.org/abs/2609.11029) uses text statistics. The present scores depend on the model and the current label. The underlying models, corpora and training budgets differ.

These comparisons do not prove propriety, robustness to label noise or convergence at LLM scale. Scaling an untied linear head after training can be folded into its parameters. Scaling a shared head, a softcapped score or a pointer gate can also change other computations. No automatic rescaling is applied.
