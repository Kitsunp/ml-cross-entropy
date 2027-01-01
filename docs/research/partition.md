# Separating the group from the prediction within it

[Register](formulations.md) · [Byte comparisons](long-runs.md) · [Dense scores](../../benchmark/mile_tail.py)

**Development experiment, protocol 4.** The previous six-seed byte study gave a specific reason to test this decomposition. At step 14,080 on TinyStories, F2 added 0.016979 nats per validation byte from frequent targets and saved 0.007709 from the rest. Keeping the latter gain would require the cost per frequent target to fall from 0.020641 to below 0.009371. The previous experiment did not keep the probability assigned to the entire tail. Either more mass or better discrimination could explain the tail result.

## A measurable distinction

Build the frequent set $C$ by sorting byte types by training count, breaking ties by ID, and including types until at least 80% of target mass is covered. The remainder $T$ forms the tail. Let $b=1_T(y)$, $m=p(T)$ and $p^G$ denote $p$ restricted to $G$ and normalized. Then

$$
-\log p_y=\underbrace{-\log p(G(y))}_{\text{event}}
          +\underbrace{-\log p(y\mid G(y))}_{\text{identity}}.
$$

For example, if a tail byte has probability 0.02 and the tail has probability 0.1, the model assigns 0.2 to that byte conditional on the tail. Doubling the entire tail mass and leaving the conditional distribution unchanged saves $\log 2$ on a tail target, entirely in the first term. A gain on rare targets alone does not demonstrate better identity prediction.

### Four scores using the same partition

Set $\lambda=1/2$, $a_v=1+\lambda 1_T(v)$ and $A=1+\lambda m$. Apply the mean over target count throughout. Keep $p=\mathrm{softmax}(z)$ for evaluation.

| ID | Training score per prediction | What changes |
|---|---|---|
| CT05 | $\ell+\lambda b[-\log p(y\mid T)]$ | Only discrimination inside the tail. |
| PT05 | $-a_y \log(a_y p_y/A)$ | The same internal emphasis plus a change in the event gradient. |
| ET05 | $\ell+\mathrm{PT05}-\mathrm{CT05}$ | Only the event gradient. |
| CW05 | $a_y\ell$ | A control for weighting alone. Its population optimum is tilted. |

CT05 and PT05 specialize proper weighted scores from [Holzmann & Klar, Theorem 1](https://arxiv.org/pdf/1611.07345#page=3). The shifted softmax in PT05 also follows [Narasimhan & Menon, Eq. 9](https://arxiv.org/pdf/2107.04641#page=6). Use **plus** $\log a_v$ inside the softmax and the same factor $a_y$ outside the logarithm. The head here stays flat, unlike the explicit frequency factors of [Choi et al.](https://aclanthology.org/2020.emnlp-main.737/).

With $d=p^T-p^C$, the CE logit gradient splits into $(m-b)d+p^{G(y)}-e_y$. CT05 multiplies just the second part by $a_y$. In PT05 the first part is also multiplied by $(1+\lambda)/(1+\lambda m)$. Hence the difference in gradients is exactly

$$
\nabla_z(\mathrm{PT05}-\mathrm{CT05})=
\frac{\lambda(1-m)}{1+\lambda m}(m-b)d.
$$

CT05 adds zero to every frequent logit, including on a rare target. ET05 leaves the within-group term untouched. Shared parameters and AdamW can still change both conditional probabilities. With true conditional law $r$, CT05 has regret $\mathrm{KL}(r\Vert p)+\lambda r(T)\mathrm{KL}(r^T\Vert p^T)$. PT05 has regret $(a^\top r)\mathrm{KL}(\tilde r\Vert\tilde p)$ with $\tilde p_v=a_vp_v/A$. The event derivative of expected ET05 with respect to $m$ is the Bernoulli log score derivative multiplied by the positive factor $(1+\lambda)/(1+\lambda m)$. These arguments give strict propriety for the three scores for a fixed partition. Strict propriety gives no finite-budget performance guarantee.

### Causal and margin controls

**RA05** asks whether observing an infrequent input helps predict what follows. With two preceding inputs in the window let $I$ indicate a transition from $C$ to $T$. Freeze $\rho$ as the rate over eligible training prefixes. Use $w=1+0.5(I-\rho)$, or one for the first prediction. A fixed positive prefix weight preserves the conditional optimum. **SA05** rotates the flags one row along the batch dimension. It preserves the multiset of weights at each position, including the first. It tests whether the alignment matters. No transition crosses a window boundary. The stream contains raw bytes and has no explicit document segmentation. See the distinction between input and output roles in [Yuan et al.](https://arxiv.org/abs/2609.33405).

**MG1** and **MGN05** add $+\log 2$ and $-\log 2$ to the observed class for training only. With $u=\exp(\mathrm{offset})-1$, this gives

$$
\Phi=\ell+\log(1+u p_y)-\log(1+u), \qquad
\nabla_z\Phi=\frac{p-e_y}{1+u p_y}.
$$

This is a reciprocal, detached CE weight in gradient space with no batch normalization. It is also ordinary softmax with a target margin. There is no priority claim. The two signs test whether attenuating confident matches helps more than reinforcing them. A kernel could use the adjusted partition and omit a saved weight vector. The dense probe cannot establish such savings. At a population stationary point $\eta_v\propto p_v(1+u p_v)$. The score is generally improper. **INV2** is a separate fixed transformation of F2 predictions derived [here](residual-theory.md). Its result is a diagnostic, excluded from selection.

## Frozen development design

- Use the same first 9 MiB of training bytes and disjoint last 1 MiB of the existing 10 MiB TinyStories file. No subword or word counts enter this experiment. Use four new seeds 911, 967, 1009 and 1087. Use the same initialization and windows for every rule in a paired comparison.
- Form nonoverlapping windows of 128 targets, one input byte of overlap at each boundary. Use the first 73,664 complete windows so the 16-window batches can be divided into four equal parts. Assign windows to quarters by a fixed permutation with seed 410. The broad arm shuffles all windows once. The repeated arm takes one quarter per seed and independently shuffles it four times. Each has 4,604 updates and 9,428,992 labels. The repeated condition changes both repetition and which training targets the model sees. Fit the partition and $\rho$ on the selected training windows only. Validation rows are identical. Compare rules with CE within a schedule before comparing deltas across schedules.
- Use ByteLM-v1, BF16 autocast, fused AdamW, constant learning rate 0.001, decay 0.01, dense reference losses and no gradient clipping. Compare CE, M1, F2, CT05, PT05, ET05, CW05, RA05, SA05, MG1 and MGN05. Record 1,151, 2,302 and 4,604 updates. The primary endpoint is ordinary FP32 full-text CE at 4,604, separately for each schedule. No selection by intermediate minimum. Store head and tail counts, contributions, the post-transition subset, average predicted tail probability, top-1 accuracy, confidence and the event and identity components. Report all arms.
- CT05 should improve within-tail CE without paying back the gain elsewhere. PT05 and ET05 test the event change. Compare RA05 with both CE and SA05. A gain only on a subset or schedule remains exploratory. The validation corpus was already inspected. Any policy selected here needs fresh confirmation and independent performance checks.
