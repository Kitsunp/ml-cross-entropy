# MiLe in context

[Implementation and experiments](mile-research.md) · [Chunked reference](../cut_cross_entropy/mile.py) · [Triton weighting](../cut_cross_entropy/cce_mile.py)

The experiment limits how much of a group's total **weight** can concentrate on a few tokens. Whether that improves learning is an empirical question. The contribution here is the combination of a closed-form projection, valid-token grouping and CCE integration. The ingredients have precedents.

## Two distributions, two reductions

**Across vocabulary entries for one token.** Online softmax updates the maximum and exponential sum together. CCE combines that reduction with vocabulary tiles of the output projection, avoiding a persistent matrix of every token's logits. [Milakov and Gimelshein](https://arxiv.org/abs/1805.02867), [Wijmans et al.](https://arxiv.org/abs/2411.09009)

Predictive Shannon entropy in nats is $H=\operatorname{LSE}(z)-\sum_j p_jz_j$, with $p=\operatorname{softmax}(z)$. Volodichev et al. accumulate the same statistic over attention keys. A scalar implementation of the centered first moment also appears in lattice-compute. [FlashAttention with Statistics, §3.2](https://arxiv.org/html/2610.21483v1#S3.SS2), [OnlineSoftmaxEntropy source](https://docs.rs/lattice-compute/0.24.0/src/lattice_compute/metrics.rs.html#147-185)

Here the reference recenters the accumulated moment whenever the maximum changes. The fused weighting kernel consumes LSE and mean logits from CCE. These forms agree in real arithmetic. Large common offsets can erase differences in the latter subtraction. Centering alone also leaves a separate problem at large margins, where $p_y-1$ can round to zero. Training effects depend on the data and optimizer. [Barron et al.](https://arxiv.org/abs/2610.31642), [Sun and Wang](https://arxiv.org/abs/2612.21198)

**Across valid tokens in one group.** MiLe scores a token by $r_i=(1+H_i)^\gamma$ and detaches the score. The authors' trainer floors probabilities and averages reciprocal normalizers across ranks. This fork normalizes over local valid positions within each selected population. Exact reproduction of the distributed trainer would require matching these conventions. [Su et al., NAACL 2024](https://aclanthology.org/2024.findings-naacl.18/), [released trainer](https://github.com/suu990901/LLaMA-MiLe-Loss/blob/e4a2edb5467ccd1b6ec5fcbf6bb758549bb538b7/utils/trainer.py#L16-L49)

MEAP masks inputs while retaining autoregressive targets. A token can influence later predictions as context, so the grouping mask follows the **input** position through a target shift. Separate means preserve each group's total weight at its token count. They cannot remove downstream contextual effects. [Zhuang et al., revised 2026](https://arxiv.org/abs/2502.07490), [Yuan et al., 2026](https://arxiv.org/abs/2609.33405)

## Geometry of the constraint

Let $a_i=r_i/\bar r$ for a nonempty group of size $n$, $q_i=a_i/n$ and $u_i=1/n$. The inverse squared mass is a concentration diagnostic, also the exponential of order-two Rényi entropy. Interpreting it as independent observations or a guarantee on gradient variance would require additional assumptions. [Martino and Elvira](https://arxiv.org/abs/2602.22954), [Elvira, Martino and Robert](https://arxiv.org/abs/1809.04129)

$$
v=\frac{1}{n}\sum_i(a_i-1)^2=\chi^2(q\Vert u),
\qquad \frac{\mathrm{ESS}(a)}{n}=\frac{1}{n\sum_i q_i^2}=\frac{1}{1+v}.
$$

For a requested fraction $0<\rho<1$, the feasible weights lie in a Euclidean ball about the all-ones vector with squared radius $n(1/\rho-1)$, intersected with the nonnegative simplex of mass $n$. The closest point in the ball to $a$ lies on the segment from the center to $a$. That entire segment already satisfies the simplex constraints. This proves the projection on the intersection and gives the unique closest weights.

$$
w_i=1+\alpha(a_i-1),\qquad
\alpha=\min\left(1,\sqrt{\frac{1/\rho-1}{v}}\right).
$$

Uniform inputs stay uniform. Zero disables projection and one requests uniform weights. The Triton calculation uses $v=n\sum r_i^2/(\sum r_i)^2-1$ with a nonnegative clamp. Near uniformity, check the result against centered FP64 variance.

Related work uses a chi-square ball to maximize adversarial empirical risk, or a group ESS threshold to temper policy likelihood ratios by a power. Here the distance is Euclidean, the path is affine and the scores come from predictive entropy. [Duchi and Namkoong](https://www.jmlr.org/papers/volume20/17-750/17-750.pdf), [TETPO, 2026](https://arxiv.org/abs/2610.14440)

## When can the floor change anything?

For vocabulary size $V$ and $\gamma\ge0$, let $R=(1+\log V)^\gamma$. Since $1\le r_i\le R$, averaging $(r_i-1)(R-r_i)\ge0$ bounds the second moment. Minimizing the resulting ratio over the group mean gives

$$
\frac{\mathrm{ESS}(a)}{n}
=\frac{\bar r^2}{\overline{r^2}}
\ge\frac{\bar r^2}{(R+1)\bar r-R}
\ge\frac{4R}{(R+1)^2}.
$$

With 50,000 classes and $\gamma=1$, this bound is about **0.28768**. A floor of 0.25 is inert in exact arithmetic. A floor at or below $1/n$ is also inert. Log how often the floor actually binds. Equal averaging of microbatch means with unequal valid counts changes token mass and can invalidate a pooled interpretation.

## Falsifiable comparisons

- **Concentration versus signal.** Compare CE, unprojected MiLe, projected MiLe and power tempering matched for group ESS. Add TF-IDF weights to test a corpus-frequency signal independently of model entropy. Match data order, masking, optimizer and valid-token budget across seeds. Report unweighted validation CE by frequency bin, gradient norms and step time. A higher ESS alone cannot establish a quality gain. [Li, Larson and Leach, 2026](https://arxiv.org/abs/2609.11029)
- **Arithmetic versus training.** Sweep common logit offsets separately from target margins. Compare block sizes, both sides of 16,384 valid rows and highly imbalanced masks against a dense FP64 calculation with detached weights. Record absolute error in loss, target gradient, gradient row sum and group ESS. Recheck any numerical gain at equal wall time before recommending a training setting.
