# Can one saved normalizer encode a token weight?

The [partition study](../../benchmark/mile_partition.py#L87-L125) trains **MG1** and **MGN05** as dense, unnormalized scores. **INV2** is an evaluation diagnostic for F2. **FT23** below is an algebraic proposal with CPU tests only. All four use the [register's notation](formulations.md). Let $p=\operatorname{softmax}(z)$, $q=p_y$, $\ell=-\log q$ and $L=\operatorname{LSE}(z)$ for one valid target.

## The two margin controls

Use $b=1$ for MG1 and $b=-1/2$ for MGN05. With $c=1+b$ and $\delta=\log c$, these shift the training target logit by $+\log 2$ and $-\log 2$, respectively.

$$
D=\operatorname{LSE}(z+\delta e_y)=L+\log(1+bq),
\qquad S_b=D-z_y-\delta=\ell+\log(1+bq)-\delta .
$$

For $a(q)=1/(1+bq)$, the **fully differentiated** score gives $\nabla_z S_b=a(q)(p-e_y)$. The surrogate $\operatorname{stopgrad}(a(q))\,\ell$ has the same gradient but a different value. This is additive-margin softmax with the opposite sign convention to [Liu et al., Eq. 1](https://arxiv.org/pdf/2003.12060#page=4). [Huo et al., Tables 3–5](https://www.isca-archive.org/interspeech_2020/huo20_interspeech.pdf#page=4) found worse perplexity for related geometric margins in language modeling even when word error rate held steady.

**Possible tiled backward.** Save $D$ and recompute $u_j=\exp(z_j-D)$ on each vocabulary tile. Use $u_j$ off target and $c u_y-1$ on target. This would remove one saved FP32 weight per compact row relative to [the residual path](../../cut_cross_entropy/cce.py#L273-L327). The [CCE algorithm](https://arxiv.org/pdf/2411.09009#page=4) already retains a row normalizer. The resulting four-byte difference says nothing about peak memory or speed. Preserve the original LSE path when it is returned or differentiated. In a separate mean-normalized variant, divide the completed gradient by the detached group mean before [tile filtering](../../cut_cross_entropy/cce_backward.py#L621-L641).

## What probability is learned?

For a raw update $a(p_y)(p-e_y)$ and true law $\eta$, zero expected gradient requires $\eta_j\propto p_j/a(p_j)$. Therefore the margin and raw F2 stationary links are

$$
T_b(p)_j=\frac{p_j(1+bp_j)}{1+b\sum_i p_i^2},
\qquad
T_{F2}(p)_j=\frac{p_j/(3-2p_j)}{\sum_i p_i/(3-2p_i)}.
$$

For full-support labels the shifted CE risk is strictly convex in centered logits and differs from CE by a bounded amount. Its unique minimum gives a bijection between $p$ and $T_b(p)$. Reporting $T_b(p)$ would give a [strictly proper composite score](https://papers.nips.cc/paper/4248-composite-multiclass-losses.pdf#page=2) with unchanged training and an extra evaluation moment. Reporting $p$ generally changes calibration. For three or more classes a strictly proper score depending only on the observed class and its probability must reduce to scaled log loss plus outcome constants. [Dawid, Lauritzen and Parry, Eq. 6](https://arxiv.org/pdf/1104.2224#page=6)

INV2 evaluates $-\log T_{F2}(p)_y$ without fitting a coefficient. The [actual F2 update](residual-theory.md) divides by a sampled group mean. A one-row group cancels its weight entirely. Even at the MG1 raw optimum $p=(4/5,1/5)$ for $\eta=(6/7,1/7)$, normalizing two independent rows gives expected mean first-logit gradient $-8/245$. Keep ordinary CE primary. INV2 tests a proposed explanation of the gap.

## The F2 collision and FT23

Saving $D_a=L-\log a(q)$ gives the target lane $s=\exp(z_y-D_a)=q\,a(q)$. It needs $s-a(q)$. For F2, $a(q)=3-2q$. Both $q=0.6$ and $0.9$ give $s=1.08$, yet their target gradients are $-0.72$ and $-0.12$. Swapping these rows preserves the group mean. Recovering the exact derivative from $s$ and that mean alone is impossible.

**FT23** replaces $q(3-2q)$ above $t=2/3$ by its tangent. Define the raw weight and its reconstruction by

$$
a(q)=\begin{cases}
3-2q & q\le t \\
1/3+8/(9q) & q>t
\end{cases}
\qquad
A(s)=\begin{cases}
(3+\sqrt{9-8s})/2 & s\le10/9 \\
s/[3(s-8/9)] & s>10/9 .
\end{cases}
$$

Now $ds/dq\ge1/3$ and $A(s)=a(q)$. The proposed gradient is $a(q)(p-e_y)$ without group normalization. Its scalar potential is $R(q)=-\log(q)/3+(8/9)(1/q-1)$ above $t$ and $R(t)+3\log(t/q)-2(t-q)$ below. Differentiation gives $-qR'(q)=a(q)$. FT23 changes high-confidence gradients and remains improper in $p$.

**Numerical limits.** At $s=10/9$ the target derivative $s-A(s)$ has slope 7 with respect to $s$. Errors in a stored absolute normalizer are amplified there. The CPU test fixes $q=2/3$ and shifts every logit by 65,536. Rounding $D_a$ to FP32 moves the absolute gradient error from below $2\times10^{-6}$ to above $10^{-4}$. Near $q=1$ subtraction can erase small residuals. Guard the square root and denominator even on inactive branches of a vectorized selection.

Run the [identity tests](../../tests/test_margin_identities.py) alongside the [dense score checks](../../tests/test_mile_partition.py) from the repository root.

~~~sh
CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=. \
  python3 -m pytest -q tests/test_margin_identities.py tests/test_mile_partition.py
~~~
