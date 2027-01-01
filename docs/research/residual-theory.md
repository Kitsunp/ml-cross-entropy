# F2 and R2 under a calibration check

[Experiment register](formulations.md) · [Reference scores](../../benchmark/mile_variants.py) · [Operator interactions](../loss-operators-audit.md)

**Keep CE as the default for probability estimation.** F2 and R2 put more
weight on observed targets assigned low probability. Both can soften a
correctly calibrated prediction. Their utility is an empirical question.
**Novelty is unestablished.** The unnormalized F2 gradient has an exact
Poly-1 precedent.

## The update actually applied

Let $p=\operatorname{softmax}(z)$, $q=p_y$, $\ell=-\log q$ and
$H=-\sum_j p_j\log p_j$. For $V>1$ use $b=2$ in F2 and
$b=2(1-H/\log V)$ in R2. The latter factor measures confidence relative
to a uniform vocabulary. The same normalized entropy complement appears
in pseudo-label weighting. Here it gates a target residual.
[Iscen et al., Eq. 11](https://arxiv.org/pdf/1904.04717#page=4)

For a group of $n$ valid examples inside a batch of $N$ valid examples,

$$
a_i=1+b_i(1-q_i),\qquad w_i=a_i/\bar a_G,\qquad
\nabla_{z_i} L=\frac{\operatorname{stopgrad}(w_i)}{N}(p_i-e_{y_i}).
$$

F2 only needs the target NLL to obtain $1-q$ via `-expm1(-NLL)`. R2
also needs the entropy statistic. Since $1\le a\le3$, the weight ratio
is at most three, and $\mathrm{ESS}/n\ge3/4$. Indeed
$a^2\le4a-3$ implies $\bar a^2/\overline{a^2}\ge\bar a^2/(4\bar a-3)$,
minimized at $\bar a=1.5$. A lower floor cannot change either rule.
Singleton groups recover CE. With uniform predictions R2 gives unit raw
scores even on a surprising target.

## Which loss is this?

Holding $b$ fixed, $d(1-q)/d\ell=q$. Thus the unnormalized update equals
the gradient of

$$
\Phi_b=(1+b)\ell-b(1-q).
$$

- **Poly-1.** F2 gives $3[\ell-\tfrac23(1-q)]$. The group mean divides
  its gradient by a common detached scalar. The logged weighted CE and
  $\Phi_b$ differ in value. With R2, differentiating $b$ would add
  $(\ell-1+q)\nabla b$. The implementation omits that term. In multiclass
  prediction, redistributing non-target mass can change $H$ while holding
  $q$ fixed, so the raw R2 update generally has no scalar potential.
  [Leng et al., Eq. 7](https://arxiv.org/pdf/2204.12511#page=6)
- **Generalized CE.** $(1-q^s)/s$ multiplies the CE gradient by $q^s$.
  F2 subtracts twice the $s=1$ loss from triple CE. It amplifies hard
  labels relative to easy ones, including erroneous labels.
  [Zhang and Sabuncu, §3.2](https://arxiv.org/pdf/1805.07836#page=4)
- **Focal loss.** Differentiating $(1-q)^\gamma\ell$ gives multiplier
  $(1-q)^\gamma+\gamma q(1-q)^{\gamma-1}\ell$. F2 retains a unit
  baseline and freezes the modulation. Normalization across examples
  also has precedent across image pixels.
  [Lin et al., §3.2](https://arxiv.org/pdf/1708.02002#page=3), [AdaptIS, Appendix A](https://arxiv.org/pdf/1909.07829#page=9)

## A bias that ESS cannot diagnose

At a fixed context let $\eta$ be the true label distribution. First
consider raw gradients or a common label-independent normalizer. At
$p=\eta$, with $S_2=\sum_j p_j^2$ and Gini impurity $G=1-S_2$,

$$
\mathbb E_y[a_y(p-e_y)]
= b\,p\odot(p-S_2\mathbf1)
=-\tfrac b2\nabla_z G .
$$

Gradient descent therefore favors greater impurity at this point whenever
$b>0$ and probabilities differ on their support. Setting the expected
update to zero gives
$\eta_j\propto p_j/[1+b(1-p_j)]$. This preserves the ordering but sharpens
the inferred posterior. For a true binary probability of 0.9 the equation
has solutions near 0.82195 for F2 and 0.85583 for R2. This distinction
between ranking and probability recovery also arises for focal loss.
[Charoenphakdee et al., §4](https://arxiv.org/pdf/2011.09172#page=4)

**Finite groups matter.** Holding the other scores fixed with sum $A$,
the effective multiplier is $n a_y/(A+a_y)$. It depends on the target,
and later autoregressive contexts can depend on that target too. The
idealized inverse above is unsuitable as an automatic calibration fix.

## A control for the mechanism

**PB2** uses the fully differentiated loss $\ell-B/3$ with multiclass
[Brier score](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf#page=5)
$B=\|p-e_y\|_2^2=2(1-q)-G$. Thus $3L=\Phi_2+G$. The extra Gini term
cancels the raw F2 bias at calibration. The conditional excess risk is
$D_{\rm KL}(\eta\|p)-\|p-\eta\|_2^2/3\ge D_{\rm KL}(\eta\|p)/3$,
since $(x\log x)''=1/x\ge1$ on $(0,1]$. This makes PB2 strictly proper.
It requires $S_2$ and its derivative. Do not normalize it by mean target
weight. This derivation establishes no training advantage.

Avoid F2 and R2 when calibrated probabilities are required without a
separate check, labels are unreliable, or gains appear only on reused
development data. Compare clean CE, Brier score and reliability by frequency
on untouched text with paired seeds. Require R2 to justify its extra moment
against F2 under the same token and compute budgets.
