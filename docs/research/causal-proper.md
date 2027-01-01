# Causal token weights and a proper entropy score

These four [registered rules](formulations.md#separate-extensions) belong to the dense byte-level development study. They leave the native CCE API, its defaults and the frozen [R2/F2 comparison](residual-theory.md) unchanged. Their algebra provides testable predictions. A claim about held-out quality, speed or peak memory requires separate measurements.

Let $p$ be the predicted distribution, $y$ the observed class, $\ell=-\log p_y$, $H=-\sum_j p_j\log p_j$ and $L=\log V$ for $V>1$. All four rules reduce to CE with one class.

| ID | Signal in training | What the comparison isolates |
|---|---|---|
| CA05 | Two previous target losses, detached | Shifting weight toward the first prediction after a rise in surprise |
| CR05 | The same losses, with the opposite sign | Direction of the shift at equal effective sample size on identical logits |
| CU1 | Predictive entropy, detached | The effect of keeping C1's raw scale |
| PC1 | Predictive entropy, fully differentiated | What the correction for a strictly proper score adds to CU1 |

## A transfer between two successive predictions

A token can be a poor prediction target while still affecting how the model interprets its successors. [Yuan et al.](https://arxiv.org/abs/2609.33405) study this distinction by corrupting tokens. [Helm et al.](https://aclanthology.org/2025.findings-naacl.79/) compare models with different amounts of visible context. Here we ask a narrower question using losses already computed by a single causal model.

Number the $m$ predictions in a complete window from 1. For CA05 use $\alpha=+1/2$ and for CR05 use $\alpha=-1/2$. Define

$$
s_i =
\begin{cases}
\ell_i/(\ell_i+L) & 1\le i\le m-2,\\
0 & \text{otherwise},
\end{cases}
\qquad
w_t=1+\alpha(s_{t-1}-s_{t-2}).
$$

Each eligible position transfers $\alpha s_i$ from its second successor to its first. For example, with $m=4$, $\ell_1=L$ and $\ell_2=3L$, the two signals are $1/2$ and $3/4$. The later losses never enter the weights.

| Target position | 1 | 2 | 3 | 4 | Sum |
|---|---:|---:|---:|---:|---:|
| CA05 | 1 | 1.25 | 1.125 | 0.625 | 4 |
| CR05 | 1 | 0.75 | 0.875 | 1.375 | 4 |

The differences telescope. The first weight is 1 and the final prediction settles the last transfer. Windows with fewer than three predictions retain unit weights. Every window has mass $m$ and $1/2\le w_t\le3/2$, so

$$
\frac{\mathrm{ESS}}{m}
=\frac{(\sum_t w_t)^2}{m\sum_t w_t^2}
=\frac{1}{1+\frac1m\sum_t(w_t-1)^2}
\ge 0.8.
$$

Changing the sign preserves this quantity on the same inputs. Separate training runs can diverge and yield different inputs. The two policies can also differ in gradient norm when large weights coincide with different errors.

For a fixed model, $w_t$ is known from the visible prefix. If $\eta_t$ is the next-token law given that prefix, the conditional mean of the detached logit update before averaging is $w_t(p_t-\eta_t)$. This vanishes at the true conditional distribution. It does not prove strict propriety of the displayed weighted loss. A noisy token can give extra weight to a harmful continuation. Compare both directions with CE and inspect the final position separately before attributing a change to surprise.

The [reference implementation](../../benchmark/mile_variants.py) draws window boundaries from the target width. [Evaluation](../../benchmark/mile_study.py) supplies the actual width of each window, including the final short one. Concatenating windows before differencing would leak the previous window's targets. The prototype assumes complete unmasked windows. A future fused implementation must track holes and document boundaries and preserve neighboring NLLs until every reader has finished. An in-place write to another block's input could race.

## Differentiating the entropy correction

[MiLe](https://aclanthology.org/2024.findings-naacl.18/) uses predictive uncertainty to adjust training emphasis. Our C1 uses a decreasing entropy multiplier $a=2-H/L$ and divides by its batch mean. CU1 keeps $a$ in $[1,2]$ and stops its gradient, giving $a(p-e_y)$ before averaging. This control separates the effect of scale from the correction below.

[Shao et al.](https://proceedings.mlr.press/v235/shao24c.html) study strictly proper rules including Brier and spherical scores in language generation. PC1 takes the tangent of the concave function $2H-H^2/(2L)$ of the predictive distribution. Evaluating that tangent at the target vector $e_y$ gives

$$
S(p,y)=(2-H/L)\ell + H^2/(2L).
$$

For any true distribution $\eta$, the expected excess loss follows by writing $\mathbb E_\eta[\ell]=H(\eta)+D_{\mathrm{KL}}(\eta\Vert p)$ and completing the square.

$$
\mathbb E_\eta[S(p,Y)-S(\eta,Y)]
=(2-H(p)/L)D_{\mathrm{KL}}(\eta\Vert p)
+\frac{(H(p)-H(\eta))^2}{2L}.
$$

The first coefficient is at least one and KL vanishes only at $p=\eta$. This proves strict propriety in the population. With finite data, parameter sharing and a fixed optimizer, improved calibration or held-out CE remains an empirical question.

Both entropy terms participate in autograd. Using $\nabla_z H=-p\odot(\log p+H)$, the derivative with respect to the logits $z$ is

$$
\nabla_z S=(2-H/L)(p-e_y)
+\frac{\ell-H}{L}\,p\odot(\log p+H).
$$

The second term can be large on surprising targets. A prospective tiled implementation could recover $\log p$ from logits and log-sum-exp and retain one entropy moment per row. NLL alone cannot supply this derivative. The present implementation uses dense FP32 log probabilities.

## Reading the diagnostics

The [study](../../benchmark/mile_study.py) reports ordinary unweighted CE for every arm. For detached weights it reports $\overline w^2/\overline{w^2}$ and $\sum_t w_t^2\|p_t-e_{y_t}\|^2/\sum_t\|p_t-e_{y_t}\|^2$. The first is invariant to scale. The second retains CU1's raw scale and is undefined if all CE gradients vanish. PC1 and the Brier controls have a distribution-wide correction, so ESS, the weighted gradient ratio and bin weights are null.

The [CPU checks](../../tests/test_mile_alternatives.py) independently transfer mass one event at a time, compare analytical gradients, verify the regret identity and exercise the short final window. The [registry](../../scripts/summarize_mile_study.py) pairs each arm with the same seed and checkpoint. When reusing a frozen CE trajectory, review the source difference before allowing a mixed-source comparison.
