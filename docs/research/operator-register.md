# Operator experiments and their controls

[Earlier measured alternatives](prior-experiments.md) · [MiLe formulas](formulations.md) · [Model sources](../model-operators-audit.md)

Each ID identifies an equation or an experimental intervention. A change of implementation that preserves the equation is a separate control. The labels below are research IDs, not additional API flags.

## Products in Leviathan

Write $\phi_i$ for a coordinate response, $Z=\#\{i:\phi_i=0\}$, $Q=\prod_{\phi_i\ne0}\phi_i$ and $g$ for the derivative received by a mode. Use an empty product of one. The spline before this step is normalized and uses the coefficient $1+\Delta$.

| ID | Forward and backward | Status |
|---|---|---|
| LP0 | Sign parity times $\exp\sum_i\log(\lvert\phi_i\rvert+10^{-9})$. The backward multiplies by $\operatorname{sign}(\phi_i)/(\lvert\phi_i\rvert+10^{-9})$ and picks zero at zero. | [Current convention and observed crossing](leviathan-kernel.md). Existing checkpoints retain it. |
| LP1 | Represent $Q$ by a signed mantissa and integer power of two. Keep the zero count saturated at two. | Research reference with separate storage or recomputation. |
| LP2 | Retain a sum of logs over nonzeros and parity, together with the saturated count. Recover the nonzero partial via $\exp(\log\lvert Q\rvert-\log\lvert\phi_i\rvert)$ with the excluded factor's sign removed. | Research reference. Excluding a large term by subtraction can lose precision. |
| Direct | Multiply each list of remaining factors, or use prefix and suffix products. | Independent ordinary-product control. A rounded $M/\phi_i$ cannot recover a representable derivative when $M$ underflows. |

LP1 and LP2 compute $M=Q$ if $Z=0$, otherwise zero. For $Z=0$ the partial is $gQ/\phi_i$. At exactly one zero only the zero coordinate receives $gQ$. With two or more zeros every partial vanishes. Skip division by zero even in a masked expression. This is the derivative of the product in [Leviathan Eq. 1](https://arxiv.org/html/2601.22040v3#S3.SS1). The two algorithms differ in rounding and storage. Compare across signs, magnitudes, simple zeros, repeated zeros and FP64 reference products before attempting a native path.

## Initialization and gradients

| ID | Intervention | What it isolates |
|---|---|---|
| JTok legacy | $C=0.15\xi$ for direct spline coefficients, $\xi\sim\mathcal N(0,1)$. Historical integration sums auxiliary terms. | Reproduce an old timing fixture, including cases where the residual bypasses a dead spline. |
| JTok shift | $C=1+0.15\xi$ with the same draws. | Isolate the missing unit offset. CPU control only. |
| JTok signal | $C=1+0.1\xi$. The integration uses the mean auxiliary loss over layers. The standalone probe already did so. | Ensure nonzero derivatives reach the spline and projection. Initialization, aggregation and public model weights are separate issues. |
| JTok ablation | Set the spline output projection to zero after the original forward. Hold the residual projection and all other inputs fixed. | Count changed BF16 outputs. A nonzero gradient alone can be arbitrarily small. |
| LEV axes | Supply an identity incoming derivative, compare $dW$ with the transposed token-first modes. | Distinguish two layouts even when their sizes agree. |
| LEV metadata | Retain the route flag on the host. Omit materialized zero gradients for checkpoint outputs. | Measure retained and peak bytes separately. Include the shared-seed-only consumer. |
| PolyNorm scaled | Normalize an extreme row before raising it to powers, with the corresponding rescaling of epsilon. | [Reference probe](../../benchmark/polynorm_extremes.py) for large finite inputs. Extra training storage and operations preclude automatic replacement. |

The [operator audit](../model-operators-audit.md) distinguishes the learned table in the JTok paper from the continuous implementation. The public [NeoLLM initialization](https://huggingface.co/KitsuVp/NeoLLM/blob/64d51e3150bcdf298746d956afe03893583654ef/modeling_neollm.py#L9926-L9956) also puts coefficients near one, with different projection scales. The diagnostic fixtures do not reproduce that entire model.
