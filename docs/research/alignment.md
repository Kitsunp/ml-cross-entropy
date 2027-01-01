# Does a different training gradient lower validation CE on the next step?

[Development formulas](formulations.md) · [Diagnostic](../../benchmark/mile_alignment.py) · [CPU controls](../../tests/test_mile_alignment.py)

**R2 and F2 produced lower next-step validation CE than a CE update on all eight training
batches at both late checkpoints.** At 3,520 steps their mean gradient cosines were actually
lower than CE's. Direction alone therefore misses a change that survives the optimizer and
reevaluation in this small experiment.

## What stays fixed

The diagnostic follows **one CE training trajectory** on the development text, Tiny Shakespeare,
with seed 17. It uses [ByteLM](../../benchmark/mile_text.py), the 90/10 byte split, training
window schedule, optimizer settings and batch shape of the [study](../../benchmark/mile_study.py).
It runs in FP32 on CPU. Its checkpoints can differ from the BF16 GPU runs. Keep these
measurements separate from the replication counts and the held-out comparisons of trained rules.

After updates 220, 880, 3,520 and 7,040 the model and optimizer are held fixed. The same eight
training batches and eight validation batches are used throughout. Each batch contains 16
windows of 128 predictions. Windows are sampled without replacement from complete blocks
within each split. Each split contributes 16,384 prediction positions. The training probes
can overlap data seen during training. Only the ordinary CE trajectory advances.

## Three measurements

For each training batch and rule $a$, let $g_a$ be its full parameter gradient and $u$ the
gradient of ordinary CE averaged over all eight validation batches. The
[loss reference](../../benchmark/mile_variants.py) detaches normalized token weights for
M05, M1, M16, E16, R2 and F2. PB2 differentiates the full probability-dependent score.

1. **Raw alignment** is $u^\top g_a$. Its cosine divides by the two gradient norms. A large
   gradient can raise the dot product even if the direction changes little.
2. **Predicted gain** is $-u^\top d_a$ for the hypothetical [AdamW](https://openreview.net/pdf?id=Bkg6RiCqY7)
   displacement. With $t$ completed updates, $m'=\beta_1 m+(1-\beta_1)g_a$ and
   $v'=\beta_2 v+(1-\beta_2)g_a^2$, the script computes

   $$
   d_a=-\eta\left(\lambda\theta+
   \frac{m'/(1-\beta_1^{t+1})}{\sqrt{v'/(1-\beta_2^{t+1})}+\epsilon}\right).
   $$

   Here $\eta=10^{-3}$, $\lambda=0.01$, $(\beta_1,\beta_2)=(0.9,0.999)$ and
   $\epsilon=10^{-8}$. The decay term cancels in a paired first-order difference.
   [LESS, §3.1](https://proceedings.mlr.press/v235/xia24c.html) also accounts for Adam in
   gradient comparisons. Here all parameters are included and each candidate changes the
   loss on identical examples.
3. **Observed gain** is $L_{\rm val}(\theta)-L_{\rm val}(\theta+d_a)$, computed by evaluating
   the displaced parameters with a functional call. This includes nonlinear effects and
   floating-point rounding. The tests compare a hypothetical step against an actual optimizer
   step on an independent small model and verify the original optimizer state is unchanged.

## One-step results

Each cell gives the **mean observed gain over a CE update**, in millionths of a nat per
byte, followed by the number of batches favoring that rule out of eight. Positive values
mean lower validation CE than taking the CE step. Every comparison uses the same starting
parameters, moments, training examples and validation subset.

| Rule | 220 | 880 | 3,520 | 7,040 |
|---|---:|---:|---:|---:|
| M05 | +263 (8) | −100 (2) | +357 (8) | +54 (6) |
| M1 | +463 (8) | −255 (2) | +589 (8) | +19 (5) |
| M16 | +1,171 (5) | −17,072 (0) | −4,922 (0) | −5,421 (0) |
| E16 | +1,499 (7) | −1,211 (2) | −172 (3) | −446 (0) |
| R2 | +439 (8) | +684 (7) | +870 (8) | +734 (8) |
| F2 | +744 (8) | +594 (6) | +1,084 (8) | +690 (8) |
| PB2 | −888 (0) | −786 (0) | −534 (0) | −309 (0) |

At 7,040 updates the starting validation subset CE was 1.668781 nats per byte. Below,
all columns use absolute means across probes, with gains in nats per byte.

| Rule | Gradient dot product | Cosine | Predicted gain | Observed gain |
|---|---:|---:|---:|---:|
| CE | 0.13067 | 0.2962 | 0.004277 | 0.001509 |
| M05 | 0.13483 | 0.2886 | 0.004419 | 0.001563 |
| M1 | 0.13582 | 0.2774 | 0.004452 | 0.001528 |
| M16 | 0.05901 | 0.0595 | 0.001646 | −0.003912 |
| E16 | 0.11799 | 0.2600 | 0.003814 | 0.001063 |
| R2 | 0.17975 | 0.3152 | 0.005874 | 0.002243 |
| F2 | 0.17985 | 0.3125 | 0.005868 | 0.002199 |
| PB2 | 0.11584 | 0.2947 | 0.003771 | 0.001200 |

At 3,520 steps CE, R2 and F2 had mean cosines of 0.377, 0.344 and 0.349. Both residual rules
had larger mean dot products and larger predicted gains. At 7,040 they also had higher
cosines. The direction, scale and optimizer state each matter for interpretation. The ESS
floor reduced the late M16 deficit, while E16 still trailed CE on average.

Relative gains can hide an absolute increase in loss. At step 220 the mean CE update
predicted a gain of 0.002254 but **raised** validation CE by 0.001849. At step 3,520 it
predicted a gain of 0.003605 and raised CE by 0.000515. This sign change motivates checking
the displaced parameters directly.

All probes share a validation subset and a single model history. The eight batches are
correlated comparisons. They cannot establish that a rule keeps its advantage after it
changes the optimizer history. A useful next check would branch from the same CE state for
several matched updates and evaluate fresh windows. A reversal would weaken the hypothesis
that immediate improvement persists along a different trajectory.

## Reproduction

Run from the checkout with the original [development text](https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt).
The tables used PyTorch 2.14.0+cu132 on CPU with two threads. The script checks the corpus
digest. The output contains split-relative byte offsets, CE and
per-batch measurements for every checkpoint. It saves no model or optimizer tensors.

~~~sh
PYTHONPATH=. python3 benchmark/mile_alignment.py input.txt --out alignment.json
PYTHONPATH=. python3 -m pytest -q tests/test_mile_alignment.py
~~~

Keep this diagnostic JSON outside the directory of independent training trials.
