<!-- Generated from research.json by scripts/render_history.py. -->
# Engineering and loss research

**39 local revisions** follow the [upstream snapshot](README.md) at `d8905f3`. The last indexed revision is `bccba27`. These hashes belong to the included local repository. Use `git show <hash>` to read a change. The commit publishing this index belongs to the next snapshot.

![Local research commits by topic](../../assets/history/research.svg)

Use [the experiment register](../research/formulations.md) before proposing a new run. The linked diagrams show the latest behavior in this checkout.

## Tiled loss and memory

The vocabulary tiles still feed compact row statistics. The changes concern reduction order, the layout of valid rows, the final cast and gradients entering from other objectives.

**Current implementation** · [Cut cross-entropy](../cce-blackwell-update-2.md) ([SVG](../../assets/cce_kernel.svg)) · [μ-loss](../mu_loss.md) ([SVG](../../assets/mu_loss_kernel.svg)) · [Copy-Paste](../copy_paste.md) ([SVG](../../assets/copy_paste_kernel.svg))

| Position | Local commit | Change |
|---:|---|---|
| 146 | `158c194` | Synchronize tile stores before releasing the forward reduction lock. |
| 150 | `73a6965` | Preserve independent partition gradients, unequal shards, mixed copy targets and pooled evaluation. |
| 160 | `273d7db` | Use flat valid offsets and discard group descriptors once the weights are available. |
| 167 | `fbce1e8` | Reuse private FP16 storage after rounding a scaled gradient to BF16. |
| 168 | `4db63bb` | Unscale CE before adding the classifier penalty. Widen cast offsets for large heads. |
| 169 | `fe95a80` | Accept transposed and expanded gradients for both the loss and log partition. |

## Weights and calibration

The entropy path, target residuals and their controls are separate policies. Changes to a research script leave the default loss unchanged.

**Current implementation** · [MiLe](../mile.md) ([SVG](../../assets/mile_kernel.svg)) · [Residual scoring](../mile-research.md) ([SVG](../../assets/mile_residual.svg))

| Position | Local commit | Change |
|---:|---|---|
| 147 | `d25b0cf` | Stabilize entropy and patch reductions. Add a per-group effective sample size floor. |
| 152 | `5402520` | Freeze the native byte confirmation and give each hypothesis an identifier. |
| 153 | `c514ca7` | Fuse F2 and R2 as optional rules. Correct gradients of strided labels under compilation. |
| 157 | `9d297b8` | Implement causal mass transfers and a differentiated entropy score for the dense study. |
| 166 | `ea66794` | Preserve the scale derivative in four exploratory policies and reserve calibration data. |
| 175 | `0557322` | Separate predicting the frequency group from identifying a target inside it. |
| 179 | `980e7cc` | Check reciprocal loss weights, target margins and the partition report. |
| 182 | `a57a48d` | Add controls that depend on training-only transition counts or position. |

## Training evidence

Seeds, sampling plans and independently fitted temperatures identify which comparisons are valid. Evaluation always uses ordinary held-out cross-entropy.

**Current implementation** · [Language-model metrics](../metrics.md) ([SVG](../../assets/metrics_kernel.svg)) · [Residual scoring](../mile-research.md) ([SVG](../../assets/mile_residual.svg))

| Position | Local commit | Change |
|---:|---|---|
| 148 | `190ce16` | Check large counts and compare byte-level training with paired seeds. |
| 155 | `b9cd36d` | Validate earlier runs and match performance by implementation, shape and seed. |
| 156 | `d66c8ea` | Compare one-step AdamW directions and register additional controls. |
| 158 | `6f3c6e5` | Pin a training-only BPE vocabulary and sample disjoint target windows. |
| 173 | `20acdfb` | Audit matched calibration segments, source hashes and held-out suffixes. |
| 174 | `ef505ea` | Reconstruct the contribution of each token frequency band and audit subword experiments. |
| 177 | `5cc0568` | Freeze the comparison between one pass and four passes with fewer distinct targets. |
| 181 | `408ddb3` | Publish the initial 246 byte runs, separating development, confirmation and calibration. |

## Leviathan

The backbone gets a generated vector for each ID. A square checkpoint exposed an ambiguous transpose. A separate probe isolates the derivative at an exact zero.

**Current implementation** · [Leviathan](../leviathan-triton.md) ([SVG](../../assets/leviathan_kernel.svg)) · [LEV checkpoints](../leviathan-triton.md) ([SVG](../../assets/leviathan_execution.svg)) · [Token and head axes](../leviathan-triton.md) ([SVG](../../assets/leviathan_backward.svg))

| Position | Local commit | Change |
|---:|---|---|
| 154 | `a861879` | Keep token-first product modes when the token and head counts are equal. |
| 161 | `33ec425` | Move the mode flag off the GPU and stop allocating unused output gradients. |
| 165 | `16cd117` | Compare zero-aware products with the signed-epsilon convention. |
| 171 | `f1052dc` | Time complete Transformer steps and quantify numerical drift through AdamW. |
| 172 | `ff44c36` | Isolate a zero-aware Triton derivative on already materialized coordinate factors. |
| 183 | `8b99f52` | Exercise compiled operators on changing masks and record graph launches. |

## JTok and model integration

The continuous operators use direct spline coefficients. Their tests now exercise the spline branch, identity paths and incoming gradient layouts.

**Current implementation** · [JTok and JTok-M](../leviathan-jtok.md) ([SVG](../../assets/leviathan_jtok_kernel.svg)) · [REPO-GRAPE](../repo-grape-triton.md) ([SVG](../../assets/repo_grape_kernel.svg)) · [PolyNorm](../polynorm-cute.md) ([SVG](../../assets/normalization_kernels.svg))

| Position | Local commit | Change |
|---:|---|---|
| 162 | `743fb33` | Preserve implicit positions and read noncontiguous REPO-GRAPE cotangents. |
| 163 | `55e5f1a` | Activate the JTok spline in benchmarks while retaining a historical control. |
| 164 | `89d6e4e` | Preserve modern NeoLLM dispatch. Exercise five pinned adapters and extreme PolyNorm inputs. |
| 170 | `20f7549` | Exclude masked routes from product and router derivatives. Keep the residual gradient intact. |
| 176 | `1c08aeb` | Read the actual incoming strides in narrow, wide and normalization kernels. |
| 178 | `7fa653b` | Describe spline coefficients, the masked residual and the cost of projecting invalid rows. |

## Architecture and sources

The figures use small examples. The operator audits and experiment register keep the assumptions and longer derivations beside the code.

**Current implementation** · [Training architecture](../architecture.md) ([SVG](../../assets/training_architecture.svg)) · [CCE compiler boundary](../torch-compile.md) ([SVG](../../assets/cce_kernel.svg))

| Position | Local commit | Change |
|---:|---|---|
| 149 | `f02c625` | Trace one prediction through training and map 145 upstream commits. |
| 151 | `d0d443e` | Trace token 27 through Leviathan and compare the operators with their source papers. |
| 159 | `8eb77ce` | Explain active departures from the published objectives at training startup. |
| 180 | `db71c54` | Read the cells in two worked examples and compare them with computed gradients. |
| 184 | `bccba27` | Report the calibration reversal and compare generator memory with full training steps. |

## Next snapshot

Append the next contiguous range to [research.json](research.json), grouped by what changed. Update the tip, run `python scripts/render_history.py --verify-git` and inspect the diagram. Preserve the upstream snapshot when indexing local work.
