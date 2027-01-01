# A prediction, from input to gradient

Follow the **green position**. The model sees a mask in place of token 43. Its job is still to predict the next token, **7**.

[![Six input tokens, five targets, two populations and a tiled classifier](../assets/training_architecture.svg)](../assets/training_architecture.svg)

1. **Mask the input.** The original sequence supplies the labels. With `shift=1`, six tokens give five predictions.
2. **Compute the loss.** CCE processes the vocabulary in tiles and saves row statistics. Backward recomputes the scores, so the full matrix never needs to stay in memory.
3. **Scale the gradient.** MiLe divides each weight by its group mean. The only masked row gets `5 / 5 = 1`. The other four weights sum to four. This changes the mean loss from 2 to 1.9 on the same predictions.

Masking and MiLe are optional. Plain CCE takes hidden states, a classifier and labels.

## Explore a component

| During training | Diagram | Guide |
|---|---|---|
| Select inputs | [MEAP](../assets/meap_kernel.svg) | [Mask positions](meap.md) |
| Generate embeddings | [Leviathan base](../assets/leviathan_kernel.svg) · [Memory](../assets/leviathan_execution.svg) · [Backward](../assets/leviathan_backward.svg) | [From ID to vector](leviathan-triton.md) · [Measured checkpoints](research/leviathan-kernel.md) |
| Project the vocabulary | [CCE](../assets/cce_kernel.svg) | [Tiled reductions](cce-blackwell-update-2.md) |
| Weight token losses | [MiLe](../assets/mile_kernel.svg) · [F2 and R2](../assets/mile_residual.svg) | [Group means](mile.md) · [Long runs](research/long-runs.md) |
| Regularize the classifier | [μ-loss](../assets/mu_loss_kernel.svg) | [Mean and gradient](mu_loss.md) |

<details>
<summary>Other operators and evaluation</summary>

| Task | Diagram | Guide |
|---|---|---|
| Predict several targets | [Patches](../assets/patch_kernel.svg) | [Patch training](patch-training.md) |
| Mix vocabulary and copy probabilities | [Copy-Paste](../assets/copy_paste_kernel.svg) | [Mixture loss](copy_paste.md) |
| Reuse the seed | [Leviathan and JTok](../assets/leviathan_jtok_kernel.svg) | [Routing](leviathan-jtok.md) |
| Normalize states | [PolyNorm and SiameseNorm](../assets/normalization_kernels.svg) | [Powers](polynorm-cute.md) · [Streams](siamesenorm.md) |
| Rotate shared keys | [REPO-GRAPE](../assets/repo_grape_kernel.svg) | [Positions](repo-grape-triton.md) |
| Evaluate predictions | [Top-k and perplexity](../assets/metrics_kernel.svg) | [Metrics](metrics.md) |

</details>

[API](../README.md) · [Training notices](training-notices.md) · [Research and measurements](research/long-runs.md) · [Diagram history](history/README.md)
