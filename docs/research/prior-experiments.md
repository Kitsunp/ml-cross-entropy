# Earlier experiments and decisions

[Formula register](formulations.md) · [Commit history](../history/README.md) · [Operator diagrams](../architecture.md)

Use the linked measurements before scheduling another run. **Default** refers to the selected
component on eligible inputs. **Opt-in** means the caller chooses it. **Rejected** records a
decision about the tested implementation. **Control** identifies a comparison or regression
test. A latency comparison cannot settle a question about held-out loss.

## Losses, reporting and integration

| Study | Decision and evidence | What would justify a new run? |
|---|---|---|
| [Original A100 comparison](../../README.md#training-and-reproducing-the-benchmark-results) · [Blackwell update](../cce-blackwell-update-2.md) | **Controls.** Dense, compiled and tiled CE have different memory costs. The later measurements also vary shape, precision and gradient policy. | Match hardware, imported revision, valid rows, dtype and forward/backward scope before comparing. |
| [Reduction alternatives](../cce-modernization.md#alternatives-evaluated) · [dispatch audit](../cce-operator-audit.md) | **Default** selects locks or staged reduction. **Rejected** universal split-V, independent atomic LSE updates and persistent full-row scheduling. The [side branch](../history/README.md#split-v) had a separate policy. | Revisit a specific shape or a changed merge algorithm. Include moments, workspace and backward error. |
| [Compiled CCE](../torch-compile.md) · [Torch 2.14 integration](../torch-2.14-cuda-integration.md) | **Rejected** the external memory pool after Graph Trees storage failures. The [two A/B records](../../benchmark/results/torch214_cuda_integration/) predate removal. Annotations are **opt-in**. | Test a changed allocator or compiler against the original capture regression before timing it. Separate first compilation from replay. |
| [MiLe and ESS](../mile-research.md) · [four measurement files](../../benchmark-results/mile-rtx5070ti/) · [teacher control](../mile-ess-toy.md) | **Opt-in.** The synthetic classifier deliberately activates the constraint. The 24 short text runs are development evidence. Timings include longer Transformer blocks and the cost of computing ESS. | Reuse recorded seeds and steps. Change the held-out corpus, seed set or hypothesis. Check actual activation before attributing a change to projection. |
| [MEAP sampler and embedding](../meap.md) · [masked gradients](../leviathan-triton.md#meap-isolation-and-backward-numerics) | **Opt-in.** Exact counts, marginal frequencies, neighboring pairs and masked-row gradients have controls. **Rejected** simpler permutations after observing bias. | A new sampler needs distribution checks. A new embedding path needs tests for discarded nonfinite rows and shared-seed gradients. |
| [μ, z-loss and router balance](../loss-operators-audit.md#separate-penalties) | **Opt-in.** These penalties act on different quantities. A combined CE versus MiLe + μ timing cannot isolate either contribution. | Vary one coefficient at a time. Measure ordinary CE separately and include the all-ignored case for z-loss. |
| [Patch curriculum](../patch-training.md) · [training benchmark](../../benchmark/patch_training_e2e.py) | **Opt-in.** The 4,000-step transition and matched raw-token comparisons establish feasibility. The physical operation counts cover one small geometry. | Compare token CE after the transition with equal input budgets, a single-slot control and a declared optimizer reset policy. |
| [Top-k](../patch-training.md#ordinary-token-top-135-diagnostics) · [metric reduction](../metrics.md) | **Opt-in.** The 100-update, 100-validation-batch comparison retained late selection. **Rejected** moving ranking before widening. Validation used disjoint training-source rows. | Reopen for a new selection algorithm or dispatch path. Check ties, nonfinite rows and pooled token counts before measuring overhead. |
| [Copy-Paste](../copy_paste.md) · [sparse oracle](../../tests/test_copy_paste_sparse.py) · [composition](../../tests/test_copy_paste_cce.py) · [metrics](../../tests/test_copy_paste_metrics.py) | **Opt-in.** Existing controls cover duplicates, masked rows, compact execution and gradients. The [self-ranking regression](../../tests/test_copy_paste_contracts.py) concerns hit counts. | Test a changed pointer or mixture against the oracle. For learning, separate target availability, responsibility and effective gate. [Open controls](../loss-operators-audit.md#pending-controls) |
| [Hugging Face adapters](../../cut_cross_entropy/transformers/patch.py) · [evaluation](../../cut_cross_entropy/evaluation.py) · [contract tests](../../tests/test_transformers_loss_contract.py) | **Controls.** Shifted CE, gradients, ignored labels and corpus perplexity under repartitioning are covered at the helper boundary. The [model audit](../model-operators-audit.md) lists five adapters. | A model-class or Transformers version change warrants end-to-end tests with labels, generation without labels, softcaps where applicable and the trainer's item count. |

## Leviathan and token modulation

The [September archive](../../benchmark-results/remote-leviathan-20260910/) contains three
split-N records. The [October archive](../../benchmark-results/leviathan-compact-20261006/)
contains three compact-producer comparisons and four derivative studies in each of JTok and
JTok-M. These short studies used ten training steps and ten validation batches. Neither mode
met its respective 4.5 or 4.2 steps/s target in those comparisons. The Leviathan-only control
has no JTok target. Some comparisons reuse controls, so their gains cannot be added.

| Study | Decision and evidence | What would justify a new run? |
|---|---|---|
| [Leviathan dispatch](../leviathan-triton.md) · [history](../history/README.md#leviathan-dispatch) | **Default** selects the dot path on validated SM120+ geometry. **Rejected** default BF16 premultiplication after larger gradient errors and no full-step gain. | Compare scalar, dot and dense controls for a new geometry. Retain error checks for every trainable gradient. |
| [JTok execution studies](../leviathan-jtok.md) · [decision history](../history/README.md#jtok-experiments) | **Retained** shared seeds, cached modes, wide-row backward and selected geometry tuning. **Rejected** the slower projection, metadata and grouped-route variants listed in the study. | Confirm the actual evaluator and fallback count. The 150-step JTok-M records changed the route path as well as its launch policy. Inference has a separate comparison. |
| [Split-N](../REMOTE_10X10_RESULTS_20260910.md) · [invalid runs](../REMOTE_VALIDATION_FAILURES.md) | **Opt-in.** Four partitions reduced work in the investigated kernel. A run without the fallback guard was discarded. | Test a new partition count or reduction. Include partial buffers, final reduction and the complete optimizer step. |
| [Compact Leviathan](../LEVIATHAN_COMPACT_ANALYSIS_20261006.md) | **Opt-in.** The short pairs changed the producer. Their results cannot isolate compact JTok derivatives. | Use longer paired runs or a changed spline grid with a verified support bound. |
| [Sparse coefficient updates](../JTOK_SPARSE_VJP_ANALYSIS_20261006.md) | **Diagnostic only.** Exact-zero suppression gave small whole-step changes while the JTok-M backward regressed. | Change contention or geometry and measure both modes. Keep the compact spline derivative disabled. |
| [Projection reduction](../JTOK_PROJECTION_REDUCTION_HYPOTHESIS.md) · [compact spline derivative](../JTOK_COMPACT_SPLINE_VJP.md) | **Opt-in.** The projection study used compact Leviathan. The next study added compact spline gradients to that configuration. | Isolate the interactions with a factorial comparison or test long-run stability. Preserve grid and workspace checks. |
| [Route factorization](../JTOK_ROUTE_VJP_FACTORIZATION_HYPOTHESIS.md) | **Opt-in.** Producer time fell. Whole-step JTok was nearly unchanged and the JTok-M gain was small. | Measure independent paired blocks and use the recorded cancellation test for zero and tiny route probabilities. |

## Other model operators

| Study | Decision and evidence | What would justify a new run? |
|---|---|---|
| [PolyNorm](../polynorm-cute.md) | **Opt-in** CuTe dependency with a geometry-dependent fallback. The [CuTe MLP branch](../history/README.md#cute-mlp-wip) stayed separate. | Verify actual dispatch, dropout replay and a scaled high-magnitude oracle when changing the fused boundary. |
| [SiameseNorm](../siamesenorm.md) | **Default** Torch. Consumer fusion, two-warp CuTe rows and the 16-warp Triton trial did not establish a reliable full-step gain. | Revisit a changed consumer or width with matched stream updates and independent timing blocks. |
| [REPO-GRAPE](../repo-grape-triton.md) | **Opt-in.** Training and inference have separate timing and stability evidence. The study rejected regrouping that changed rounding. | Test new slot counts, packed boundaries or momentum against independent segments and their gradients. |

For an unresolved interaction between a model operator and MiLe, use the
[paired four-condition comparison](../model-operators-audit.md#what-changes-for-ce-and-mile).
Keep the same initialization, sample order, masks and token budget within each seed.
