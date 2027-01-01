# Leviathan-JTok / JTok-M integration

Follow token 27 from three codebooks to a decoder update. Plain JTok gates
the update. JTok-M mixes selected experts and adds a scaled residual.

[![Shared codebook seed, selected expert surfaces, update rules and gradients](../assets/leviathan_jtok_kernel.svg)](../assets/leviathan_jtok_kernel.svg)

<details>
<summary>From codebook digits to the expert gradient</summary>

**(a) Shared seed.** Token 27 has digits 1, 2 and 3 in base four. Each digit
selects one row of a different codebook. Their sum `z` feeds the Leviathan
heads and a caller-supplied coordinate transform. The illustrated
[integration probe](../benchmark/leviathan_jtok_integration.py) uses a
linear map, LayerNorm and a half-scaled sigmoid to produce `x` (`z_tilde`).
The codebook digits and expert numbers serve different purposes.

**(b) Two selected experts.** JTok-M takes the largest router logits, applies
sigmoid and divides by the selected sum with an epsilon floor. The bars show
sigmoid scores for illustration. Scores 0.75 and 0.50 become weights 0.60
and 0.40. Each selected surface combines projected spline modes with a
linear residual from `x`. Mixing precedes normalization. Plain JTok uses
one surface and needs no router.

For `N` tokens, `K` routes and `M` modes, the Triton path retains
`[N, K, M]` mode products plus route indices and weights of shape `[N, K]`.
The dense JTok-M reference computes all `[N, E, H]` expert surfaces.
Neither shape accounts for the full training peak, which also depends on
parameters, hidden states, gradient buffers and temporary reductions.
[Surface evaluation and dispatch](../cut_cross_entropy/leviathan/jtok.py)

**(c) Backward.** Here `Δ` is the incoming update, `s` the learned vector
and `λ` the JTok-M residual scale. For incoming surface gradient `G`, each
selected expert receives `πₑ G`. The scalar `dot(G, uₑ)` differentiates its
weight, with the selected indices held fixed. The coordinate transform
propagates its seed gradient back to the shared gather, where the two
contributions add before scattering to the codebooks.
[Leviathan backward](../cut_cross_entropy/leviathan/backward_kernels.py)

The final band identifies experiments. On supported wide geometries,
`JTOK_SPARSE_COEFF_UPDATES` and `JTOK_COMPACT_SPLINE_VJP` are mutually
exclusive. The compact derivative requires a canonical uniform knot grid.
`JTOK_PROJECTION_SPLIT` uses extra partial reductions and
`JTOK_ROUTE_VJP_FACTOR` reuses contractions. Compare each switch separately
against the default on the target shape, recording step time, peak memory
and gradient error. [Route factorization study](JTOK_ROUTE_VJP_FACTORIZATION_HYPOTHESIS.md)

</details>

## Dispatch contract

[`jtok_apply` and `jtokm_apply`](../cut_cross_entropy/leviathan/jtok.py)
support a dense reference (`"torch"`) and strict CUDA kernels (`"triton"`).
The default `"auto"` selects Triton when available on CUDA. For JTok-M,
pass `router_state` and set `compute_aux=True` for the balance loss.
The [NeoLLM adapter](../cut_cross_entropy/leviathan/neollm.py) reuses the model's weights.

### Coefficients and scale

[Yang et al., Eqs. 7–13](https://arxiv.org/html/2602.00800v1#S3.SS2)
use token-indexed modulation tables. Here each expert vector is generated
from continuous coordinates `x`. For `L` layers, pass `residual_scale=1 / sqrt(2 * L)` to
`jtokm_apply`. Its default is 1. Average the per-layer balance penalties
as in [Appendix B, Eq. 27](https://arxiv.org/pdf/2602.00800v1#page=19).

| Parameter | Coefficient in the normalized spline basis |
| --- | --- |
| [Leviathan `head_spline_delta`](../cut_cross_entropy/leviathan/core.py) | `1 + Δ`, as in [Batley & Saha, Eq. 1](https://arxiv.org/html/2601.22040v3#S3.SS1). The local knot scale is fixed. |
| [JTok `spline_coeff`](../cut_cross_entropy/leviathan/jtok.py) | Direct `C`. Initialize near one. Adding one again changes the model. |

Multiplying 128 small factors can produce a zero mode while the linear
residual still gives a finite output. Check both coefficient and `W_out`
gradients. See the [Leviathan product convention](research/leviathan-kernel.md).

## Leviathan connection and gradients

The [shared-seed entry point](../cut_cross_entropy/leviathan/compiler.py)
returns the embedding and `z` from a single supported CUDA gather.
Both gradient paths meet before the codebook scatter. The CPU fallback
repeats the differentiable seed lookup. MEAP replaces the embedding while
preserving the raw seed for other consumers.

**Mask before a trainable projection.** An infinite excluded seed can put
`0 × inf` into a shared weight gradient even when JTok returns a finite
output. Choose `valid` for this consumer and clean the projection input.
[PyTorch autograd guidance](https://docs.pytorch.org/docs/2.14/notes/autograd.html#division-by-zero-in-autograd)

```python
source = torch.where(valid[..., None], seed, 0.0)
x = coordinate(source)
update = jtok_apply(delta, x, coeff, W_out, W_res, scaler, grid, valid_mask=valid)
```

For an excluded row, JTok and JTok-M return `delta` and pass its incoming
gradient through unchanged, including a nonfinite one. The row contributes
zero to seed, routing and shared JTok parameter gradients. Statistics
exclude its logits and expert IDs. An all-padding batch has zero balance loss.

[Mask tests](../tests/test_jtok_mask_isolation.py) cover overflow and invalid
IDs. [Cotangent tests](../tests/test_jtok_strided_vjp.py) check both strides
on transposes, slices and the [expanded scalar](https://docs.pytorch.org/docs/2.14/generated/torch.Tensor.expand.html)
that `.sum()` can supply.

### Compilation and CUDA Graphs

The [Leviathan custom operators](../cut_cross_entropy/leviathan/compiler.py)
carry `cudagraph_unsafe`. The mode flag stays on CPU. JTok exposes launches
through [`triton_op` and `wrap_triton`](https://docs.pytorch.org/docs/2.14/library.html#torch.library.triton_op)
where available. The compatibility path uses opaque operators.
A CPU `aot_eager` integration check reused one Dynamo graph for 4, 8, 0 and
4 valid rows at fixed shape. Check [CUDA Graph replay](https://docs.pytorch.org/docs/2.14/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html)
separately in a GPU trace. For compact splines, validate the frozen grid
after its final dtype and device move. [Host checks do not run on replay](https://docs.pytorch.org/docs/2.14/notes/cuda.html#constraints).

## Verification

The [benchmark fixtures](../benchmark/jtok_fixture.py) draw standard normal
noise `ξ`. The default `signal` supplies `1 + 0.1 ξ`. Historical `legacy`
supplies `0.15 ξ`. In the 128-coordinate probes below, every legacy
coefficient and `W_out` gradient was zero. Those timings are diagnostic
only. The 12-layer mixture also changes balance reduction from a sum
(`legacy`) to a mean (`signal`). This comparison cannot isolate initialization
alone.

**GPU controls with `signal`.** RTX 5070 Ti, PyTorch 2.14.0, CUDA 13.2,
Triton 3.8.0, eager BF16, seed 1729. Each run used 2 × 128 valid tokens,
width 512, 128 coordinates, 16 knots and four modes. JTok-M selected two
of five experts. Counts cover nonzero entries across layers at the final step.
Peak is incremental allocated GPU memory after warm-up.

| Probe | Nonzero Triton coefficient gradients | Torch median / peak | Triton median / peak |
| --- | ---: | ---: | ---: |
| Four blocks, JTok | 32,672 / 32,768 | 6.00 ms / 25.59 MiB | 2.62 ms / 1.94 MiB |
| Four blocks, JTok-M | 158,768 / 163,840 | 10.10 ms / 45.65 MiB | 6.96 ms / 3.19 MiB |
| Leviathan + 12 layers, JTok | 70,464 / 98,304 | — | 8.62 ms / 10.57 MiB |
| Leviathan + 12 layers, JTok-M | 313,932 / 491,520 | — | 25.21 ms / 17.56 MiB |

The [four-block probe](../benchmark/leviathan_jtok.py) measured ten
forward/backward steps after three warm-ups. The
[integration probe](../benchmark/leviathan_jtok_integration.py) measured
two steps after one warm-up and included AdamW at zero learning rate.
Both use synthetic objectives. These short measurements check execution
and gradient activity. They cannot establish convergence or sustained throughput.

<details>
<summary>Masked gradient and memory control</summary>

In a CPU control, projecting four excluded, infinite seeds contaminated
all 64 entries of a 16 × 4 weight gradient. Masking the projection input
restored finite gradients under eager execution and `aot_eager`.

A separate Triton run used 1,024 BF16 rows, eight coordinates, eight modes,
nine knots, seed 131 and every fifth row excluded. At width 512, JTok in
`55e5f1a` failed the identity check in 93,604 of 104,960 excluded gradient
entries, with maximum absolute error 0.009765625. After `20f7549` the four
checks across both variants and widths 128 and 512 had zero violations.
The failed timing is excluded from performance comparisons.

Ordinary masked router backward saves one new FP32 inverse per row and
reuses the state and mask. Higher derivatives may rebuild clean inputs.
With four experts and two selected routes at width 512, JTok-M retained
3.17 → 1.17 MiB of additional unique autograd storage. The incremental
forward/backward peak was 13.09 → 9.10 MiB. Median time rose from 1.59
to 1.74 ms across 40 steps after eight warm-ups. These figures cover the
masked operator and its balance term.

</details>

<details>
<summary>Reproduce the synthetic probes and run the regression suite</summary>

```bash
export PYTHONPATH=. OMP_NUM_THREADS=2 CCE_AUTOTUNE=0 CCE_FORWARD_REDUCTION=auto
for variant in jtok jtokm; do
  for fixture in legacy signal; do
    expected=pass
    if [ "$fixture" = legacy ]; then expected=dead_surface; fi
    python3 -B benchmark/leviathan_jtok.py --variant "$variant" --backend both \
      --mode training --fixture "$fixture" --d-seed 128 --knots 16 --modes 4 \
      --dtype bf16 --json-out "$variant-$fixture.json"
    python3 -B benchmark/leviathan_jtok_integration.py --variant "$variant" \
      --backend triton --no-compiled --fixture "$fixture" --expected-status "$expected" \
      --json-out "$variant-integration-$fixture.json"
  done
done
python3 -B -m pytest -q tests/test_leviathan_jtok.py tests/test_jtok_route_vjp.py \
  tests/test_jtok_mask_isolation.py tests/test_jtok_strided_vjp.py \
  tests/test_leviathan_mask_numerics.py tests/test_jtok_integration_signal.py
```

</details>

## Earlier experiments

<details>
<summary>Historical RTX 5090 trials, accepted and rejected variants, and normalization analysis</summary>

The following records predate the current fixture checks. References to
a current configuration or blocker describe the revision under test.
The full-model trials depend on a separate model and dataset. Keep them
separate from the synthetic probes above.

### Original integration check

On the CUDA environment used for validation (Torch 2.14.0+cu132, CUDA 13.2,
RTX 5090 / SM120), the focused suite passed:

```text
32 passed, 4 warnings
```

The warnings were Triton `AnnAssign` deprecations. A full-suite run was
started but intentionally stopped at approximately 6% when the experiment was
closed; it is therefore not reported as a full-suite pass.

The actual two-layer compiled training step used BF16, batch 1, sequence 64,
hidden 256, and an optimizer update. `torch.compile(mode="max-autotune")`
was used for both variants:

| JTok surface | Full step median | Incremental CUDA allocation |
| --- | ---: | ---: |
| Torch reference | 5.219 ms | 33,963,520 bytes (32.39 MiB) |
| Triton | 6.281 ms | 33,779,200 bytes (32.21 MiB) |

The current result is a memory tie (about 0.6% less incremental allocation for
Triton) but a slower Triton backward in this small geometry. The implementation
is therefore an integration and correctness slice, not a claim that the
current Triton surface has already met the final speed target.

## Reproducible integration probes

The repository now contains two deliberately separate runners:

* `benchmark/leviathan_jtok_integration.py` is model-free. It constructs the
  repository's own `LeviathanGenerator`, calls the differentiable seed bridge,
  applies several JTok/JTok-M layers, runs backward, and can execute AdamW.
  It never imports `modeling_neollm.py`, a tokenizer, or a checkpoint. This is
  the required test for kernel correctness and for odd geometries when the
  downstream model source is unavailable.
* `benchmark/neo_llm_jtok.py` is optional and must receive explicit model and
  configuration source paths. It is the integration probe for the complete
  NeoLLM graph and the real CCE loss; its source files are not a dependency of
  the repository tests.

Both runners use seed `1729`, report CUDA memory, compile counters, and finite
loss/parameter checks. `--inductor-cache-dir` records an isolated cache path;
use a new path for a cold-cache reproduction. Reusing a generated Inductor
graph can hide a CUDA-Graph capture failure.

The model-free smoke matrix used on the RTX 5090/SM120 remote environment
(Torch `2.14.0+cu132`, CUDA `13.2`, Triton `3.8.0`) included:

| case | result |
| --- | --- |
| JTok, batch 2 × 37, hidden 256, 5 modes/9 knots, 73% valid mask, eager Triton | finite forward/backward, AdamW optional path passed |
| JTok-M, batch 4 × 37, hidden 256, 5 experts/Top-2, 61% valid mask, eager Triton | finite forward/backward and AdamW passed |
| JTok, 4 layers, `fullgraph=True`, Triton | passed with one graph |
| JTok, 4 layers, `fullgraph=False`, `triton.cudagraphs=False` per call | passed without a capture error and with finite gradients |
| JTok-M, 4 layers, `fullgraph=True`, 5 experts/Top-2 | passed with one graph and AdamW |

### Hidden-size dispatch boundary

The Triton dispatcher keeps the single-tile kernel for `hidden < 256` and
routes the boundary (`hidden == 256`) through the compact wide path. This is
not a model-specific geometry override: both forward and backward share the
named `_SINGLE_TILE_HIDDEN_LIMIT` so the dispatch cannot diverge. The reason
is measured kernel work: the old single-tile backward recalculated the
B-spline/mode derivative per hidden lane, while the wide path caches the mode
products per token and route. Larger rows were already using that path.

On the replacement RTX 5090 environment, with seed `1729`, BF16, AdamW, four
layers, `batch=4`, `sequence=37`, five experts/Top-2, and fresh
`torch.compile(mode="max-autotune")` caches:

| JTok-M route at hidden 256 | step median | stable allocated peak |
| --- | ---: | ---: |
| old single-tile Triton | 4.650 ms | ~36.5 MiB |
| compact wide Triton | 2.169 ms (10 stable steps) | ~36.5 MiB |
| Torch reference oracle | 1.806 ms | ~36.8 MiB |

The same change measured 6.803 ms eager for Triton versus 7.698 ms before it.
The external kernel remains about 20% above the compiled Torch oracle in this
case, so this result is a measured improvement and not a claim of final
parity. The boundary has a dedicated forward/backward numerical test,
including invalid rows; the remote focused suite passed 16 tests.

The same case was repeated with five warmup steps and 30 measured steps to
avoid mixing short samples with the comparison above. The compact Triton path
measured `2.1518 ms` median (`2.1528 ms` mean) with `38,244,864` bytes of
stable allocated peak. The clean checkout measured `4.5889 ms`, and the
compiled Torch oracle measured `1.7272 ms` with `38,631,936` bytes. Thus the
boundary change reduced the Triton median by 53.1% versus the old external
path and used 384 KiB less stable allocation than the oracle, but remained
24.6% slower than Torch in this reproducible 30-step sample. The +/-5% target
is therefore still open; these numbers are stored under
`remote_runs/2026-09-07-jtok-wheel/`.

Commands for those model-free checks are reproducible without NeoLLM:

```bash
python benchmark/leviathan_jtok_integration.py \
  --compiled --fullgraph --variant jtokm --backend triton \
  --batch 2 --sequence 37 --hidden 256 --layers 4 \
  --d-seed 32 --generator-knots 8 --generator-rank 16 \
  --modes 5 --knots 9 --experts 5 --top-k 2 \
  --valid-ratio 0.61 --seed 1729 --expected-status pass
```

### Complete NeoLLM result and current blocker

With `/modeling_neollm.py` and `/configuration_neollm.py` supplied explicitly,
the same remote environment was tested with batch 2, sequence 128, hidden 512,
12 layers, BF16, the Triton Leviathan path, JTok enabled, AdamW, and the real
CCE training loss. A fresh `TORCHINDUCTOR_CACHE_DIR` made the result stable:

| complete graph case | result |
| --- | --- |
| Legacy baseline, JTok disabled, default partitioned compile | passed; cold ~77.1 s, stable ~105.6 ms |
| JTok + Triton, default partitioned compile, cold cache | `cudaStreamCaptureInvalidated` during `_jtok_project_fused_kernel_0` capture |
| JTok + Torch reference surface, same compile/cold-cache setup | the same CUDA-Graph capture error |
| JTok + Triton, `fullgraph=True`, real CCE loss | the same capture error |
| JTok + Triton, `--disable-cudagraphs` benchmark isolation | passed; cold ~80.95 s, stable ~15.25 ms, peak ~594 MiB |

This means the isolated Triton kernel, the seed bridge, and the JTok backward
are functioning; the remaining defect is the composition of the JTok-enabled
NeoLLM/CCE graph with CUDA Graph Trees. It is not evidence that the production
training command should disable CUDA Graphs. `--disable-cudagraphs` is only an
isolation control in the benchmark, while the real training code still uses
its normal `torch.compile(max-autotune)` policy and
`cudagraph_mark_step_begin()` boundary.

### Complete-model inference after benchmark output fix

The benchmark now clones scalar outputs immediately outside the compiled
boundary. This is required because retaining a detached view of a CUDA-Graph
output across the next replay can trigger Torch 2.14's intentional
"output ... overwritten" diagnostic; that was a bug in the measurement harness,
not in JTok. With a fresh Inductor cache and no memory guard, the corrected
runner produced these complete-model results on the same RTX 5090:

| variant/backend | mode | batch x sequence | layers | valid ratio | cold compile+run | stable forward | peak allocated |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| JTok / Torch | inference | 2 x 128 | 12 | 1.00 | 39.87 s | 1.54 ms | 113.8 MiB |
| JTok / Triton | inference | 2 x 128 | 12 | 1.00 | 36.55 s | 4.13 ms | 113.8 MiB |
| JTok-M / Triton | inference | 2 x 128 | 12 | 0.61 | 36.77 s | 6.96 ms | 118.6 MiB |

All three runs used seed `1729`, Torch `2.14.0+cu132`, CUDA `13.2`, Triton
`3.8.0`, `max-autotune`, one compiled graph, finite outputs, and the real
Leviathan Triton producer. The JTok-M case exercised five experts with Top-2
routing and a partial validity mask. These are inference/pre-fill results;
they do not repair the independent training+CCE capture failure above, and
the Triton surface is not yet at the required +/-5% speed parity with the
Torch oracle in this configuration.

### Full training profile: vectorized mode evaluation (2026-09-08)

The next optimization was restricted to the wide JTok/JTok-M path. The old
mode evaluator launched one Triton program per `(token, route, mode)` and
rebuilt the same normalized B-spline basis for every mode. The new guarded
path launches one program per `(token, route)`, evaluates a padded mode vector,
and reuses the basis across modes. It is enabled only when
`d_seed <= 128`, `mode_pad <= 32`, and
`d_seed * knot_pad * mode_pad <= 8192`; larger or unusual surfaces retain the
previous evaluator.

The valid full-flow runs used the supplied NeoLLM source, seed `1729`, BF16,
batch 64, sequence 512, 12 Transformer layers, the real CCE loss,
`torch.compile(mode="max-autotune")`, AdEMAMix, and MXFP8 inactive. The
external package provenance was checked before execution:

```text
cut_cross_entropy/__init__.py (isolated candidate checkout)
cut_cross_entropy/leviathan/jtok.py (same checkout)
```

The first run made without `PYTHONPATH` was discarded for this comparison,
because the editable install pointed at an older clone rather than the candidate.
This is intentionally recorded so an installed package cannot be mistaken for
the checkout under test; machine-specific absolute paths are not published.

Stable step medians were taken from steps 4--11 of the same profiled process;
the first compiled step and the profiler step were excluded:

| full training flow | stable step | steps/s | peak allocated | peak reserved |
| --- | ---: | ---: | ---: | ---: |
| Leviathan base | 223.31 ms | 4.478 | 19.53 GiB | 20.86 GiB |
| JTok before mode fusion | 380.21 ms | 2.630 | 19.95 GiB | 21.75 GiB |
| JTok with vectorized modes | 321.94 ms | 3.106 | 19.95 GiB | 21.75 GiB |
| JTok-M before mode fusion | 560.72 ms | 1.783 | 20.43 GiB | 22.27 GiB |
| JTok-M with vectorized modes | 441.51 ms | 2.265 | 20.43 GiB | 22.27 GiB |

Relative to the immediately preceding implementation, the complete JTok step
improved by 15.32% and JTok-M by 21.26%, without an observed VRAM increase.
Relative to the original full-flow measurements, the cumulative reductions are
31.38% for JTok and 38.97% for JTok-M. The base Leviathan flow is still faster:
the remaining time gap is 98.63 ms for JTok and 218.20 ms for JTok-M per step.

The clean traces confirmed the intended external route. JTok used
`_jtok_modes_kernel_vectorized` 24 times for the profiled window, plus the
existing Leviathan and CCE kernels; JTok-M used the same vectorized mode kernel
and its routed auxiliary-loss path. No `jtok_reference` event was present.
For JTok, the mode kernel fell from 81.84 ms to 25.26 ms in the trace. For
JTok-M it fell from 164.89 ms to 50.55 ms. The remaining largest JTok-specific
kernel is `_jtok_backward_multi_tile_fast_kernel` at 36.98 ms (72.83 ms for
JTok-M), so that is the next optimization target. No change to that kernel has
been claimed yet.

The profile harness synchronizes before and after each measured step, so its
`cudaStreamSynchronize` duration is not attributed to JTok without a separate
launch-boundary experiment. Full-flow JSON results and traces are retained
outside the source distribution rather than committed with model data.

### Rejected experiment: vectorized backward mode contraction (2026-09-08)

The next candidate added a padded `modes x hidden-tile` load to
`_jtok_backward_multi_tile_fast_kernel`. It was guarded by a geometry budget and
kept the previous scalar loop for larger surfaces. Focused CUDA tests passed,
but the full-flow profiles did not justify keeping it:

| variant | previous stable step (4--11) | candidate stable step (4--11) | multi-tile kernel in trace |
| --- | ---: | ---: | ---: |
| JTok | 321.94 ms | 321.77 ms | 36.98 -> 36.70 ms |
| JTok-M | 441.51 ms | 448.60 ms | 72.83 -> 81.13 ms |

The real geometry uses four modes, so the scalar loop was already small. The
vectorized version kept a larger output-weight tile live, increased register
pressure, and did not remove launches, atomics, or hidden-tile reads. The
candidate was removed before commit. The mode-evaluation fusion remains; the
shared Leviathan seed boundary is now implemented, so JTok and JTok-M do not
repeat the codebook gather already performed by Leviathan.

### Shared seed / fused gather full-flow result (2026-09-08)

The shared-seed change was measured in the complete NeoLLM training flow with
seed `1729`, BF16, batch `64`, sequence `512`, 12 Transformer layers, the real
CCE loss, AdEMAMix, `torch.compile(mode="max-autotune")`, and MXFP8 inactive.
Each row is one profiled process; stable medians use steps 4--11 and exclude
the cold compiled step and profiler step.

| full flow | stable step | steps/s | peak allocated | peak reserved |
| --- | ---: | ---: | ---: | ---: |
| Leviathan base, before | 223.311 ms | 4.478 | 19.53 GiB | 20.86 GiB |
| Leviathan base, fused gather | 223.479 ms | 4.475 | 19.54 GiB | 20.86 GiB |
| JTok, before shared seed | 321.939 ms | 3.106 | 19.95 GiB | 21.75 GiB |
| JTok, shared seed | 322.924 ms | 3.097 | 19.94 GiB | 21.22 GiB |
| JTok-M, before shared seed | 441.515 ms | 2.265 | 20.43 GiB | 22.27 GiB |
| JTok-M, shared seed | 442.074 ms | 2.262 | 20.42 GiB | 21.76 GiB |

The result is not a claim of a complete-step speedup: the gather is small
relative to the Transformer, CCE, backward, and optimizer. The change keeps
base within measurement noise, while reducing the allocator's peak reservation
by about `0.52--0.53 GiB` for both JTok variants. Live allocated memory changes
only slightly because the large model and optimizer buffers remain. The
profile traces contain `cut_cross_entropy::leviathan_forward_with_seed`,
`_lev_fused_dot`, the JTok kernels, and no `jtok_reference` event.

### Geometry-aware JTok autotune (2026-09-08)

The hidden-tile planner remains a correctness decision: a complete row is
processed by one tile only when its padded work fits the safe budget. For the
full NeoLLM geometry (`hidden=512`, `d_seed=128`, `modes=4`, `top_k=2`) the
backward uses two 256-lane multi-tile programs per token. Triton autotune does
not select between the single-tile and multi-tile algorithms.

Autotune now selects only launch parameters for the chosen geometry:

- the wide backward benchmarks a small set of warp/stage configurations;
- the projection-gradient reduction benchmarks `BLOCK_M` and launch
  resources independently from hidden-tile ownership;
- the cache key includes the effective tensor geometry, mask state, dtypes,
  and tile width;
- the reusable `surface` activation is restored between candidates because
  the kernel consumes it as input and writes its gradient to the same buffer.

The first occurrence of a geometry pays the candidate benchmark; later calls
reuse Triton's per-process result. This does not change the Torch compile
policy and does not add a Torch fallback.

The corrected full-flow JTok-M run used seed `1729`, BF16, batch `64`,
sequence `512`, 12 Transformer layers, real CCE/AdEMAMix and auxiliary losses,
MXFP8 inactive, and one profile inside a 12-step run. Recomputing stable
steps 4--11 from the recorded steps gives a median of `373.271 ms`
(`2.679 steps/s`) and mean `372.201 ms`; peak allocation was `20.418 GiB`
and peak reservation `21.756 GiB`. Two validation steps completed.

The trace totals were approximately `243.64 ms` for
`cut_cross_entropy::leviathan_backward`, `43.28 ms` for
`_jtok_backward_multi_tile_fast_kernel`, `28.07 ms` for
`_jtok_backward_projection_grad_kernel`, and `0.69 ms` for the global
normalization-dot kernel. The earlier route-cached full-flow profile is kept
as historical diagnostic data, not as a causal A/B baseline, because it
predates the global hidden-axis normalization-dot correction.

### Rejected experiment: block reduction of the shared scaler gradient (2026-09-08)

An isolated candidate added a Triton kernel that reduced the global
`grad_scaler` contribution in token blocks before the atomic update in the
multi-tile backward. The main multi-tile kernel skipped that contribution and
received a temporary hidden-sized FP32 workspace, so the numerical equation
and the legacy/single-tile routes were unchanged.

The candidate passed the focused Triton and multi-tile tests (16 passed) and
completed the full JTok-M training/evaluation flow with seed `1729`. It was
not kept because the complete-step result was indistinguishable from the
previous implementation:

| JTok-M full flow | previous | candidate | change |
| --- | ---: | ---: | ---: |
| stable median, steps 4--11 | 373.271 ms | 372.998 ms | -0.073% |
| stable mean, steps 4--11 | 372.201 ms | 372.773 ms | +0.154% |
| steps/s from median | 2.6790 | 2.6810 | +0.073% |
| peak allocated | 20.418 GiB | 20.418 GiB | unchanged |
| peak reserved | 21.756 GiB | 21.756 GiB | unchanged |

The trace showed the added kernel taking about `0.65 ms` in twelve calls. It
reduced the measured multi-tile kernel total from `43.28 ms` to `42.76 ms`,
but the enclosing Leviathan backward increased from `243.64 ms` to
`245.26 ms`; no complete-step speedup was established. The candidate was
removed before commit. The next optimization must target the larger
token-owned compact reductions in the multi-tile and projection-gradient
paths, not add another small standalone launch.

### Rejected experiment: route-major projection-gradient reduction (2026-09-08)

The next candidate changed only the wide JTok-M projection-gradient ownership.
The existing expert-major kernel scans each token block once per expert and
uses a route mask. The candidate instead launched one program per token block
and selected Top-K slot, then used scattered two-dimensional atomics to write
the selected expert's grad_spline_out and grad_residual_out. The geometry
guard was restricted to sparse routing (top_k * 2 <= experts), so the real
five-expert/Top-2 case selected it while plain JTok did not.

The candidate passed the focused model-free numerical tests (10 passed),
including the full hidden=512, d_seed=128, modes=4, top_k=2 backward and the
no-reference-fallback check. It was nevertheless rejected by the complete
NeoLLM training profile. Both runs used seed 1729, BF16, batch 64, sequence
512, 12 layers, the real CCE/AdEMAMix flow, MXFP8 inactive, and the same Torch
2.14 max-autotune training policy:

| JTok-M full flow | expert-major baseline | route-major candidate |
| --- | ---: | ---: |
| stable median, steps 4--11 | 373.271 ms | 452.615 ms |
| steps/s from median | 2.6790 | 2.2094 |
| peak allocated | 20.418 GiB | 20.418 GiB |
| peak reserved | 21.756 GiB | 21.756 GiB |

The trace explains the regression: the projection-gradient kernel increased
from 28.071 ms in 12 calls to 122.434 ms. The scattered atomics were much
more expensive than the expert-major scan, despite doing fewer logical route
checks. This candidate was removed from source and remote execution; the
expert-major path remains authoritative. The result rules out a naive
route-major atomic design, including for unbalanced routing. A future
reduction must aggregate by expert in a coalesced way before updating the
parameter tensors, without introducing a dense expert-expanded workspace.

### Accepted experiment: forward mode-cache reuse in wide backward (2026-09-08)

The next change targets a different source of repeated work. Before this
change, the wide JTok backward evaluated the selected B-spline mode product a
second time, even though the forward had already produced the same compact
`[tokens, top_k, modes]` activation. The new registered forward operation has
two outputs: the normal JTok/JTok-M result and that compact mode buffer. The
autograd context retains the buffer and the wide backward consumes it directly
for the projection and token-local gradient reductions. No dense
`[tokens, experts, modes, hidden]` activation is introduced, and the global
scaler-gradient path is unchanged.

The public wrappers still return exactly the previous public values: JTok
returns one tensor and JTok-M returns `(output, stats)`. The second registered
output is internal to the external-kernel/autograd boundary. `grad_modes` is
ignored intentionally because the mode buffer is an implementation cache, not
a differentiable model output.

The change was first checked without importing NeoLLM: six CUDA tests passed,
including odd/single-tile geometry, the full `hidden=512, d_seed=128,
modes=4` geometry, custom-op `opcheck`, compilation, and the no-reference
fallback assertion. It was then measured in the complete training flow with
seed `1729`, BF16, batch `64`, sequence `512`, 12 Transformer layers, CCE,
AdEMAMix, `torch.compile(mode="max-autotune")`, MXFP8 inactive, two validation
steps, and a profile in step 12.

| full flow | previous stable median (4--11) | mode-cache stable median (4--11) | change | peak allocated | peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| JTok | 307.876 ms | 293.657 ms | -4.62% | 19.943 -> 19.946 GiB | 21.219 -> 21.221 GiB |
| JTok-M | 373.271 ms | 358.556 ms | -3.95% | 20.418 -> 20.424 GiB | 21.756 -> 21.760 GiB |

The corresponding stable throughput changed from `3.248` to `3.405`
steps/s for JTok and from `2.679` to `2.789` steps/s for JTok-M. The
additional retained compact buffer is approximately 3 MiB over the 12-layer
JTok flow and 6 MiB over the JTok-M flow for this geometry.

The traces provide the causal check: JTok's
`_jtok_modes_kernel_vectorized` fell from 24 calls / about 25.30 ms to 12
calls / 12.70 ms. JTok-M's
`_jtok_modes_kernel_route_vectorized` fell from 24 calls / about 22.11 ms to
12 calls / 11.02 ms. The other large backward kernels remained on their
existing expert-major/token-tile routes. No `jtok_reference` event appeared,
and the JSON reported `jtok_kernel_backend="triton"`.

This is distinct from the rejected `_jtok_backward_scaler_grad_kernel`
experiment: that candidate only changed the reduction of the global
`grad_scaler` and did not eliminate mode recomputation. The mode-cache change
is kept because it removes a complete backward mode-evaluation launch per
layer in the real flow while adding only the compact activation workspace.

### Accepted experiment: complete-row tile for the wide backward (2026-09-08)

The next bottleneck was not the shared scaler reduction.  The wide backward
was splitting the real hidden row into two 256-lane programs even when the
complete row fit the existing work budget.  For the real geometry
`hidden=512`, `d_seed=128`, `modes=4`, the budget is `67584` work items for
JTok (`top_k=1`) and `69632` for JTok-M (`top_k=2`), both below the
`131072` limit.

The planner now permits a complete 512-lane row only when both conditions are
true: the padded hidden width is at most the resource guard and the combined
seed/mode work fits the budget.  Otherwise it keeps the 256-lane multi-tile
path.  This is a dispatch change in `_backward_hidden_tile_plan`, not a
model-specific special case and not a change to the Leviathan base path.

With one complete row, `_jtok_backward_multi_tile_fast_kernel` computes the
normalization dot product locally and writes the token-local mode, residual,
and route-weight gradients directly.  It therefore removes the separate
`_jtok_backward_norm_dot_kernel` launch and the cross-tile atomics for those
token-local workspaces.  The shared `grad_scaler` still uses its inline FP32
atomic accumulation across tokens; the rejected standalone scaler-reduction
kernel was not reintroduced.  No dense expert-expanded workspace is added.

The model-free CUDA comparison used `n=8192`, BF16, seed `1729`, and the
full `hidden=512, d_seed=128, knots=16, modes=4` geometry.  The output was
bitwise equal between the tiled and complete-row partitions.  The largest
absolute gradient differences were `2.44e-4` for the seed and `1.95e-3` for
the residual surface in JTok; JTok-M remained finite with maximum absolute
differences no larger than `9.77e-4` for the residual surface.  These are
the expected FP32 accumulation-order differences, not a mathematical path
change.  The isolated backward median changed as follows, with no change in
allocated or reserved peak memory:

| isolated backward | two 256-lane tiles | complete 512-lane row | change |
| --- | ---: | ---: | ---: |
| JTok | 1.600 ms | 1.310 ms | -18.1% |
| JTok-M | 3.455 ms | 2.972 ms | -14.0% |

The complete NeoLLM training flow was then rerun with the same seed `1729`,
BF16, batch `64`, sequence `512`, 12 Transformer layers, CCE, AdEMAMix,
`torch.compile(mode="max-autotune")`, MXFP8 inactive, Delta inactive, two
validation steps, and one profile at step 12.  The comparison is against the
previous accepted mode-cache run, using stable steps 4--11:

| full flow | previous median | complete-row median | change | previous steps/s | new steps/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| JTok | 293.657 ms | 277.506 ms | -5.50% | 3.405 | 3.604 |
| JTok-M | 358.556 ms | 330.163 ms | -7.92% | 2.789 | 3.029 |

Peak memory was unchanged within the recorded precision:

| full flow | previous allocated/reserved | complete-row allocated/reserved |
| --- | ---: | ---: |
| JTok | 19.946 / 21.221 GiB | 19.946 / 21.221 GiB |
| JTok-M | 20.424 / 21.760 GiB | 20.424 / 21.760 GiB |

Validation did not regress: JTok changed from `131.269` to `131.392 ms`,
and JTok-M from `137.645` to `137.532 ms`.  The traces provide the causal
evidence.  The wide backward kernel fell from `22.534` to `9.854 ms` for
JTok and from `43.311` to `18.347 ms` for JTok-M, while the normalization-dot
kernel disappeared.  The mode, projection-gradient, and token-projection
kernels remained on their Triton paths, and no `jtok_reference` event was
observed.

The focused model-free JTok suite passed `44` tests with one unrelated
selection.  The full package run passed `3432` tests; its `38` failures were
the existing multi-process FSDP/vocab-parallel tests attempting to assign
multiple NCCL ranks to the single available GPU, reporting
`Multiple Ranks are using the same GPU/Partition`.  The complete-row test
itself passes independently and restores the planner limit after overriding
it, so unusual geometries retain deterministic dispatch behavior.

### Rejected experiment: masking zero-support spline atomics (2026-09-08)

The token-projection backward evaluates a compact quadratic B-spline, whose
support is at most three knots per seed coordinate for the usual uniform
grid.  A candidate added an explicit `distance < 1.5` mask to coefficient
loads and `grad_coeff` atomics, and also masked invalid rows.  It preserved
the dense equation and changed no public interface.

The candidate was measured after the complete-row tile was enabled, using the
same `n=8192`, BF16, `hidden=512`, `d_seed=128`, `knots=16`, `modes=4`
geometry.  It was slower in both variants:

| isolated backward | accepted path | masked-support candidate | change |
| --- | ---: | ---: | ---: |
| JTok | 1.310 ms | 1.428 ms | +9.0% |
| JTok-M | 2.972 ms | 3.306 ms | +11.2% |

Peak allocated and reserved memory were unchanged.  The dynamic predication
and masked vector transactions cost more than the zero-valued atomics saved
on this RTX 5090/Triton geometry.  The candidate was removed before a full
training run; the unmasked token-projection path remains authoritative.

### Rejected experiment: expert-fused projection-gradient kernel (2026-09-08)

The remaining JTok-M projection-gradient kernel reloads the same
`grad_surface` tile once per expert.  A candidate instead loaded one
token/hidden tile and looped over a bounded expert set, preserving
expert-major FP32 atomics and avoiding any dense expert-expanded workspace.
The dispatch guard limited it to small expert pools and bounded
`experts * (d_seed + modes)` work.

The candidate passed the model-free CUDA suite (`44 passed`) and preserved
the forward and backward equations, but it was slower in the isolated full
geometry (`n=8192`, BF16, `hidden=512`, `d_seed=128`, `knots=16`, `modes=4`,
`top_k=2`):

| isolated backward | accepted expert-major path | fused-expert candidate | change |
| --- | ---: | ---: | ---: |
| JTok | 1.285 ms | 1.285 ms | no applicable change |
| JTok-M | 2.972 ms | 3.561 ms | +19.8% |

Peak memory was unchanged.  Reusing the surface load did not compensate for
the longer expert loop and its register/atomic pressure on the RTX 5090.
The candidate was removed before a full-flow run; the expert-major kernel
remains authoritative, including for unbalanced routing.

### Accepted experiment: autotuned token-to-spline backward launch (2026-09-08)

The remaining token-local backward kernel,
`_jtok_backward_token_projection_grad_block_kernel`, was still using a fixed
`num_warps=4, num_stages=1` launch.  This kernel owns the derivative of the
compact B-spline projection: one program handles one `(token, top-k route)`
and vectorizes the `d_seed` coordinates while accumulating `grad_z` and
`grad_coeff`.  It is therefore independent from the global `grad_scaler`
reduction, which remains fused in `_jtok_backward_multi_tile_fast_kernel`.

The accepted change puts only this block kernel behind Triton's autotuner.
The candidate set is deliberately small and geometry-keyed:

```text
num_warps=2, num_stages=1
num_warps=4, num_stages=1
num_warps=8, num_stages=1
num_warps=4, num_stages=2
```

The key includes `N`, `D_SEED`, `NUM_KNOTS`, `NUM_MODES`, `TOP_K`,
`BLOCK_D`, and the mask flag.  `grad_z` and `grad_coeff` are reset between
autotune candidates, so benchmarking a candidate cannot accumulate its
partial gradients into the selected run.  The equations, launch grid,
workspace sizes, public API, and legacy Leviathan path are unchanged.  The
first encounter with a new geometry pays Triton's compile/benchmark cost;
subsequent calls use the cached configuration.

The model-free CUDA check used seed `1729`, BF16, `n=8192`,
`hidden=512`, `d_seed=128`, `knots=16`, and `modes=4`.  Compared with the
fixed launch, using the same forward+backward measurement and excluding the
separate auxiliary-statistics calculation, the median changed as follows:

| isolated backward | fixed launch | autotuned launch | change |
| --- | ---: | ---: | ---: |
| JTok | 1.310 ms | 1.235 ms | -5.8% |
| JTok-M | 2.972 ms | 2.939 ms | -1.1% |

Peak allocated/reserved memory stayed within measurement noise (JTok-M was
about `196 MiB` allocated and `428 MiB` reserved in the isolated run).  The
focused model-free suite passed `44` tests with one unrelated selection.

The full NeoLLM training flow was measured separately for JTok and JTok-M
with seed `1729`, BF16, batch `64`, sequence `512`, 12 Transformer layers,
CCE, AdEMAMix, `torch.compile(mode="max-autotune")`, MXFP8 inactive, Delta
inactive, MEAP/MiLe/MU/NITP enabled, two validation steps, and a profile at
step 12.  Both runs reported `jtok_kernel_backend="triton"` and did not
emit a `jtok_reference` event.  Stable steps `4--11` changed as follows:

| full flow | fixed-launch median | autotuned median | change | fixed steps/s | autotuned steps/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| JTok | 277.506 ms | 276.548 ms | -0.35% | 3.604 | 3.616 |
| JTok-M | 330.163 ms | 328.567 ms | -0.48% | 3.029 | 3.044 |

Peak memory did not change:

| full flow | allocated | reserved |
| --- | ---: | ---: |
| JTok | 19.946 GiB | 21.221 GiB |
| JTok-M | 20.424 GiB | 21.760 GiB |

The trace attributes the improvement to the target kernel itself.  Its total
time over the 12 profiled layers fell from `11.990` to `11.411 ms` for JTok
and from `20.708` to `18.895 ms` for JTok-M.  The wide backward, projection
gradient, and mode kernels remained on their existing Triton paths; the
autotuner did not alter the complete-row dispatch or introduce a dense expert
workspace.  Validation also remained stable (`130.667 ms` for JTok and
`137.435 ms` for JTok-M on the second validation step).

The first training step remains a cold compilation event (about six minutes
in this complete max-autotune probe) and is not used as the steady-state
comparison.  No global compile policy, optimizer flag, MXFP8 setting, model
configuration, tokenizer, or checkpoint was changed.

### Accepted experiment: geometry-aware projection-gradient tiles (2026-09-08)

The previous projection-gradient launch fixed `BLOCK_H=128` at the Python
call site.  That was safe, but it coupled every geometry to the same hidden
tile even when the hidden dimension and expert routing made a wider tile more
efficient.  The accepted change moves `BLOCK_H` into the Triton autotuner
configuration together with `BLOCK_M`.  The candidate set remains bounded:

```text
(BLOCK_M, BLOCK_H) =
    (16, 128), (32, 128), (64, 128),
    (16, 256), (32, 256),
```

with the existing alternatives for warp count and pipeline stages.  The
autotune key remains the tensor geometry (`N`, `D_SEED`, `HIDDEN`, expert and
mode counts, and `TOP_K`); it does not depend on model state or token values.
`reset_to_zero` still clears `grad_spline_out` and `grad_residual_out` before
each candidate.  No dense expert-expanded tensor or new persistent workspace
is introduced, and the projection equations and atomic accumulation order
remain unchanged.

This is distinct from the old standalone scaler-gradient experiment.  The
projection kernel computes `grad_spline_out` and `grad_residual_out` by expert,
whereas the scaler gradient is now accumulated inline by the single-/
multi-tile backward kernels.  The accepted change does not add or replace a
scaler kernel.

The complete NeoLLM CUDA probe used seed `1729`, BF16, batch `64`, sequence
`512`, 12 Transformer layers, CCE, AdEMAMix, `torch.compile(mode="max-autotune")`,
MXFP8 inactive, Delta inactive, MEAP/MiLe/MU/NITP enabled, two validation
steps, and a profile at step 12.  It was compared with the preceding accepted
token-projection-autotune build, using stable steps 4--11 and the same remote
environment (`torch 2.14.0+cu132`, CUDA 13.2, Triton 3.8.0, RTX 5090):

| full flow | previous median | geometry-aware median | change | previous steps/s | new steps/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| JTok | 276.548 ms | 276.816 ms | +0.10% | 3.616 | 3.613 |
| JTok-M | 328.567 ms | 326.431 ms | -0.65% | 3.044 | 3.063 |

The JTok base result is statistically neutral at this measurement size; the
change was retained because it does not regress the full flow or memory and
allows JTok-M to choose a better hidden tile.  In the JTok trace the selected
projection geometry remained `BLOCK_H=128` and its 12-layer total changed
from `6.436` to `6.480 ms` (+0.7%).  In JTok-M the autotuner selected the
two-hidden-tile launch (`grid=[5, 1024, 2]`, corresponding to `BLOCK_H=256`)
instead of the previous four-tile launch (`grid=[5, 1024, 4]`).  Its
projection-gradient total changed from `28.020` to `26.355 ms` (-5.94%).
The JTok-M token-projection total also changed from `18.895` to `18.630 ms`.

Full-run peak memory was unchanged:

| full flow | previous allocated/reserved | geometry-aware allocated/reserved |
| --- | ---: | ---: |
| JTok | 19.946 / 21.221 GiB | 19.946 / 21.221 GiB |
| JTok-M | 20.424 / 21.760 GiB | 20.424 / 21.760 GiB |

The second validation step remained stable (`130.736 ms` for JTok and
`137.490 ms` for JTok-M).  Both runs reported the Triton backend and no
`jtok_reference` event.  The focused model-free CUDA suite passed `44` tests
with one unrelated selection, and the full training run completed all 12
steps plus two validation steps.  The first training step remains a cold
compile/autotune event and is excluded from the steady-state comparison.
No global compile policy, optimizer flag, MXFP8 setting, model configuration,
tokenizer, or checkpoint was changed.

### Rejected experiment: hoisting the spline derivative reduction (2026-09-08)

The token-projection backward computes `derivative_sum` from `z` and the knot
grid, so it is invariant across the mode loop.  A candidate moved that
reduction outside the loop in both the scalar and vectorized token-projection
kernels.  The change preserved the same equation and passed the focused CUDA
suite (`44 passed, 1 deselected`), but it did not improve the complete kernel
path.

The paired model-free run used seed `1729`, BF16, `batch=16`,
`sequence=512`, `hidden=512`, `d_seed=128`, `knots=16`, `modes=4`,
`experts=5`, `top_k=2`, one layer, three warmups, eight measured steps,
`torch.compile(mode="max-autotune")`, and a CUDA profile in each run:

| isolated training | accepted median | hoisted median | change |
| --- | ---: | ---: | ---: |
| JTok forward | 0.522 ms | 0.524 ms | +0.38% |
| JTok backward | 0.781 ms | 0.785 ms | +0.52% |
| JTok total | 1.303 ms | 1.312 ms | +0.69% |
| JTok-M forward | 0.712 ms | 0.703 ms | -1.20% |
| JTok-M backward | 1.792 ms | 1.831 ms | +2.22% |
| JTok-M total | 2.505 ms | 2.540 ms | +1.40% |

Peak allocated/reserved memory was unchanged.  The profile showed the
token-projection kernel itself essentially unchanged; the small forward
variation did not translate into a backward or end-to-end gain.  Cold
compilation also increased by approximately 5.4% for JTok and 12.3% for
JTok-M with the fresh caches used for the comparison.  The candidate was
removed before a full NeoLLM training run.  The original placement remains
authoritative because Triton's optimizer already handles this invariant in
the generated program without a measurable benefit from forcing the rewrite.

### Rejected experiment: autotuning the forward projection tile (2026-09-08)

The next apparent bottleneck was `_jtok_project_kernel`, which is shared by
the wide forward path and the wide backward path.  A candidate exposed
`BLOCK_N` (`64`, `128`, and `256`) to Triton's autotuner and reset `norm` for
each candidate.  This was removed after a paired, model-free CUDA run; it did
not meet the no-regression requirement.

The baseline was commit `b0358bb` and the candidate used the same seed `1729`,
BF16, `batch=16`, `sequence=512`, `hidden=512`, `d_seed=128`, `knots=16`,
`modes=4`, `experts=5`, `top_k=2`, one JTok layer, three warmups, eight
measured steps, and `torch.compile(mode="max-autotune")`.  Each run included
its own CUDA profile and used a fresh Triton/Inductor cache:

| isolated training | baseline median | candidate median | change |
| --- | ---: | ---: | ---: |
| JTok forward | 0.522 ms | 0.516 ms | -1.11% |
| JTok backward | 0.781 ms | 0.799 ms | +2.36% |
| JTok total | 1.303 ms | 1.319 ms | +1.25% |
| JTok-M forward | 0.712 ms | 0.733 ms | +2.98% |
| JTok-M backward | 1.792 ms | 1.974 ms | +10.16% |
| JTok-M total | 2.505 ms | 2.704 ms | +7.97% |

Peak memory was unchanged (`90.7/316 MiB` allocated/reserved for JTok and
`125.8/318 MiB` for JTok-M).  The trace explains the regression: the selected
candidate used a smaller effective projection tile, increasing the projection
grid from one to two hidden tiles for the tested geometry.  In JTok-M the
projection kernel total rose from `0.425` to `0.473 ms`; the same surface is
then consumed again by the backward path, whose projection-gradient and
multi-tile kernels also became slower.  The forward saving in JTok did not
cover that additional backward work.

This candidate was removed before any full NeoLLM training run.  The fixed
projection launch remains authoritative; the previous geometry-aware
autotuning of `_jtok_backward_projection_grad_kernel` is independent and
remains accepted.  The benchmark and traces were kept outside the commit as
local investigation artifacts, while this result is recorded here to prevent
repeating the same forward-tile autotune experiment.

### Rejected experiment: compact plain-route metadata (2026-09-08)

This experiment attempted to specialize plain JTok (`experts=1`, `top_k=1`)
at compile time.  The proposed change replaced the per-token route tensors
`[tokens, 1]` with one implicit entry `[1, 1]` (expert `0`, weight `1`) and
added `PLAIN_ROUTE` branches to the mode, projection, and backward kernels.
The mathematical operation was unchanged; the intent was to remove route
loads, route comparisons, and saved autograd metadata.  JTok-M was expected
to remain on the general routed path.

The candidate exposed a real correctness hazard first: the vectorized mode
kernel still indexed `expert_idx[row * TOP_K + slot]`.  With seven tokens and
the geometry `hidden=512`, `d_seed=128`, `knots=16`, `modes=4`, the compact
`[1, 1]` buffer produced an invalid address-space access.  The failure was
reproduced in the model-free CUDA suite with `CUDA_LAUNCH_BLOCKING=1`; adding
the missing compile-time branch made the isolated test pass.  That fix was
not sufficient for the complete model flow, so the candidate was not kept.

The decisive comparison used seed `1729`, BF16, batch `64`, sequence `512`,
12 Transformer layers, 150 training steps plus 10 validation steps,
`torch.compile(mode="max-autotune")`, AdEMAMix, Delta disabled, MXFP8
inactive, and the strict Triton backend on the same RTX 5090 environment
(`torch 2.14.0+cu132`, CUDA 13.2, Triton 3.8.0):

| complete JTok training | accepted build | compact-route candidate | change |
| --- | ---: | ---: | ---: |
| stable step median | 279.692 ms | 384.790 ms | +37.6% |
| stable steps/s | 3.5754 | 2.5990 | -27.3% |
| stable p95 | 284.071 ms | 388.030 ms | +36.6% |
| peak allocated | 19.946 GiB | 19.951 GiB | +0.03% |
| peak reserved | 21.221 GiB | 21.746 GiB | +2.48% |

Both runs completed all requested steps, reported `jtok_kernel_backend="triton"`,
and emitted no `jtok_reference` event.  The trace explains the regression:
the accepted build used `_jtok_modes_kernel_vectorized` for 12 calls totaling
`12.766 ms`; the compact candidate used `_jtok_modes_kernel_masked` for 24
calls totaling `83.035 ms`.  `leviathan_backward` increased from `157.601`
to `236.406 ms`.  Therefore the compact boundary altered the complete
compiled dispatch/graph enough to select a much slower mode path and retain
extra work.  The memory saving was not material and did not compensate for
the latency.

The working tree was restored to the accepted build.  The compact metadata
and its associated kernel branches are not part of the current implementation;
the existing per-token route contract remains authoritative until a future
change can preserve the vectorized dispatch in a complete training run.

### Current complete-training reference (2026-09-08)

The accepted `main` implementation was measured end to end with the same
configuration for all three modes: seed `1729`, BF16, batch `64`, sequence
`512`, 12 Transformer layers, 150 training steps plus 10 validation steps,
`torch.compile(mode="max-autotune")`, AdEMAMix, Delta disabled, MXFP8
inactive, and the strict Triton backend.  The remote environment was an RTX
5090 with `torch 2.14.0+cu132`, CUDA 13.2, and Triton 3.8.0.  The first
compilation steps are excluded from the stable statistics; the reported
median uses the stable steps selected by the probe.

| complete training mode | stable step median | stable p95 | stable steps/s | validation median | peak allocated | peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Leviathan | 224.820 ms | 228.469 ms | 4.4480 | 114.868 ms | 19.536 GiB | 20.861 GiB |
| Leviathan + JTok | 279.692 ms | 284.071 ms | 3.5754 | 138.264 ms | 19.946 GiB | 21.221 GiB |
| Leviathan + JTok-M | 568.98 ms | 576.78 ms | 1.7575 | 219.79 ms | 20.43 GiB | 22.27 GiB |

Relative to the Leviathan reference, JTok adds `24.41%` step latency,
reduces throughput by `19.62%`, and adds `0.410 GiB` allocated / `0.360 GiB`
reserved.  JTok-M adds `153.08%` step latency, reduces throughput by
`60.49%`, and adds `0.89 GiB` allocated / `1.41 GiB` reserved.  Thus the
current limitation is computational latency, especially JTok-M, rather than
the VRAM footprint.

The JTok-M profile attributes most of its extension cost to
`leviathan_backward` (`369.605 ms`), the masked mode evaluator (`168.127 ms`
across 24 launches), the multi-tile backward (`74.499 ms`), and projection
gradient (`41.939 ms`).  All three runs completed their requested steps,
reported the Triton backend, and emitted no `jtok_reference` event.  The
model-free CUDA suite for the accepted source passed `43` tests with two
deselected custom-op checks.  This table is the authoritative baseline for
the next JTok/JTok-M optimization; no speed claim is made for the rejected
compact-route candidate.

### Accepted experiment: autotuned route-shared JTok-M mode evaluation (2026-09-08)

The wide JTok-M mode evaluator already had a route-shared kernel,
`_jtok_modes_kernel_route_vectorized`, but its launch was fixed at
`num_warps=4, num_stages=1`. That resource choice is not uniformly good: the
full NeoLLM geometry has two selected routes per token and a small mode tile,
while other geometries can have a larger route/mode surface. The accepted
change puts only this kernel behind a small geometry-keyed Triton autotuner:

```text
num_warps=2, num_stages=1
num_warps=2, num_stages=2
num_warps=4, num_stages=1
num_warps=8, num_stages=1
```

The key contains `N`, `D_SEED`, `NUM_KNOTS`, `NUM_MODES`, `TOP_K`, the padded
knot/mode widths, and the mask flag. Triton benchmarks the candidates only on
the first occurrence of a geometry in that process and reuses the selected
configuration afterward. No tensor layout, equation, workspace contract,
backward accumulation, or compile policy changed. The route-shared path is
selected only for `TOP_K=2`; ordinary JTok in the supplied configuration uses
`TOP_K=1` and remains on `_jtok_modes_kernel_vectorized`.

The model-free full-geometry CUDA measurement used BF16,
`N=32768`, `hidden=512`, `D_SEED=128`, `knots=16`, `modes=4`, and `TOP_K=2`.
Forward plus backward changed from `9.301 ms` with the fixed route launch to
`8.984 ms` with the autotuned route launch (`-3.4%`). A forced masked-route
reference was `14.567 ms`; it is a dispatch comparison, not an attribution of
that entire gap to autotuning. Peak allocated memory stayed at about
`0.644 GiB`; the process reserved about `0.902 GiB` after the autotune
compilation cache was populated.

The focused model-free CUDA tests passed `44` tests with two unrelated custom-
op checks deselected. The new dispatch test does not import NeoLLM or its
configuration: it exercises the real flattened JTok-M geometry, records the
launch, and fails if the route-shared kernel silently falls back to the masked
evaluator.

The complete NeoLLM flow was then run in the same remote environment with seed
`1729`, BF16, batch `64`, sequence `512`, 12 Transformer layers, CCE,
AdEMAMix, `torch.compile(mode="max-autotune")`, MXFP8 inactive, Delta
inactive, 150 training steps, 10 validation steps, and a profile on the final
step. The stable training result was:

| JTok-M full flow | stable step median | stable p95 | stable steps/s | validation median | peak allocated | peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| route-shared autotuned | 324.303 ms | 327.954 ms | 3.0836 | 139.291 ms | 20.424 GiB | 21.760 GiB |

The profile contained 12 `_jtok_modes_kernel_route_vectorized` calls totaling
`6.68 ms`, and no `jtok_reference` event. The older complete-flow record in
this document reported `568.981 ms` and `1.7575 steps/s`, but its trace used
the masked evaluator (`24` calls, `168.127 ms`). Therefore that larger
difference is recorded as a dispatch/path correction plus the new launch
autotuning, not as the isolated effect of the four autotune candidates. The
new run reduced reserved memory relative to that record from `22.273` to
`21.760 GiB`; allocated memory remained effectively unchanged at about
`20.424 GiB`.

The implementation does not alter Leviathan, CCE, the tokenizer, model
configuration, optimizer flags, MXFP8, or the global `torch.compile` policy.
It also does not add a fallback reference path: the Triton backend remains
mandatory for the registered JTok/JTok-M CUDA operations.

### Rejected experiment: compact grouped expert-route backward (2026-09-08)

The proposed next optimization was tested as a real compiled multi-layer
training flow, without importing NeoLLM: compact valid token/slot routes into
expert buckets and use those buckets for grouped reductions of the JTok-M
projection gradients. The comparison used the same seed (`1729`), BF16,
`N=32768`, hidden size `512`, `D_SEED=128`, `16` knots, `4` modes, `5`
experts, `TOP_K=2`, four compiled layers, `torch.compile(mode="max-autotune")`,
eight measured optimizer steps, and the Triton backend. The baseline was the
accepted route-shared implementation immediately before this experiment.

| implementation | forward median | backward median | total step median | peak allocated | peak reserved |
| --- | ---: | ---: | ---: | ---: | ---: |
| accepted expert-major reductions | 7.787 ms | 26.794 ms | 34.671 ms | 806.59 MiB | 1090 MiB |
| compact grouped-route candidate | 7.101 ms | 53.168 ms | 60.364 ms | 806.59 MiB | 1090 MiB |

The candidate made forward `8.8%` faster, but made backward `98.4%` slower
and the complete measured step `74.1%` slower, with no VRAM reduction. Its
loss remained finite and its cold compile time changed from `36.677 s` to
`35.439 s`, so the regression is in the executed backward kernels rather than
an initialization failure.

The profile explains the rejection. The grouped token-projection reduction
took `25.113 ms` across four calls and the grouped projection reduction took
`16.252 ms`; the accepted kernels took `5.507 ms` and `8.694 ms`, respectively.
Route counting and scattering together cost only about `0.184 ms`, and the
prefix sum cost about `0.003 ms`. Therefore the metadata compaction itself is
not the problem: the indirect route loads, masked reductions, atomics, and
register/resource footprint of the grouped kernels dominate the backward.

This candidate is not part of the accepted implementation and must not be
used as a performance claim. The accepted expert-major path remains the
reference for subsequent JTok-M work. The experiment is kept here so the
same route-grouping idea is not repeated without changing its reduction
strategy and proving a memory benefit first.

#### Reproduction protocol

The benchmark was run twice in separate processes, once with the accepted
source and once with the grouped candidate. Both runs used the same command
and only changed the kernel source under test:

```text
python benchmark/leviathan_jtok.py \
  --variant jtokm --backend triton --mode training --compiled \
  --batch 64 --sequence 512 --hidden 512 --d-seed 128 \
  --knots 16 --modes 4 --experts 5 --top-k 2 --layers 4 \
  --warmup 3 --steps 8 --optimizer-step --profile
```

The harness fixes the random seed at `1729`. `--optimizer-step` is important:
the measurement includes forward, loss, backward, and parameter updates for
all four compiled layers; it is not a forward-only or isolated-kernel
benchmark. With batch `64` and sequence `512`, the flattened token count is
`32768`, so the candidate's wide/sparse dispatch predicate was active. The
two runs used the same BF16 dtype, CUDA device, Triton backend, compilation
mode, warmup policy, and measured-step count.

The accepted baseline profile was:

| kernel | calls | total |
| --- | ---: | ---: |
| `_jtok_backward_projection_grad_kernel` | 4 | 8.694 ms |
| `_jtok_backward_token_projection_grad_block_kernel` | 4 | 5.507 ms |
| `_jtok_project_kernel` | 8 | 8.446 ms |
| `_jtok_backward_multi_tile_fast_kernel` | 4 | 6.495 ms |
| route-shared mode evaluator | 2 | 2.252 ms |
| finalize kernel | 4 | 0.283 ms |

The grouped candidate profile was:

| kernel | calls | total |
| --- | ---: | ---: |
| `_jtok_backward_projection_grad_grouped_kernel` | 4 | 16.252 ms |
| `_jtok_backward_token_projection_grad_grouped_kernel` | 4 | 25.113 ms |
| `_jtok_project_kernel` | 8 | 7.713 ms |
| `_jtok_backward_multi_tile_fast_kernel` | 4 | 5.915 ms |
| route-shared mode evaluator | 2 | 2.044 ms |
| route-count and route-scatter kernels | 8 total | 0.184 ms |
| prefix sum | 1 | 0.003 ms |
| finalize kernel | 4 | 0.274 ms |

This shows why the result cannot be summarized as “compaction was slow”. The
count/scatter/prefix metadata work was small. The regression appeared inside
the two grouped reductions: each route now required indirect reads through a
compact position list, masked reductions over a variable route count, and
atomic accumulation into expert-owned parameter tiles. That access pattern
raised the reduction cost despite preserving expert-major output ownership.

#### What was and was not validated

The candidate completed the compiled training loop without a runtime error,
produced a finite loss (`0.00137514609377831`), and used the same measured
peak memory as the baseline. This validates execution and memory accounting,
not numerical equivalence of every individual gradient element. A future
grouped implementation would additionally need an explicit gradient-parity
test against the accepted expert-major path before it could be considered.

The result is nevertheless sufficient to reject this implementation for
performance: the complete step became `74.1%` slower and VRAM did not
decrease. The grouped code was therefore removed from the accepted source;
only this negative result and its reproduction protocol are committed.

## Range-safe additive-epsilon normalization

JToK and JToK-M share `q(u) = u / (||u||_2 + eps)`, with positive `eps`.
JToK multiplies the base contribution by `1 + scaler*q(u)`; JToK-M adds
`eta*scaler*q(u)` after mixing the selected experts. The correction below
does not change these equations, routing, product coefficients, or optimizer
policy. It is always active: no environment-specific flag is required.

For incoming gradient `a`, write `r=||u||`, `n=u/r` (zero at `u=0`),
`a_parallel=n*(n dot a)`, and `a_perp=a-a_parallel`. The exact VJP is

```text
VJP = a_perp/(r+eps) + a_parallel * eps/(r+eps)^2.
At u=0: VJP = a/eps.
```

The former expression `a/(r+eps) - u*(u dot a)/(r+eps)^3` was not this
derivative. Its radial response was wrong by `(2r+eps)/(r+eps)` even without
overflow. Cubing the norm could also overflow before the surface or its norm
became nonfinite. Independently, summing the unscaled surface squares could
overflow while every surface element remained finite.

Both native paths now set `s=max(max(abs(u)),eps)`, evaluate `v=u/s`, and
compute `t=||v||`. They use `q=v/(t+eps/s)` and the factored VJP above, never
constructing the large original squares, norm cube, or `u*(u dot a)`.
The scale cancels algebraically; this is not clipping the surface or replacing
additive epsilon by `sqrt(r^2+eps)`. Normalization remains FP32 through the
final activation write-back. The narrow fused path now rounds there too,
rather than rounding its numerator before normalization; mode-product dtype
boundaries remain unchanged. Small numerical differences are expected.

Complete-row backward programs compute their own statistics. For tiled rows,
one row owner computes the global scale, scaled radius, and dot against the
unit direction; no tile-local approximation is allowed. The row-wise forward
finalizer streams rows wider than its bounded vector width. No additional
kernel launch, dense expert expansion, host synchronization, or optimizer
dependency is introduced. The multi-tile backward statistics use one extra
FP32 scalar per token; forward no longer allocates/initializes an atomic
squared-norm buffer.

### Regression coverage and interpretation

`tests/test_leviathan_jtok.py` covers zero/epsilon radii, finite surfaces whose
old squares/cubes overflowed, complete/tiled VJPs, finite product coefficients
`1.0`, `1.25`, and `1.5`, and expert cancellation. Those coefficient values
are controlled fixtures with 128 factors, not universal training limits.
The oracle uses an independent FP64 radial/tangential decomposition and is
checked against autograd where the tiny radial term is resolvable. Tests allow
FP32 subnormal underflow only below its minimum representable value.

`tests/test_jtok_route_vjp.py` independently checks the corrected derivative
with zero/tiny routing weights, repeated/empty experts, odd tails, compact VJP,
split projection, and full-graph compilation. These synthetic tests establish
functionality and edge behavior, not pretraining quality or throughput.

The kernel cannot repair an external gradient-norm reduction or optimizer
which squares large finite gradients without scaling. That separate foreach
limitation stays explicitly marked as an expected failure. Nor does this fix
make an already-overflowed product/projection, an unrepresentable gradient, or
a contaminated checkpoint recoverable. A small mixed residual does not imply
small individual experts or small parameter gradients. Numerical correction
is not a promise of better loss, universal NaN immunity, or faster training.

Run the public regressions on the target CUDA environment:

```text
python -m pytest tests/test_leviathan_jtok.py tests/test_jtok_route_vjp.py
```

For a real-data gate, reuse `benchmark/remote_real_10x10_validation.py`: 100
optimizer steps and 100 evaluation batches, strict Triton dispatch, existing
tokenized data, and a requested profile. Keep the full-model source hashes,
logs and traces private. Evaluation from disjoint training rows is a smoke
test, not a held-out quality claim. Short execution cannot establish stability
at the historical late-failure point.

The correction passed 109 distinct CPU/CUDA checks across the numerical,
integration, and route-factorization suites. Added cases include a finite
surface near the FP32 limit whose mathematical norm exceeds that limit,
narrow/streamed rows, and a streamed near-cancelled expert mixture. No known
successful check was repeated solely to rename a parameterized case.

Both variants also completed the real-data 100+100 gate with finite recorded
training and evaluation values and native kernels confirmed in the profiles:

| variant | complete-step compute median | compute steps/s | complete-step E2E median | stable allocated peak | stable reserved peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| JToK | 236.90 ms | 4.221 | 246.92 ms | 3.144 GiB | 19.770 GiB |
| JToK-M | 281.93 ms | 3.547 | 292.01 ms | 3.227 GiB | 20.359 GiB |

Compute includes forward, loss, backward, and optimizer update; E2E also
includes batch preparation. Medians cover the 96 unprofiled stable steps,
excluding cold/profile phases. Reserved memory includes allocator retention
after cold compilation, not just live training tensors. These are full-model
aggregate times/memory only; private component details and full traces are
not published. There is no same-configuration pre-fix control, so these values
do not establish a speedup or memory improvement. The prior throughput targets
are not met by these measurements. The short gate does not establish late-run
stability or downstream quality.

</details>
