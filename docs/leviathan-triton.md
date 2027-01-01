# Leviathan Triton integration

[Token 27 from digits to embedding](../assets/leviathan_kernel.svg) · [Saved tensors](../assets/leviathan_execution.svg) · [Gradient layout](../assets/leviathan_backward.svg) · [Kernel measurements](research/leviathan-kernel.md)

This repository contains an optional `cut_cross_entropy.leviathan` package.
It adds the Triton LEV embedding kernel without copying NeoLLM's transformer
model or changing the existing CCE implementation.

The integration has three entry points:

- `LeviathanEmbedding` is a small consumer for tests and model integration.
- `LeviathanForCausalLM` demonstrates the LEV embedding plus the existing
  `linear_cross_entropy` loss.
- `replace_leviathan_generator` creates a state-dict-compatible adapter for a
  model that already owns `model.token_generator`. Install it **before** creating
  the optimizer, wrapping with FSDP or compiling. The first replacement creates
  new parameter objects, even though their state-dict names stay the same.

On CUDA, supported BF16 configurations use the Triton forward/backward path.
The [NeoLLM adapter](../cut_cross_entropy/leviathan/neollm.py) keeps its
original forward on CPU, with unsupported configurations or when disabled.
The [compiler boundary](../cut_cross_entropy/leviathan/compiler.py) can use a
differentiable reference with the supplied parameters and `knot_grid` for
unsupported metadata. It propagates runtime launch failures. Compact spline
and observed training runs require native checkpoints at that boundary.
When gradients are disabled—or all generator parameters are frozen—a separate
CUDA boundary runs the forward with `save_intermediates=False` and avoids
allocating the training checkpoints.

The package does not set `torch._dynamo.config.capture_dynamic_output_shape_ops`
or any other global Dynamo/`torch.compile` option. The LEV custom-op boundary
has one graph and zero breaks under the default Dynamo configuration. The
compact CCE consumer can still report a break at CCE's pre-existing
`cut_cross_entropy.cce_forward` dynamic-output operator; this integration does
not enable a config flag or modify that CCE operator.

## How one ID becomes an embedding

[![Worked example with codebooks, quadratic splines and two projected heads](../assets/leviathan_kernel.svg)](../assets/leviathan_kernel.svg)

**Paper and implementation.** The [original LEV equations, §3.1](https://arxiv.org/pdf/2601.22040#page=3) give each coordinate a learned spline scale. The [local generator](../cut_cross_entropy/leviathan/core.py) uses a fixed distance multiplier of `num_knots - 1`. It learns the projections, normalization and spline coefficients. Its signed product also adds an epsilon. Use the [separate JTok figure](leviathan-jtok.md) only when the model reuses the seed.

<details>
<summary>Reproduce ID 27, including the two output matrices</summary>

The three codebooks have four rows each. ID 27 selects rows 1, 2 and 3 in order. Their sum is the two-dimensional seed $[1,-1]$. For the example, make the head projections zero and keep zero LayerNorm biases, so all coordinates equal 0.5. The three normalized quadratic basis values are $[1/8,3/4,1/8]$.

For the first mode in head A, use coefficients $[1,1.4,1]$ for coordinate 1 and constant 0.8 for coordinate 2. The product is approximately 1.04. For mode 2, use constants 1 and 0.6. Head B uses constant factors yielding 1 and 0.5. The output matrices below make both contributions in panel (c) explicit.

$$
W_A=\begin{bmatrix}1&0&1&0\\0&1&0&1\end{bmatrix},\qquad
W_B=\begin{bmatrix}-0.04&0&-1.04&0\\0&0.8&0&0.8\end{bmatrix}.
$$

The final vector is $[1,1,0,1]$ to the precision shown. The [example test](../tests/test_leviathan_diagram.py) runs the actual reference generator. The small example uses the reference, while the next diagram describes a larger native geometry.

</details>

## What survives the forward pass

[![Triton forward tiles, checkpoint sizes and recomputed spline derivatives](../assets/leviathan_execution.svg)](../assets/leviathan_execution.svg)

<details>
<summary>Where the 21.25 MiB come from</summary>

For $N$ valid inputs, $h$ heads, seed width $d$ and rank $r$, the five illustrated [saved buffers](../cut_cross_entropy/leviathan/forward_impl.py) occupy $2Nd+4hNd+8hN+2Nhr$ bytes with default checkpoint types. For $N=4096$, $h=8$, $d=128$ and $r=64$, this gives 21.25 MiB. IDs, parameter references, flags, output, forward scratch, gradients and allocator reserve are outside this sum.

The [fused backward](../cut_cross_entropy/leviathan/backward_dot_kernels.py) rebuilds the basis and factors in tiles. The 256 and 1,024 MiB values show what full dense FP32 arrays of those shapes would occupy. No measured speed or memory saving is inferred from those sizes. A masked input sends its embedding gradient to the mask vector. The optional JTok route can still contribute to the shared seed gradient.

</details>

## SM120 tensor-core specialization

The scalar implementation computes the spline basis, `phi`, and `dphi` once in
the chain kernel and recomputes them in the dDelta reduction. The SM120
specialization maps the knot-by-rank contractions to `tl.dot` and fuses
chain+dDelta. The basis and gradient factors stay live within the CTA; they
are not materialized in HBM and are not recomputed by a second kernel.

Automatic dispatch is intentionally narrow. It selects the specialization
only on CUDA compute capability 12.0 or newer for the validated production
geometry `d_seed=128`, `num_knots=16`, and `krank=64`. Other architectures and
geometries retain the deterministic scalar kernels. No public API flag or
global `torch.compile` setting is added. `LEV_DOT=0/1` remains a
developer-only A/B override.

### MEAP isolation and backward numerics

The MEAP embedding replaces the LEV output for its reserved token ID. LEV
therefore stores a zero product mode for that row, with the exponent input
masked before `exp`; invalid values in a discarded row cannot reach the output
projection's weight-gradient GEMM. Backward also neutralizes that row's
recomputed spline factor, layer-normalization intermediates, and seed used by
the projection-gradient GEMM. The shared seed itself remains unchanged for
JTok/JTok-M, including its separate incoming gradient. The MEAP embedding
continues to receive its own gradient. The reference MEAP path applies the
same exclusion before evaluating the tensor product.

The dense spline backward subtracts the first knot's contracted gradient
before applying the normalized-basis derivative. Partition of unity makes
this algebraically equivalent for valid coordinates, while a constant spline
now gives an exact zero coordinate derivative in finite arithmetic. The
implementation's existing sign/parity product includes an epsilon in each
factor: at a factor of exactly zero the Triton backward follows PyTorch's
`abs` gradient convention and returns zero for that factor. This convention is
not the derivative of an exact product at its zero and does not introduce a
bound on the modes. Large *unmasked* products can still grow or overflow.

For long-token workloads the fused backward uses `BLOCK_M=128`,
`BLOCK_D=1`, `BLOCK_R=64`, four warps, and one software stage. Short inputs
keep `BLOCK_M=32`. In the [forward launcher](../cut_cross_entropy/leviathan/forward_impl.py),
the dot path uses a fused gather by default for seed widths up to 128.
That path uses one head group and eight warps. With a separate gather,
the split-head policy can select four warps. The
[shared-seed entry point](leviathan-jtok.md) explicitly requests fusion when
supported. Earlier launch comparisons below describe their original settings.

The backward keeps `dM` and `M` independent and multiplies them after loading
both as FP32. An in-place BF16 premultiplication was slightly faster in an
isolated dDelta profile but produced no measurable end-to-end gain on RTX 5090
and increased relative gradient error from roughly 0.03--0.07% to
0.24--0.30%. It is therefore disabled by default. `LEV_PREMUL_DMM=1` remains
available only for developer diagnostics and does not affect the reference
fallback or public API.

The dot operations use `input_precision="ieee"` for the spline chain. The
surrounding model keeps its normal precision policy; the measurements below
used `torch.set_float32_matmul_precision("high")`, BF16 model representation,
and FP32 optimizer masters.

### Prior SM120 kernel measurements

The first optimization stage was measured on an RTX 5070 Ti with a 10 GB test
cap. At `D=2048, N=4096`, the candidate-only profile was approximately 1.1 ms
forward, 3.0 ms backward, and 0.14 GB peak, with one synchronization event and
no N-scaled dDelta workspace. Splitting the forward grid by head reduced its
kernel from about 0.925 to 0.776 ms without adding a persistent buffer. Hoisting
the token-block `dM` and `M` loads out of the seed loop improved backward or
forward+backward medians by roughly 4--14% across four tested shapes, with
unchanged 0.115/0.142/0.333/0.435 GB peaks. Those measurements established the
geometry and liveness design; the RTX 5090 work below validates the second
stage inside the full training graph.

## RTX 5090 full-training measurement

The end-to-end integration measurement used the complete training step rather
than a Leviathan-only microbenchmark: 12 transformer layers, batch 64,
sequence length 512, 32,768 tokens/step, MXFP8 TorchAO linears, BF16 model
representation, CCE, MEAP, MiLe, mu-loss, TWEO/NITP, the fused gradient
stabilizer, AdEMAMix FP32 optimizer masters, `torch.compile`, and matmul
precision `high`. Only the Leviathan kernel route changed between the first
two rows.

| Embedding route | steps/s | GPU ms/step | forward ms | backward ms | peak allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Leviathan scalar control | 4.206 | 237.71 | 58.02 | 167.58 | 2.798 GB |
| Leviathan SM120 automatic | **5.727** | **174.58** | **45.86** | **116.63** | 2.798 GB |
| Dense embedding control | 6.042 | 165.47 | 42.93 | 106.64 | 3.154 GB |

The specialization improves Leviathan throughput by 36.2% and reduces its
gap to the dense control from 72.24 to 9.11 ms/step. It does not increase
allocated peak memory and recorded zero allocation retries and zero OOMs.
At batch 32 and sequence length 512, the automatic route measured 10.094
steps/s (165,377 tokens/s) and 2.250 GB peak allocated. Compiling that new
shape under max-autotune took 491.8 seconds; compilation time is excluded from
steady-state throughput.

These figures describe an external full-model integration and are not
presented as a standalone repository benchmark. The repository-owned harness
below reproduces the kernel-level numerical and latency comparison without
requiring that model:

```bash
python benchmark/leviathan_backward_compare.py \
  --tokens 31 257 4096 32768 \
  --warmup 2 \
  --steps 5 \
  --include-reference
```

The harness fixes the seed, keeps BF16 parameters and activations, uses FP32
reductions and matmul precision `high`, compares every trainable gradient, and
reports non-finite counts, cosine similarity, relative L2 error, and latency.
The automatic-dispatch regression can be run independently with:

```bash
pytest tests/test_leviathan_runtime_policy.py -q
```
