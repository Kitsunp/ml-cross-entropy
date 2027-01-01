# What the Leviathan kernel saves

[Token 27](../../assets/leviathan_kernel.svg) · [Native execution](../../assets/leviathan_execution.svg) · [Probe](../../benchmark/leviathan_saved_state.py) · [Model operators](../model-operators-audit.md)

**The five native checkpoints occupy 21.25 MiB at the shape below.** The probe checked the shapes,
dtypes and distinct backing storages of a real BF16 forward. It also found a
backward error when token and head counts matched. The fix preserves the
forward map.

## Which tensors stay live?

The execution diagram uses $N=4096$ positions, $h=8$ heads, seed width $d=128$,
$G=16$ knots and rank $r=64$. The probe uses output width 512. The default
checkpoint payload in bytes is $N(2d+4hd+8h+2hr)$.

| Saved for backward | Native shape | Expected MiB | Observed MiB |
|---|---|---:|---:|
| BF16 seed | $N\times d$ | 1 | 1 |
| FP32 normalized projection | $h\times N\times d$ | 16 | 16 |
| FP32 mean and inverse standard deviation | Two $h\times N\times 1$ tensors | 0.25 | 0.25 |
| BF16 product modes | $N\times h\times r$ | 4 | 4 |
| **Distinct storage** | | **21.25** | **21.25** |

The [autograd boundary](../../cut_cross_entropy/leviathan/compiler.py) also
retains an 8-byte mode flag. Including references to existing IDs, parameters
and the knot grid raises the retained total to 25,248,072 bytes. Views count
once. Returning the seed to another consumer reuses its storage. The
[CPU reference](../../cut_cross_entropy/leviathan/backward_impl.py) instead
keeps three int64 digits per token and recomputes the modes. Its new storage
was 17.34375 MiB.

The [native forward](../../cut_cross_entropy/leviathan/forward_impl.py) uses
16 MiB of scratch for spline coordinates. Storing every FP32 basis and factor
would require another 256 and 1,024 MiB respectively. These are hypothetical
array sizes. The kernels rebuild them in tiles.

## Why eight tokens changed the gradients

Native modes are token-first. The former backward treated a square $[8,8,64]$
checkpoint as head-first and transposed it. An identity upstream gradient
makes the bug directly observable. For $dE_{nj}=\mathbf{1}[n=j]$ the first
$N$ columns of $dW_{hrj}$ must equal $M_{jhr}$.

Before the fix, the [regression test](../../tests/test_leviathan_mode_layout.py)
found 3,578 wrong entries in both dense and compact projection gradients at
$N=8$. The largest absolute error was 13.375. At $N=9$ both passed. After
the [layout correction](../../cut_cross_entropy/leviathan/backward_kernels.py)
all four comparisons were exact. The full debug reference supplies a basis
and keeps head-first modes. Torch backward recomputes modes without replacing
the caller's checkpoint.

For a random upstream gradient at $N=8$, relative L2 error against the FP32
generator fell from 0.95358 to 0.00521 for the output weights and from
0.98765 to 0.01173 for the codebooks. Forward error stayed at 0.00518.

[![Square token and head axes produce valid shapes but incorrect assignments](../../assets/leviathan_backward.svg)](../../assets/leviathan_backward.svg)

## A spline zero differs from a product zero

[Leviathan §3.1, Eqs. 1–2](https://arxiv.org/html/2601.22040v3#S3.SS1)
uses a learned spline scale and a product of coordinate responses. Here the
spline scale is fixed at $G-1$. For a response $\psi(x)=\sum_g c_g B_g(x)$
with normalized weights $B_g=b_g/\sum_j b_j$, its derivative on the unit grid is

$$
\psi'(x)=\frac{\sum_g (c_g-\psi(x))b'_g(x)}{\sum_j b_j(x)}.
$$

With $c_g=\sin(g)$ the derivative at $x=0$ was 6.18224. Across all 16 knots,
15 half cells and their immediate floating-point neighbors, the largest
absolute difference between [compact derivatives](../../cut_cross_entropy/leviathan/spline_support.py)
and dense FP64 autograd was $5.33\times10^{-15}$.

The product uses sign parity and magnitudes $|\psi|+10^{-9}$. A single zero
factor therefore leaves a small **nonzero** result. Crossing zero flips the
sign discontinuously. Autograd uses the zero subgradient of the absolute value
at zero and treats the sign count as fixed. Three knots with coefficients
$(-1,0,1)$ give $\psi(1/2)=0$ and $\psi'(1/2)=2$. Multiplying by a unit factor
gives slope 2 for the paper's product and a backward value of 0 here.

On GPU, setting the two central coefficients to $-1,+1$ and all remaining
coefficients of that coordinate to zero gave a local
slope near 30 at $x=1/2$. With the other coordinates set to unit factors,
the BF16 output was $9.968\times10^{-10}$ and gradients for the crossing
coordinate's bias and coefficients were zero. Extending the signs to the
outer knots left the same rounded output but produced a bias gradient of
3.734375 on this device. Cancellation near a crossing can change the branch.

**Separate proposal.** To recover the exact product, use $P=\prod_i\psi_i$
and $\partial P/\partial\psi_i=\prod_{j\ne i}\psi_j$ via prefix and suffix
products. This changes both forward and backward. Check single zeros, multiple
zeros, near-zero sign changes and extreme magnitudes against FP64 before
comparing memory, time and held-out CE. The default remains unchanged.

## Reproduce the isolated measurement

~~~bash
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -m benchmark.leviathan_saved_state
OMP_NUM_THREADS=1 python -m benchmark.leviathan_saved_state --device cuda --crossing
OMP_NUM_THREADS=1 python -m benchmark.leviathan_saved_state --device cuda --tokens 8 --repeats 0
python -m pytest -q tests/test_leviathan_mode_layout.py
~~~

Use the checkout root with no `LEV_*` overrides. The CPU command also
reconstructs one realization of token 27. Its two heads sum to $(1,1,0,1)$
within $1.2\times10^{-7}$ in FP32.

| BF16 path | Checkpoints MiB | Additional peak MiB | Median forward + backward ms |
|---|---:|---:|---:|
| Dense | 21.25 | 70.76 | 6.401 |
| Shared seed with incoming gradient | 21.25 | 70.76 | 6.395 |
| FP16 normalized projection | 13.25 | 62.76 | 5.894 |
| Compact | 21.25 | 70.76 | 5.049 |

One RTX 5070 Ti, Torch 2.14.0+cu132, seed 1729. Three warmups and ten CUDA
event samples per path, with a 39.83 MiB allocated baseline. The peak includes
temporary buffers and gradients. The mode flag was stored on the CPU in this
run. Check `flag_device` when comparing revisions. The comparison against
FP32 uses only the first 17 rows. The largest
relative gradient error across six parameter tensors was 0.01145 or less.
These measurements isolate the generator and its backward pass. They exclude
the decoder, loss and optimizer. The compact route remains opt-in.

## What changed at the autograd boundary?

When autograd materialized a zero upstream derivative for every unused checkpoint output, it allocated another 21.25 MiB on this shape. The operator now asks for absent derivatives to remain absent. It also keeps the eight-byte dispatch flag on the host to avoid reading a device scalar during backward. Both changes preserve the five checkpoints themselves.

| Paired measurement | Before | After | Median paired time change |
|---|---:|---:|---:|
| Generator forward and backward, 4,096 positions, 8 pairs | 8.183 ms | 6.982 ms | −14.66% |
| Same measurement with a fence on each iteration | 8.606 ms | 8.151 ms | −5.37% |
| Generator additional peak | 92.01 MiB | 70.76 MiB | — |
| Two-block Transformer, classifier and AdamW, 6 pairs | 7.677 ms | 6.687 ms | −13.38% |
| Total peak in that Transformer | 285.0 MiB | 283.0 MiB | — |

The [generator comparison](../../benchmark/compare_leviathan.py) used revisions `a861879` and `55e5f1a`, 6 warmups, 32 iterations per block, BF16 and a single RTX 5070 Ti. Paired changes ranged from −18.26% to −9.30% for asynchronous blocks and −12.45% to +0.85% with synchronization at every iteration. Reporting host submission alone would overstate the saving because waiting moved to the final fence.

The [Transformer probe](../../benchmark/compare_leviathan_lm.py) used synthetic windows of 8 × 128 IDs, width 512, an 8,192-class head, 6 warmups, 16 asynchronous and 16 fenced updates. It compares the earlier revision with the subsequent working tree, including CCE changes. Initial validation logits matched exactly. Final validation CE differed by at most 0.000448 nats. All six wall-time differences were negative, ranging from −23.33% to −6.81%. Peak allocation depends on which operators overlap. This short synthetic run cannot establish long-term convergence.

## A product-only control

With 4,096 rows of 128 precomputed coordinate factors, a single zero and remaining product −6, the signed-epsilon derivative at zero was 0. [LP2](operator-register.md) returned −6.00000048. The [standalone Triton comparison](../../benchmark/leviathan_product_triton.py) measured 6.197 and 6.202 microseconds for the captured pair of operations, each with 2,105,344 bytes of extra eager peak memory. It already has the factors in memory. Integrating this into the full kernel would require a separate storage or recomputation decision. The shipping operator retains the original convention.
