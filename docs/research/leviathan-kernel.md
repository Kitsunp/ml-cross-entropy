# What the Leviathan kernel saves

[Token 27](../../assets/leviathan_kernel.svg) · [Native execution](../../assets/leviathan_execution.svg) · [Probe](../../benchmark/leviathan_saved_state.py) · [Model operators](../model-operators-audit.md)

**The five native checkpoints occupy 21.25 MiB.** The probe checked the shapes,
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
| Dense | 21.25 | 92.01 | 6.700 |
| Shared seed with incoming gradient | 21.25 | 91.01 | 6.580 |
| FP16 normalized projection | 13.25 | 76.01 | 6.656 |
| Compact | 21.25 | 92.01 | 4.924 |

One RTX 5070 Ti, Torch 2.14.0+cu132, seed 1729. Three warmups and ten CUDA
event samples per path, with a 39.83 MiB allocated baseline. The peak includes
temporary buffers and gradients. The mode flag was stored on CUDA in this
run. Check `flag_device` when comparing revisions. The comparison against
FP32 uses only the first 17 rows. The largest
relative gradient error across six parameter tensors was 0.01145 or less.
These measurements isolate the generator and its backward pass. They exclude
the decoder, loss and optimizer. The compact route remains opt-in.
