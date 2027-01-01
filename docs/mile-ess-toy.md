# When does the MiLe ESS floor change training?

In this synthetic classification control, the floor activated in **267 of 288
easy-group batches** and **0 of 288 hard-group batches**. Projected MiLe
reduced held-out cross-entropy relative to high-exponent MiLe in all three
seeds. Ordinary CE had the lowest validation loss in each run.

## Paired results

Validation uses unweighted CE in nats per example after the final update.
The group columns average the three seeds. Easy examples make up 75% of
each split, so overall CE weights the groups 3 to 1.

| Objective | Seed 17 | Seed 53 | Seed 91 | Mean | Easy | Hard |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CE | 1.44076 | 1.46969 | 1.45423 | 1.45489 | 1.2757 | 1.9925 |
| MiLe, γ = 16 | 1.47413 | 1.52130 | 1.49071 | 1.49538 | 1.3276 | 1.9989 |
| MiLe, γ = 16, ρ = 0.8 | 1.44146 | 1.47350 | 1.45629 | 1.45708 | 1.2784 | 1.9931 |

The next table averages training diagnostics over batches and seeds. Peak
weight means the maximum within a group, averaged over updates.

| Objective | Group | ESS/n before | ESS/n applied | Peak weight | Floor active |
| --- | --- | ---: | ---: | ---: | ---: |
| CE | Both | 1.000 | 1.000 | 1.00 | Off |
| MiLe | Easy | 0.390 | 0.390 | 7.22 | Off |
| MiLe | Hard | 0.957 | 0.957 | 1.31 | Off |
| Projected MiLe | Easy | 0.394 | 0.810 | 3.05 | 267/288 |
| Projected MiLe | Hard | 0.959 | 0.959 | 1.30 | 0/288 |

Before each update, the script recovers weights by dividing each weighted
loss by its positive CE. It computes the unprojected weights on the **same
classifier** to identify when $\operatorname{ESS}/n=\bar w^2/\overline{w^2}$
falls below ρ. It checks each applied group mean against one and each ESS
fraction against its floor with tolerance $10^{-5}$. The hard group had
higher CE but more uniform weights. The floor responds to concentration
within each group.

## Reproduce

Run [the CPU script](../benchmark/mile_ess_toy.py) from the checkout root.
The recorded run used WSL and PyTorch 2.14.0+cu132 with one CPU thread.

```sh
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  PYTHONPATH=. python3 -B benchmark/mile_ess_toy.py
```

For each seed, a random eight-class linear teacher with unit-norm rows
samples labels from its softmax. The 12 Gaussian features have standard
deviation 2 for 96 easy examples and 0.5 for 32 hard examples per batch.
Smaller logits give less predictable labels. All arms share a zero
initialization, 96 batches, and 4,096 fresh validation examples. Each arm
uses `linear_mile_loss` and SGD with learning rate 0.3. CE uses γ = 0.

The high exponent deliberately stresses concentration. Three seeds and one
teacher distribution provide a narrow check of the
[projection rule](mile-research.md). They cannot establish a preferred
exponent, a language-model quality gain, or production throughput.
