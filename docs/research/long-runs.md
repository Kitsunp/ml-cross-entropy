# When does ordinary CE win?

[Formula register](formulations.md) · [Two-row example](../../assets/mile_residual.svg) · [Gradient bias](residual-theory.md) · [Results](../../benchmark-results/mile-long/)

**Keep CE as the default.** Confidence-dependent weighting helped in the higher-repetition byte experiments. The advantage failed to transfer to the larger TinyStories training prefix. A separate calibration experiment explains part of the reversal.

## Paired native confirmation

The [design](formulations.md#frozen-confirmation-design) fixed the arms, seeds and endpoints before training. Every row below uses the same six initializations and training windows as its CE control. Each model trains for 14,080 steps with 2,048 targets per step. Scores are ordinary unweighted validation CE in nats per byte. Lower is better. Each interval uses all $6^6$ ordered bootstrap resamples of the paired differences between seeds. It describes variation across those seeds on a fixed text. The same runs supply the earlier checkpoints.

| Text | Rule | CE at 14,080 | Δ at 7,040 | Δ at 14,080 | Descriptive 95% interval at 14,080 | Wins |
|---|---|---:|---:|---:|---:|---:|
| Tiny Shakespeare | CE | 1.618632 | 0 | 0 | — | — |
| | M1 | 1.615366 | −0.005573 | −0.003266 | [−0.009840, +0.002842] | 5/6 |
| | F2 | 1.595864 | −0.013269 | −0.022768 | [−0.028593, −0.016944] | 6/6 |
| | R2 | 1.599004 | −0.008805 | −0.019628 | [−0.026191, −0.013263] | 6/6 |
| TinyStories | CE | 0.987231 | 0 | 0 | — | — |
| | M1 | 0.991701 | +0.002755 | +0.004470 | [+0.001267, +0.008224] | 0/6 |
| | F2 | 0.996501 | +0.010772 | +0.009270 | [+0.006361, +0.011845] | 0/6 |
| | R2 | 0.994711 | +0.008997 | +0.007480 | [+0.005497, +0.009152] | 0/6 |

On Shakespeare, F2 was **worse** by 0.014345 at step 880, then better by 0.011013 at 1,760. Short runs would have led to a different decision. On TinyStories neither F2 nor R2 beat CE on any seed at either registered long endpoint. F2 and R2 use the target, unlike the entropy-based [original MiLe study](https://aclanthology.org/2024.findings-naacl.18/). Its models, corpus and evaluation differ.

### Where the gap comes from

Split byte types by training frequency. The first group covers at least 80% of the training mass. Multiply each group's conditional change in CE by its actual share of validation targets. The contributions add to the total up to rounding.

| F2 at 14,080 | Frequent contribution | Other bytes | Net ΔCE |
|---|---:|---:|---:|
| Shakespeare | +0.001213 | −0.023982 | −0.022768 |
| TinyStories | +0.016979 | −0.007709 | +0.009270 |

Both texts improved on less frequent targets. The cost on frequent targets reversed the overall result. This does not distinguish predicting the group from distinguishing bytes inside it. The [partition study](partition.md) measures those components separately.

[All 48 runs](../../benchmark-results/mile-long/confirmation/trials.csv) · [Seven checkpoints](../../benchmark-results/mile-long/confirmation/frequency_summary.csv) · [Individual frequency bands](../../benchmark-results/mile-long/confirmation/frequency_bins.csv)

## Separate calibration and exposure experiment

The 72 dense training runs use three development seeds, eight arms and three text settings. [Protocol 3](scale-control.md) fits a single inverse temperature per model using only the first quarter of the validation segment. Each model, including CE, is evaluated on the same remaining suffix, with a fresh context. Values are paired deltas from CE on **that suffix**, at 14,080 updates. Do not subtract these scores from the native whole-text means above.

| Setting | Training bytes | F2 raw | F2 scaled | R2 raw | R2 scaled |
|---|---:|---:|---:|---:|---:|
| Shakespeare | 1,003,854 | −0.01138 | +0.01134 | −0.02359 | −0.00184 |
| TinyStories short | 1,003,854 | −0.00912 | +0.00347 | −0.01117 | +0.00108 |
| TinyStories full | 9,437,184 | +0.01164 | +0.00544 | +0.01385 | +0.00911 |

Both short training sets receive about 28.7 targets per training byte on average, compared with 3.06 for the full prefix. The sampler uses overlapping windows. Shortening the prefix changes both exposure and content. Keep that distinction when interpreting the result.

The fitted inverse temperature of CE was 0.864 on Shakespeare, 0.882 on short stories and 1.009 on the full training prefix. F2 shifted these to 0.964, 1.004 and 1.152. A temperature below one softens logits. F2 already tends to soften predictions, which can help an overconfident model. Positive temperatures preserve rankings. The remaining differences after calibration are evidence that global scale alone cannot explain the whole result. Among the four projected rules, none improves the raw full validation mean in all three settings.

[Calibration per seed](../../benchmark-results/mile-long/calibration/temperature_seeds.csv) · [All scores and confidence gaps](../../benchmark-results/mile-long/calibration/temperature_summary.csv) · [Earlier screening results](../../benchmark-results/mile-long/development/final.csv)

## Reproduction and scope

Use the files and hashes in the [register](formulations.md). Run the native study from revision `c514ca7` and the temperature protocol from `ea66794` to recover the measured source fingerprints. The table builders live in the latest checkout. Start from the repository root with a local corpus and a separate results directory for each protocol. A rerun of a CUDA reduction need not reproduce every bit.

~~~sh
export PYTHONPATH=. OMP_NUM_THREADS=2 CCE_AUTOTUNE=0 CCE_FORWARD_REDUCTION=auto
# Run once per text. Set CORPUS to the appropriate byte file.
python benchmark/mile_study.py "$CORPUS" --out confirmation --engine cce \
  --arms CE M1 F2 R2 --seeds 109 163 227 281 347 419 \
  --steps 14080 --at 220 880 1760 3520 7040 10560
# Run for both full texts, then once more with --train-prefix 1003854 on stories.
python benchmark/mile_study.py "$CORPUS" --out calibration --engine dense \
  --arms CE M1 F2 R2 OR05 ORN05 OH05 OB05 --temperature \
  --seeds 17 53 91 --steps 14080 --at 7040
# Use the reporting scripts on the collected directories.
python scripts/summarize_mile_frequency.py confirmation --out tables
python scripts/summarize_mile_temperature.py calibration --out tables --complete
~~~

The separate development register contains 126 runs across several code revisions. Its `mixed_source` column flags exploratory comparisons reusing a prior control. Do not count repeated checkpoints or an alias of CE as independent evidence. These quality runs do not establish throughput, memory parity or performance at LLM scale.
