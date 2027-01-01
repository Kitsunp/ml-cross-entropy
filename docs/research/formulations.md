# MiLe experiment register

A formula can be registered before it has a result. A completed run needs a record of the data, seed, update budget, optimizer, implementation and held-out scores. A proposal alone carries no performance claim.

## Quantities and conventions

Let $H=-\sum_v p_v \log p_v$, $h=H/\log V$, $\ell=-\log p_y$, $q=p_y$, $r=1-q$ and $t$ denote the fraction of the training budget used. Unless explicitly stated, each rule supplies a nonnegative **raw** score $a$. The gradient uses $w=a/\bar a$ detached within the valid population. ESS16 projects these weights as described in the [derivation](../mile-related-work.md). The score used for evaluation is ordinary unweighted cross-entropy. Identical formulas with different execution paths are controls, not independent discoveries.

| ID | Score or change | Question |
|---|---|---|
| CE | $a=1$ | Unweighted baseline. MiLe with γ = 0 and a unit ESS floor are mathematical aliases. |
| M05 | $(1+H)^{1/2}$ | Does a milder power preserve frequent targets? |
| M1 | $1+H$ | Does focus on uncertainty transfer from the published benchmark? |
| M16 | $(1+H)^{16}$ | Deliberately stress concentration. |
| E16 | M16 with ESS/n ≥ 0.8 | Is concentration alone responsible? |
| I05 | $1/\sqrt{1+H}$ | Does gently reversing the context tilt reduce noise? |
| I1 | $1/(1+H)$ | Stronger inverse tilt. |
| C1 | $1+(1-h)$ | Limit the context-only tilt to a twofold ratio. |
| R1 | $1+(1-h)r$ | Boost confident errors. Compare with C1 to isolate label dependence. |
| R2 | $1+2(1-h)r$ | Stronger confident-error weighting. |
| P1 | $1+4q(1-q)$ | Emphasize partially learned labels using only the target probability. |
| Q1 | $1+q$ | Boost probable labels without entropy. |
| Q2 | $1+2q$ | Stronger boost for probable labels. |
| S1 | $1+(H/(1+H))(1-h)$ | Favor intermediate entropy independently of the target. |
| Brier | CE plus $\lambda(1-2q+\sum p_v^2)/2$ | Family of proper-score controls B01 and B1. Requires a vocabulary moment and a different derivative. |
| F05 | $1+0.5r$ | Is a small target residual sufficient without an entropy estimate? |
| F1 | $1+r$ | Remove the entropy gate from R1. |
| F2 | $1+2r$ | Remove the entropy gate from R2. |
| D2 | $1+2r/(1+H)$ | Give confidently wrong rows a reciprocal entropy discount. |
| L2 | $1+2r/(1+\ell)$ | Discount very surprising targets with a target-only proxy. |
| R4 | $1+4(1-h)r$ | Does increasing the interaction persist or spoil calibration? |
| H1 | $1+(1-h)r^2$ | Suppress the boost for already confident correct rows. |
| A2 | $1+2(1-h)r$ at first, then $1$ | Hard handoff from R2 to CE at half the update budget. Registered separately from R2. |
| T1 | $1+(1-t)(u_{M1}-1)$ | Linear return from normalized M1 to CE. Proposal. |
| B01, B1 | Brier with λ = 0.1, 1 | Dense development controls. Neither lowered mean held-out CE at 7,040 steps. |
| PB2 | CE minus $(1-2q+\sum p_v^2)/3$ | Proper-score counterpart to F2 with a distribution-wide correction. Fully differentiated. |
| CA05 | $1+0.5(s_{t-1}-s_{t-2})$, $s_i=\ell_i/(\ell_i+\log V)$ | Redistribute mass to the next prediction after a surprise increase. Reset by window, with zero outside $1\le i\le m-2$. |
| CR05 | $1-0.5(s_{t-1}-s_{t-2})$ | Reverse CA05. Identical mass and ESS on the same logits, opposite timing. |
| CU1 | $2-h$ without dividing by the group mean | Detached raw C1 to isolate the correction in PC1 from simple gradient scaling. |
| PC1 | $(2-h)\ell + H^2/(2\log V)$ | Fully differentiated proper counterpart to CU1. No detached normalization. |
| OR05, ORN05 | $w=1\pm 0.5\,P(r)$ | Hold mean weight and the derivative along the logit scale fixed. Reverse the sign to isolate the effect at identical ESS. |
| OH05 | $w=1+0.5\,P(h)$ | Same projection applied to MiLe's uncertainty signal. |
| OB05 | $w=1+0.5\,P((1-h)r)$ | Same projection applied to the confidence-gated residual. |
| CAL | Fit $\beta$ on a separate calibration segment. Evaluate $\mathrm{CE}(\beta z,y)$ on the remaining segment. | Apply equally to every arm, including CE. An evaluation control only. |
| CT05 | $\ell+0.5\,1_T(y)[-\log p(y\mid T)]$ | Increase within-tail discrimination only. A conditional log score. |
| PT05 | $-a_y\log(a_y p_y/\sum_v a_v p_v)$, $a_v=1+0.5\,1_T(v)$ | Emphasize tail identity and the event of entering the tail with a proper score. |
| ET05 | CE + PT05 − CT05 | Event-only contrast. Retain the original within-group gradient. |
| CW05 | $a_y\ell$ | Remove the inner logit adjustment from PT05. No division by sampled weights. |
| RA05 | $[1+0.5(I-\rho)]\ell$, $I$ indicates a frequent-to-tail transition in the two preceding inputs | Causal question about continuations. Use weight one on the first row. |
| SA05 | RA05 using flags from the preceding batch row, cyclically | Position- and mass-matched shuffled control. |
| MG1, MGN05 | $\ell+\log(1+bq)-\log(1+b)$, $b=1,-0.5$ | An unnormalized reciprocal weight with a constant target margin, two opposite signs. |
| INV2 | $\widehat\eta_v\propto p_v/[1+2(1-p_v)]$ | Fixed idealized F2 link applied at evaluation only. No fitted coefficient. |
| FT23 | $a(q)=3-2q$ up to $q=2/3$, then $1/3+8/(9q)$, unnormalized | [Invertible tangent proposal](target-margin.md). Algebra and FP32 sensitivity checked. No training result. |
| HX125, HXN125 | $w=1\pm(g(x)-\pi)/8$ where $g(x)=1[H_{\rm train}(\mathrm{next}\mid x)\ge2.6]$ | Frozen byte transition estimates from the training windows. $\pi$ is the fraction of high-entropy inputs. [Dense reference](../../benchmark/mile_prefix.py). |
| PX25, PXN25 | $w=0.75,1,1.25$ for the first quarter, middle half and last quarter of a full window, or in reverse | Matched positional controls with mean one and ESS fraction $32/33$. |
| CPµ | $g'=g+x^\top\operatorname{mean}(C)$ | Couple the external copy gate to common classifier shifts. Proposal, with a differentiable mean. |

Target-conditioned scores can distort calibration. The context-only variants also share parameters across contexts. A fixed point at the true conditional distribution in a separate context does not establish equal behavior during training.

The definition of $P$ and the reuse protocol are in [the scale experiment](scale-control.md). For changes to the embedding and its product see [the operator register](operator-register.md).
The [frequency partition experiment](partition.md) separates the mass given to a group from the prediction inside it. Its labels refer to byte frequencies.

## Prior evidence

- [Original MiLe, table 7](https://aclanthology.org/2024.findings-naacl.18.pdf#page=8) reports a slight perplexity advantage at γ = 0.5 and a deficit at γ = 1 on the Pile. Its tokenizer, models, budget and downstream metrics differ from this study.
- [Initial CE, M1, M16 and E16 comparison](../mile-research.md) used 220 and 880 updates, seeds 17, 53 and 91, on the first 90% of Tiny Shakespeare. [24 runs](../../benchmark-results/mile-rtx5070ti/tinyshakespeare.json). These endpoints are development data.
- [Classification check](../mile-ess-toy.md) used CE, M16 and E16 on a synthetic teacher. It tests whether the constraint binds. Repeating it cannot establish language quality.
- [Numerical probes](../mile-research.md#a-failure-with-only-two-tokens) and [performance comparisons](../mile-research.md#matched-measurements) are engineering checks, distinct from quality runs. [Earlier operator experiments](../history/README.md) include changes that were rejected.

## Prospective comparisons

1. **Replication and extension.** Same byte Transformer and split, checkpoints at 220, 880, 1,760 and 3,520 updates. Compare CE, M05, M1, M16 and E16 via the native CCE API. Use identical windows within each seed. Revisit early endpoints only to verify the training trajectory. Partition evaluation by training-byte frequency. A test of γ = 0.5 was missing from the short study.
2. **Screen.** Use a small dense research reference for the candidate scores. Compare only within this engine. Check performance with a fused implementation separately. Screen on development seeds before promoting a rule. Keep negative trials.
3. **Confirmation.** Freeze the selected policy before using new initialization seeds and a second text. Include CE using the same optimizer and masks. Check for loss reversals, throughput and allocated memory separately. Do not promote a default from a single corpus or a timing comparison with noisy sign changes.

After the initial screen R2 looked more promising than P1 and Q1. The second development screen adds F05, F1, F2, D2, L2, R4 and H1 using the same three seeds. These are exploratory comparisons. Reuse the existing CE rows for 3,520 steps. Extend the best controls and candidates to 7,040 updates before confirmation. A2 is planned as a handoff control.

For 7,040 updates, retain CE, M05, M1, F05, F2, R2, D2, H1 and A2. The score for A2 at a checkpoint describes the last completed step. This extension checks whether the gains at 3,520 updates survive another 3,520 updates. Only the development text and seeds are used.

## Frozen confirmation design

Selected after the 7,040-step dense development screen and **before** training the following seeds. The two candidates are R2 and F2. M1 is the original entropy control and CE the reference. See [the derivation](residual-theory.md) for the PolyLoss connection and why PB2 is a separate exploratory control.

* Six paired seeds per text, 109, 163, 227, 281, 347 and 419. The same initialization and windows are used across arms. No seed selection, early stopping or search over checkpoints.
* Native CCE, preset `cce_kahan_full_c`, BF16 autocast, AdamW at 0.001 and weight decay 0.01. One run per arm and seed to 14,080 updates. Score at 220, 880, 1,760, 3,520, 7,040, 10,560 and 14,080. Every update has 16 × 128 targets. The tiny vocabulary (256) is a quality control, not representative of large-head throughput.
* [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) has SHA-256 `86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed`. Use its first 90% for training, rounded down.
* [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories/tree/main) uses the first 9 MiB of `TinyStories-train.txt` followed directly by the first 1 MiB of `TinyStories-valid.txt`. SHA-256 of the concatenation is `cbb5fd6e62dbcc02229fbe206b6dce49936f3ed32dd4c46762cf41b1fa59b802`. The same split rule gives the official train/validation boundary. Windows never cross it. Byte prefixes may cut a story.
* Primary endpoint is **unweighted held-out CE in nats per byte at 14,080 steps**, with 7,040 as the prespecified earlier comparison. Report per-text paired mean differences from CE, per-seed wins, uncertainty and reversals. Only call a gain consistent if it holds on both texts and both budgets. The same six seeds at two checkpoints do not make twelve independent pairs. Shakespeare is previously seen development text. TinyStories is a transfer check.
* Speed and peak device allocation are separate gates against the existing CE and M1 paths at matched shapes and precision. A non-significant timing difference does not prove zero overhead. Preserve existing defaults and record losses or inconclusive evidence. Dense B01, B1 and PB2 use the development seeds only.

## Separate extensions

* CA05, CR05, CU1 and PC1 are a second **development** comparison on the original Tiny Shakespeare split with seeds 17, 53 and 91. Reuse the 7,040-step dense CE trajectory, checkpoint grid and optimizer. Compare CU1 with normalized C1 at the shared endpoints where a C1 result exists. Causal weights reset at the edge of the 128-target model window. No masks or packed documents are supported by that prototype. Keep these tests separate from the locked R2/F2 comparison.
* **Subword transfer.** Before scoring any subword runs, fix CE, M1, F2 and R2. Use the first training shard and official validation split of [WikiText-103 raw v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1). Learn a byte BPE vocabulary of 8,192 on the first 100,000 training rows only. Concatenate row encodings in order, with no synthetic separator. Hold back the test split.
* Train a four-layer causal Transformer of width 256, four attention heads and untied input/output weights, 4 × 256 targets per update, using nonoverlapping target windows without replacement. AdamW with weight decay 0.1 on all parameters, linear warmup to 0.0006 over 440 steps then cosine decay to 0.00006 at 28,160 updates. Native `cce_kahan_full_c`, BF16 autocast. Six paired seeds 487, 541, 607, 661, 719 and 787. Primary endpoint is ordinary FP32 validation CE in nats per **subword** at 28,160 updates. Also record 880, 3,520, 7,040, 14,080 and 21,120. The changed model, tokenization, schedule and domain form one combined transfer test. This experiment cannot isolate their individual effects.
