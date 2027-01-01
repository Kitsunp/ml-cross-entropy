# What the startup notices mean

[Training architecture](architecture.md) · [Losses and masks](loss-operators-audit.md) · [Model operators](model-operators-audit.md) · [Implementation](../cut_cross_entropy/training_notices.py)

The first trainable call that uses an adaptation logs a short explanation. A run using only the default CE path stays quiet. Each line names the change and the comparison to make. For example, `[CCE/leviathan]` explains the fixed spline scale and the behavior at an exact zero. These are static configuration notices. They do not inspect values, sample activations, change weights or add device synchronization.

For a report **before the first batch**, call this once after setting the distributed rank and configuring logging. Pass only the options in your run. The return value can go into an experiment record.

```python
from cut_cross_entropy import report_training_configuration

changes = report_training_configuration("leviathan", "jtokm", "confidence_residual")
```

Automatic logging still works if the trainer omits the call. An explicit report is useful for an exported graph, for masking in a data worker under `no_grad`, or when using a low-level kernel directly. Unknown names raise `ValueError` before any message is written.

## Reading the log

| Notice | Why it matters | Where to check |
|---|---|---|
| `kahan` | The historical name describes filtering and accumulation choices. There is no compensation tensor. | [CCE presets and paper](cce-operator-audit.md) |
| `mile`, `mile_high_gamma` | Compare unfloored entropy and local normalization with the authors' trainer. Exponents above 5 go beyond the main sweep. | [MiLe paper and released code](loss-operators-audit.md#mile-and-tiled-ce) |
| `mile_groups`, `mile_fractional`, `patch_mile` | Separate or interpolated population means change which rows compete. Count valid future labels independently. | [Groups and patches](loss-operators-audit.md#patch-training-and-fractional-groups) |
| `mile_ess` | Projection reduces the spread of weights. A unit floor restores uniform weights. | [Derivation](mile-related-work.md) |
| `target_residual`, `confidence_residual` | F2 and R2 use the observed target. Their detached updates can change calibration. | [PolyLoss relation and fixed points](research/residual-theory.md) |
| `meap`, `patch_schedule` | Fixed corruption counts affect short rows. A schedule expressed in updates needs a data-budget conversion. | [MEAP](loss-operators-audit.md#meap-and-group-masks) · [Patches](patch-training.md) |
| `copy_mile`, `copy_mu`, `copy_patch`, `mu_softcap` | Mixture entropy, pooling, the copy gate and softcapping can change the signal received by the head. | [Copy-Paste](loss-operators-audit.md#copy-paste-sparse-ranking-and-μ) · [Penalties](loss-operators-audit.md#separate-penalties) |
| `leviathan`, `leviathan_fast` | The scale is fixed at G − 1. The signed product uses an epsilon and picks a zero gradient at a zero factor. Fast arithmetic is another choice. | [Worked example and measured crossing](research/leviathan-kernel.md) |
| `jtok`, `jtokm` | The surfaces use continuous coordinates and direct coefficients. Check their initialization. Supply the residual scale and mean balance loss externally for JTok-M. | [JTok and JTok-M](leviathan-jtok.md) |
| `polynorm`, `polynorm_exclusive`, `siamese_post_scale` | RMS changes coefficient units. The exclusive basis and the location of a stream scale matter independently. | [Normalization papers and equations](model-operators-audit.md) |
| `repo_grouped`, `repo_momentum` | Circular averaging ties rotations across groups. A position reset alone does not reset momentum. | [Position encoding](repo-grape-triton.md) |

## Scope

* The Python logger is `cut_cross_entropy.training` at `WARNING`. Its filters and handlers remain under the trainer's control. No global logging or warning policy is changed.
* One notice per name per process. Rank zero emits it, using the initialized process group first, then `RANK` or `SLURM_PROCID`. An unranked worker behaves as an independent process. Set ranks before calling the API. Restarting a job starts a new record.
* Differentiable entry points use autograd state and trainable inputs. The reference generator also checks its module training flag. A differentiable validation call can therefore be the first use of a functional operator. MEAP checks the enabled positive ratio and grad mode. A nonempty patch schedule reports at construction.
* Under `torch.compile` the host can report during graph capture. No logging node is replayed. A precompiled or cached graph can bypass Python altogether. Logging changes neither the detached weight calculation nor the reported validation metric. [Tests](../tests/test_training_notices.py)

Always compare **ordinary validation CE** with the same valid labels and aggregation rule. Train-time weighting, added penalties and top-k diagnostics are separate quantities.
