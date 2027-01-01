"""One-time explanations of intentional departures from the published recipes.

Only immutable names reach this module. It never inspects training tensors or
synchronizes devices. See docs/training-notices.md for the sources and scope.
"""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from threading import Lock

import torch

_LOG = logging.getLogger("cut_cross_entropy.training")
_LOCK = Lock()
_REPORTED: set[str] = set()
_MESSAGES = {
    "mile": (
        "MiLe uses unfloored entropy and a mean over local valid targets. The authors' "
        "trainer floors class probabilities and averages inverse normalizers across ranks."
    ),
    "mile_high_gamma": (
        "This exponent exceeds the MiLe paper's main sweep (up to 5). "
        "Check concentration and compare unweighted validation CE."
    ),
    "mile_groups": (
        "MiLe normalizes masked and unmasked inputs separately. Each group keeps "
        "its share of valid targets, unlike the original single population."
    ),
    "mile_fractional": (
        "This extension mixes two MiLe normalizers by the fraction of corrupted "
        "inputs in each row. Count future target slots separately."
    ),
    "mile_ess": (
        "The ESS floor pulls detached MiLe weights towards one when they concentrate. "
        "It bounds weight dispersion, not gradient norms."
    ),
    "target_residual": (
        "F2 replaces MiLe entropy with 1 + 2(1 - p_y). The observed label now affects "
        "the detached weight. Monitor unweighted CE and calibration."
    ),
    "confidence_residual": (
        "R2 replaces MiLe's uncertainty boost with 1 + 2(1 - H/log V)(1 - p_y). "
        "It emphasizes confident errors. Monitor unweighted CE and calibration."
    ),
    "patch_schedule": (
        "The patch schedule counts optimizer updates. The paper counts data. "
        "Convert the fraction using actual tokens per update."
    ),
    "patch_mile": (
        "Patch MiLe gives one entropy score to all valid next-patch targets in a row. "
        "Report patch and final token CE separately."
    ),
    "copy_mile": (
        "Copy-Paste originally trains with mixture CE. Here detached mixture entropy "
        "changes row weights. Measure unweighted mixture CE too."
    ),
    "copy_mu": (
        "The classifier mean penalty is an extension to Copy-Paste. A common vocabulary "
        "logit shift can change the copy gate even when softmax is unchanged."
    ),
    "copy_patch": (
        "Pooled Copy-Paste shares a key across each patch. Only expose observed IDs "
        "and exclude masked inputs from the pointer."
    ),
    "mu_softcap": (
        "Softcapping breaks the common-shift invariance of ordinary softmax. "
        "Compare the classifier mean penalty with and without softcapping."
    ),
    "kahan": (
        "The cce_kahan presets select filtering and accumulation policies. "
        "They do not perform compensated Kahan summation. Use cce_exact to disable filtering."
    ),
    "leviathan": (
        "Leviathan fixes spline scale at G - 1 instead of learning it. Its signed "
        "product adds 1e-9 to each magnitude and takes zero derivative at an exact zero."
    ),
    "leviathan_fast": (
        "Leviathan fast uses approximate arithmetic. Compare embeddings and gradients "
        "against the exact kernel for the same weights."
    ),
    "jtok": (
        "JTok uses spline-generated modulation from continuous coordinates in place "
        "of the paper's token-indexed tables. Supply direct coefficients near one. "
        "Many factors near zero can erase the spline gradient."
    ),
    "jtokm": (
        "JTok-M generates expert surfaces from continuous coordinates in place of "
        "token tables. Use direct coefficients near one, pass residual scale "
        "1/sqrt(2L) explicitly and average balance loss over layers."
    ),
    "polynorm": (
        "PolyNorm uses RMS normalization for each power. The paper uses the Euclidean "
        "norm. Account for sqrt(hidden width) when transferring coefficients."
    ),
    "polynorm_exclusive": (
        "Exclusive PolyNorm removes part of the linear projection from higher powers "
        "and renormalizes them. This changes the original basis."
    ),
    "siamese_post_scale": (
        "SiameseNorm post_scale multiplies the mixed input. The paper's depth scale "
        "acts on the stream update in the surrounding block."
    ),
    "repo_grouped": (
        "REPO-GRAPE shares key rotations via a circular mean across query groups. "
        "Near cancellation it uses the identity rotation."
    ),
    "repo_momentum": (
        "REPO-GRAPE momentum uses the preceding row even after a position reset. "
        "Disable momentum or split independent packed sequences."
    ),
    "meap": (
        "MEAP selects a fixed count per eligible sequence, at least one for a positive "
        "ratio. Short rows can exceed the requested rate. The SFT schedule is external."
    ),
}


def _is_primary() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")) in ("", "0", "-1")


@lru_cache(maxsize=128)
def _log_once(*features: str) -> None:
    if not _is_primary():
        return
    with _LOCK:
        fresh = tuple(key for key in dict.fromkeys(features) if key not in _REPORTED)
        _REPORTED.update(fresh)
    if fresh:
        _LOG.warning("%s", "\n".join(f"[CCE/{key}] {_MESSAGES[key]}" for key in fresh))


@torch.compiler.assume_constant_result
def _announce(*features: str) -> None:
    # The result is always None. On graph capture the host-only notice can
    # run at trace time. No logging operation belongs in the training graph.
    _log_once(*features)


def report_training_configuration(*features: str) -> tuple[str, ...]:
    """Report known adaptations before graph capture, returning their explanations.

    Example: report_training_configuration("leviathan", "jtokm", "confidence_residual").
    The explicit call is useful for precompiled graphs and external trainers.
    Repeated calls are silent for already reported features in this process.
    """
    unique = tuple(dict.fromkeys(features))
    for key in unique:
        if key not in _MESSAGES:
            raise ValueError(f"Unknown training feature {key!r}. See docs/training-notices.md.")
    _announce(*unique)
    return tuple(_MESSAGES[key] for key in unique)


def _announce_mile(
    rule: str,
    gamma: float,
    ess: float,
    grouped: bool,
    fractional: bool = False,
    patch: bool = False,
) -> None:
    features = ("mile",) if rule == "entropy" and gamma != 0 and ess != 1 else ()
    if rule != "entropy":
        features += (rule,)
    if gamma > 5 and ess != 1:
        features += ("mile_high_gamma",)
    if ess > 0 and gamma != 0:
        features += ("mile_ess",)
    if gamma != 0 and ess != 1:
        if grouped:
            features += ("mile_groups",)
        if fractional:
            features += ("mile_fractional",)
        if patch:
            features += ("patch_mile",)
    if features:
        _announce(*features)
