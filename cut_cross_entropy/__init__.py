# Copyright (C) 2024 Apple Inc. All Rights Reserved.
from cut_cross_entropy.cce_utils import SUPPORTED_TOPK, LinearCrossEntropyImpl
from cut_cross_entropy.linear_cross_entropy import (
    LinearCrossEntropy,
    linear_cross_entropy,
)
from cut_cross_entropy.meap import (
    MEAPEmbeddingOverride,
    apply_meap_embedding_override,
    meap_attention_diagnostics,
    meap_mask_inputs,
)
from cut_cross_entropy.metrics import finalize_lm_metrics
from cut_cross_entropy.mile import linear_mile_loss
from cut_cross_entropy.patch import PatchTrainingPhase, PatchTrainingSchedule, pool_patch_inputs
from cut_cross_entropy.training_notices import report_training_configuration
from cut_cross_entropy.vocab_parallel import VocabParallelOptions

__all__ = [
    "SUPPORTED_TOPK",
    "LinearCrossEntropy",
    "LinearCrossEntropyImpl",
    "linear_cross_entropy",
    "linear_mile_loss",
    "finalize_lm_metrics",
    "report_training_configuration",
    "MEAPEmbeddingOverride",
    "apply_meap_embedding_override",
    "meap_attention_diagnostics",
    "meap_mask_inputs",
    "PatchTrainingPhase",
    "PatchTrainingSchedule",
    "pool_patch_inputs",
    "VocabParallelOptions",
]


__version__ = "25.9.3"


def __getattr__(name):
    """Load the CUDA-only Copy-Paste extension only when requested."""
    if name == "copy_paste_loss":
        from cut_cross_entropy.copy_paste import copy_paste_loss

        return copy_paste_loss
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
