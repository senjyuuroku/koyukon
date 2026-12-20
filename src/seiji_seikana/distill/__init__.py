"""Debiased teacher path scoring and calibrated fusion for Phase 2 distillation."""

from seiji_seikana.distill.fusion import (
    FusionWeights,
    copy_index,
    disagreement_weight,
    fit_fusion_weights,
    fuse_logits,
    jsd_bits,
    main_effects,
)
from seiji_seikana.distill.path_scoring import TeacherPathScorer, build_tree

__all__ = [
    "FusionWeights",
    "TeacherPathScorer",
    "build_tree",
    "copy_index",
    "disagreement_weight",
    "fit_fusion_weights",
    "fuse_logits",
    "jsd_bits",
    "main_effects",
]
