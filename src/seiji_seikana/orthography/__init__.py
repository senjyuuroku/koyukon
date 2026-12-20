"""Orthography core package."""

from seiji_seikana.orthography.profile import (
    PRESETS,
    PROFILE_RELAXED,
    PROFILE_STANDARD,
    PROFILE_STRICT_PREWAR,
    JionMode,
    KakikaeMode,
    KanjiStandard,
    MazegakiMode,
    OrthographyProfile,
    SokuonMode,
    YouMode,
)
from seiji_seikana.orthography.projections import (
    apply_projections,
    project_kouki_ivs,
    project_small_to_large_sokuon,
    strip_ivs,
)
from seiji_seikana.orthography.reverse import modernize_kana, modernize_kanji, seiji_to_modern

__all__ = [
    "PRESETS",
    "PROFILE_RELAXED",
    "PROFILE_STANDARD",
    "PROFILE_STRICT_PREWAR",
    "JionMode",
    "KakikaeMode",
    "KanjiStandard",
    "MazegakiMode",
    "OrthographyProfile",
    "SokuonMode",
    "YouMode",
    "apply_projections",
    "modernize_kana",
    "modernize_kanji",
    "project_kouki_ivs",
    "project_small_to_large_sokuon",
    "seiji_to_modern",
    "strip_ivs",
]
