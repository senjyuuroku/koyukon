"""Lossless deterministic orthographic projections from canonical representation.

Canonical representation:
- Kanji: Unified CJK 正字 (`SEIIJI_UNI`, NFC-safe, no compatibility ideographs)
- Kana: Modern grammar in 歴史的仮名遣い with small 拗音・促音 (`っ/ゃ/ゅ/ょ`)

From this canonical form, `KOUKI_IVS` and `SOKUON:LARGE` are 100% deterministic
and lossless projections.
"""

from __future__ import annotations

import re
import unicodedata

from seiji_seikana.orthography.kana_tables import (
    SMALL_TO_LARGE_HIRAGANA,
    SMALL_TO_LARGE_KATAKANA,
)
from seiji_seikana.orthography.kanji_tables import SEIIJI_TO_KOUKI_IVS
from seiji_seikana.orthography.profile import KanjiStandard, OrthographyProfile, SokuonMode

_SMALL_TO_LARGE_ALL: dict[str, str] = SMALL_TO_LARGE_HIRAGANA | SMALL_TO_LARGE_KATAKANA

# Ideographic Variation Selectors (U+E0100..U+E01EF) and CJK SVS (U+FE00..U+FE02)
# ONLY after CJK ideographs so emoji variation selectors (❤️ U+FE0F, 1️⃣, ⚠️, ▶️) stay 100% intact!
_IVS_RE = re.compile(
    r"(?<=[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff])"
    r"[\uFE00-\uFE02\U000E0100-\U000E01EF]+"
)


def strip_ivs(text: str) -> str:
    """Remove all Variation Selectors (IVS/VS) and apply NFC normalization.

    NFC also safely maps CJK Compatibility Ideographs (e.g. 神 U+FA19 -> 神 U+795E,
    辶 -> 辶) back to canonical Unified CJK Ideographs.
    """
    return unicodedata.normalize("NFC", _IVS_RE.sub("", text))


# Non-geminate っ/ッ (word-initial like っす or utterance-final glottal stop like あっ！/えっ？)
# stays small; medial geminate っ/ッ (including mixed AIって / 「推し」って) and all other small kana enlarge.
_JP_PRE_SOKUON = re.compile(
    r"[\u3041-\u3096\u30a1-\u30faー\u3400-\u4dbf\u4e00-\u9fff々〆〇A-Za-z0-9Ａ-Ｚａ-ｚ０-９」』）】〉》)]$"
)
_JP_POST_SOKUON = re.compile(r"^[\u3041-\u3096\u30a1-\u30fa\u3400-\u4dbf\u4e00-\u9fff]")
_SLANG_SSU = re.compile(r"^す(?:ね|よ|か|けど|よね|かね|$|[。、！？!?」』\s])")


def project_small_to_large_sokuon(text: str) -> str:
    """Convert small hiragana & katakana to pre-war full-size kana, preserving non-geminate っ/ッ."""
    out: list[str] = []
    n = len(text)
    for i, ch in enumerate(text):
        if ch in ("っ", "ッ"):
            prev_ok = i > 0 and bool(_JP_PRE_SOKUON.search(text[i - 1]))
            next_ok = (i + 1 < n) and bool(_JP_POST_SOKUON.match(text[i + 1]))
            slang_ssu = ch == "っ" and bool(_SLANG_SSU.match(text[i + 1 :]))
            if prev_ok and next_ok and not slang_ssu:
                out.append("つ" if ch == "っ" else "ツ")
            else:
                out.append(ch)
        else:
            out.append(_SMALL_TO_LARGE_ALL.get(ch, ch))
    return "".join(out)


def project_kouki_ivs(text: str) -> str:
    """Apply Moji_Joho Kangxi IVS sequences to Unified 正字 text."""
    clean = strip_ivs(text)
    return "".join(SEIIJI_TO_KOUKI_IVS.get(ch, ch) for ch in clean)


def apply_projections(canonical_text: str, profile: OrthographyProfile) -> str:
    """Apply all deterministic post-projections specified by `profile`."""
    out = strip_ivs(canonical_text)
    if profile.sokuon == SokuonMode.LARGE:
        out = project_small_to_large_sokuon(out)
    if profile.kanji_standard == KanjiStandard.KOUKI_IVS:
        out = project_kouki_ivs(out)
    return out
