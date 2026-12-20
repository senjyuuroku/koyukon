"""Orthographic profile specification and control-token encoding."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict


class KanjiStandard(StrEnum):
    """Target kanji glyph standard."""

    SEIIJI_UNI = "seiiji_uni"  # NFC-safe Unified CJK 正字 (國, 學, 體, 舊, 鷗, 麴)
    KOUKI_IVS = "kouki_ivs"  # Kangxi dictionary glyphs via Moji_Joho IVS (神󠄁, 社󠄁, 海󠄁)


class KakikaeMode(StrEnum):
    """Handling of post-war 同音の漢字による書きかえ."""

    OFF = "off"  # Glyph-level 正字 + merged-kanji splits (弁→辨/瓣/辯) only
    STANDARD = "standard"  # Common scholarly restorations (聯絡, 編輯, 智的, 綜合, 障礙, 車輛)
    STRICT = "strict"  # Pre-war print restorations (飜譯, 叛亂, 膨脹, 洗滌, 顚覆, 意嚮, etc.)


class MazegakiMode(StrEnum):
    """Restoration of kana-mixed compounds (交ぜ書き, e.g. 改ざん→改竄)."""

    OFF = "off"
    ON = "on"


class SokuonMode(StrEnum):
    """Small vs full-size 拗音・促音 in historical kana output."""

    SMALL = "small"  # Canonical: 言って, とうきゃう, ちゃうど (post-war literary 正仮名)
    LARGE = "large"  # Pre-war print: 言つて, とうきやう, ちやうど


class JionMode(StrEnum):
    """Application of 字音仮名遣い to kana-written Sino-Japanese words / furigana."""

    OFF = "off"  # Wago historical kana only
    ON = "on"  # Full 字音仮名遣い (てふてふ, ぢしん, くわじ, ぐわいこく, とうきゃう)


class YouMode(StrEnum):
    """Handling of modern 一段/カ変/サ変 volitional 〜よう (食べよう, 来よう, しよう)."""

    CONSERVATIVE = "conservative"  # Keep 食べよう / 來よう / しよう (scholarly modern 正仮名)
    YAU = "yau"  # Analogical 食べやう / 來やう / しやう (rare archaicized convention)


class OrthographyProfile(BaseModel):
    """Complete, reproducible specification of target 正字・正仮名 orthography."""

    model_config = ConfigDict(frozen=True)

    kanji_standard: KanjiStandard = KanjiStandard.SEIIJI_UNI
    kakikae: KakikaeMode = KakikaeMode.STANDARD
    mazegaki: MazegakiMode = MazegakiMode.OFF
    sokuon: SokuonMode = SokuonMode.SMALL
    jion: JionMode = JionMode.ON
    you: YouMode = YouMode.CONSERVATIVE

    def to_control_tokens(self) -> str:
        """Encode model-conditioned axes as deterministic control tokens.

        Note: `kanji_standard=KOUKI_IVS` and `sokuon=LARGE` are deterministic
        post-projections from the canonical representation, so the neural model
        does not need separate conditioning for them.
        """
        return (
            f"[KAKIKAE:{self.kakikae.value.upper()}]"
            f"[MAZE:{self.mazegaki.value.upper()}]"
            f"[JION:{self.jion.value.upper()}]"
            f"[YOU:{self.you.value.upper()}]"
        )


# Standard named presets
PROFILE_STANDARD = OrthographyProfile(
    kanji_standard=KanjiStandard.SEIIJI_UNI,
    kakikae=KakikaeMode.STANDARD,
    mazegaki=MazegakiMode.OFF,
    sokuon=SokuonMode.SMALL,
    jion=JionMode.ON,
    you=YouMode.CONSERVATIVE,
)

PROFILE_STRICT_PREWAR = OrthographyProfile(
    kanji_standard=KanjiStandard.KOUKI_IVS,
    kakikae=KakikaeMode.STRICT,
    mazegaki=MazegakiMode.ON,
    sokuon=SokuonMode.LARGE,
    jion=JionMode.ON,
    you=YouMode.CONSERVATIVE,
)

PROFILE_RELAXED = OrthographyProfile(
    kanji_standard=KanjiStandard.SEIIJI_UNI,
    kakikae=KakikaeMode.OFF,
    mazegaki=MazegakiMode.OFF,
    sokuon=SokuonMode.SMALL,
    jion=JionMode.OFF,
    you=YouMode.CONSERVATIVE,
)

PRESETS: dict[str, OrthographyProfile] = {
    "standard": PROFILE_STANDARD,
    "strict": PROFILE_STRICT_PREWAR,
    "relaxed": PROFILE_RELAXED,
}
