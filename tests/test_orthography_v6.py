"""Regression tests for Claude #2 + gold_v4_web orthography & projection fixes."""

from __future__ import annotations

import pytest

from seiji_seikana.orthography.kanji_tables import SEIIJI_TO_KOUKI_IVS
from seiji_seikana.orthography.profile import (
    PROFILE_STANDARD,
    JionMode,
    OrthographyProfile,
    SokuonMode,
)
from seiji_seikana.orthography.projections import apply_projections, strip_ivs
from seiji_seikana.orthography.symbolic import build_lattice


def _conv(text: str, profile: OrthographyProfile = PROFILE_STANDARD) -> str:
    spans = build_lattice(text, profile)
    return apply_projections("".join(sp.best for sp in spans), profile)


@pytest.mark.parametrize(
    ("modern", "expected", "profile"),
    [
        ("❤️ ⚠️ ▶️ 1️⃣ テスト", "❤️ ⚠️ ▶️ 1️⃣ テスト", PROFILE_STANDARD),
        ("靴をはいて出かける。", "靴をはいて出かける。", PROFILE_STANDARD),
        ("部屋にはいって休む。", "部屋にはひって休む。", PROFILE_STANDARD),
        ("ではなかろうか。", "ではなからうか。", PROFILE_STANDARD),
        ("よかろう。", "よからう。", PROFILE_STANDARD),
        ("そうだったろう。", "さうだったらう。", PROFILE_STANDARD),
        ("変わろうとする。", "變はらうとする。", PROFILE_STANDARD),
        ("終わろうとする。", "終はらうとする。", PROFILE_STANDARD),
        ("合わせよう。", "合はせよう。", PROFILE_STANDARD),
        ("お手伝いする。", "お手傳ひする。", PROFILE_STANDARD),
        ("向かい合わせに座る。", "向かひ合はせに座る。", PROFILE_STANDARD),
        ("気を紛らわす。", "氣を紛らはす。", PROFILE_STANDARD),
        ("恥じらう。", "恥ぢらふ。", PROFILE_STANDARD),
        ("閉じこもっている。", "閉ぢこもってゐる。", PROFILE_STANDARD),
        ("恥ずべき行為。", "恥づべき行爲。", PROFILE_STANDARD),
        ("気恥ずかしい。", "氣恥づかしい。", PROFILE_STANDARD),
        ("臭いが気になる。", "臭ひが氣になる。", PROFILE_STANDARD),
        ("臭い靴を洗う。", "臭い靴を洗ふ。", PROFILE_STANDARD),
        ("情報漏えいを防ぐ。", "情報漏えいを防ぐ。", PROFILE_STANDARD),
        ("入門編と応用編の注記を読む。", "入門篇と應用篇の註記を讀む。", PROFILE_STANDARD),
        ("牧場のむこう側におり紙がある。", "牧場のむかう側にをり紙がある。", PROFILE_STANDARD),
        (
            "AIって面白い。「推し」って最高！あっ！えっ？面白いっすね。",
            "AIつて面白い。「推し」つて最高！あっ！えっ？面白いっすね。",
            OrthographyProfile(sokuon=SokuonMode.LARGE),
        ),
        (
            "コンピューターでファッションをチェックしてパーティーへ行く。",
            "コンピユーターでフアツシヨンをチエツクしてパーテイーへ行く。",
            OrthographyProfile(sokuon=SokuonMode.LARGE),
        ),
    ],
)
def test_orthography_v6_regressions(
    modern: str, expected: str, profile: OrthographyProfile
) -> None:
    assert _conv(modern, profile) == expected


def test_strip_ivs_preserves_emoji_and_strips_cjk_selectors() -> None:
    assert strip_ivs("❤️⚠️▶️1️⃣") == "❤️⚠️▶️1️⃣"
    assert strip_ivs("神\uFE00館\uFE00練\uFE01") == "神館練"


def test_kouki_ivs_includes_all_seven_extra_glyphs() -> None:
    for ch in ("廊", "朗", "虜", "欄", "殺", "隆", "類"):
        assert SEIIJI_TO_KOUKI_IVS[ch] == ch + "\uFE00"


def test_fune_ni_you_includes_wefu() -> None:
    spans = build_lattice("船にようとつらい。", PROFILE_STANDARD)
    you_spans = [sp for sp in spans if sp.source == "よう"]
    assert you_spans and "ゑふ" in you_spans[0].candidates


def test_jion_off_keeps_native_wago_first() -> None:
    prof = OrthographyProfile(jion=JionMode.OFF)
    spans = build_lattice("そう。", prof)
    assert spans[0].best == "さう"


def test_ben_kanmuri_compounds_stay_ben() -> None:
    assert _conv("爵弁や皮弁は古代中国の冠である。", PROFILE_STANDARD) == "爵弁や皮弁は古代中國の冠である。"
    assert _conv("弁冕を正す。", PROFILE_STANDARD) == "弁冕を正す。"


def test_meta_shinjitai_use_mention_guard() -> None:
    # Quoted shinjitai stays untouched when explaining the modern/merged character itself
    assert (
        _conv("新字体の「弁」は、旧字体の「辨」「辯」「瓣」の三字を統合した漢字である。", PROFILE_STANDARD)
        == "新字體の「弁」は、舊字體の「辨」「辯」「瓣」の三字を統合した漢字である。"
    )
    assert (
        _conv("「辨」「辯」「瓣」は戦後「弁」に統合された。", PROFILE_STANDARD)
        == "「辨」「辯」「瓣」は戰後「弁」に統合された。"
    )
    # Asymmetric pair: first 「国」 stays modern, second 「国」 (after 旧字体では) converts to 國
    assert (
        _conv("「国」という字は旧字体では「国」と書く。", PROFILE_STANDARD)
        == "「国」といふ字は舊字體では「國」と書く。"
    )
    # Normal non-meta quote still converts normally
    assert _conv("彼は「国」を愛した。", PROFILE_STANDARD) == "彼は「國」を愛した。"
