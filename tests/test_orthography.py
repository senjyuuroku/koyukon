"""Unit tests for orthographic tables, projections, and Reverse Modernizer."""

from __future__ import annotations

import unicodedata

from seiji_seikana.orthography import (
    PRESETS,
    apply_projections,
    modernize_kana,
    modernize_kanji,
    project_kouki_ivs,
    project_small_to_large_sokuon,
    seiji_to_modern,
    strip_ivs,
)
from seiji_seikana.orthography.kanji_tables import (
    SEI_TO_SHIN,
    SHIN_TO_SEI_AMBIGUOUS,
    SHIN_TO_SEI_UNAMBIGUOUS,
)


def test_tables_are_nfc_safe_and_disjoint() -> None:
    for shin, sei in SHIN_TO_SEI_UNAMBIGUOUS.items():
        assert shin != sei, f"Identity mapping in SHIN_TO_SEI_UNAMBIGUOUS: {shin}"
        assert unicodedata.normalize("NFC", sei) == sei, f"Non-NFC seiji glyph: {sei!r}"
        assert SEI_TO_SHIN[sei] == shin

    for shin, candidates in SHIN_TO_SEI_AMBIGUOUS.items():
        assert len(candidates) >= 2
        for sei in candidates:
            assert unicodedata.normalize("NFC", sei) == sei
            if sei != shin:
                assert SEI_TO_SHIN[sei] == shin


def test_merged_shinjitai_reverse_many_to_one() -> None:
    assert modernize_kanji("辨當・花瓣・辯護") == "弁当・花弁・弁護"
    assert modernize_kanji("豫定と予、餘裕と余") == "予定と予、余裕と余"
    assert modernize_kanji("藝術と芸香、舞臺と台覽") == "芸術と芸香、舞台と台覧"
    assert modernize_kanji("罐詰と瓦缶、缺點と欠伸") == "缶詰と瓦缶、欠点と欠伸"


def test_kakikae_reverse_modernization() -> None:
    assert modernize_kanji("編輯部に聯絡して綜合的な障礙を調査") == "編集部に連絡して総合的な障害を調査"
    assert modernize_kanji("颱風・車輛・拔萃・遺蹟・智的・智慧・飜譯") == "台風・車両・抜粋・遺跡・知的・知恵・翻訳"
    # When reverse_kakikae=False, only glyph-level 正字->新字 runs
    assert modernize_kanji("編輯部に聯絡", reverse_kakikae=False) == "編輯部に聯絡"


def test_chronological_kana_modernization() -> None:
    # 合拗音 くわ -> か MUST precede ハ行転呼 くは -> くわ!
    assert modernize_kana("くわじとくはしい説明") == "かじとくわしい説明"
    assert modernize_kana("ぐわいこくでくはへる") == "がいこくでくわえる"
    # 五段 volitional (-au -> -ou) MUST precede ハ行転呼 (-fu -> -u)!
    assert modernize_kana("買はう、行かう、讀まう、話さう、待たう") == "買おう、行こう、讀もう、話そう、待とう"
    assert modernize_kana("思ふ、思はない、思ひます、思へば") == "思う、思わない、思います、思えば"
    # Particles は / へ / を MUST stay untouched
    assert modernize_kana("私は東京へ本を買ひに行く") == "私は東京へ本を買いに行く"
    # 四つ仮名 exceptions preserved
    assert modernize_kana("はなぢが出つづき、布がちぢみ、假名遣ひを學ぶ") == "はなぢが出つづき、布がちぢみ、假名遣いを學ぶ"
    # Non-exception 四つ仮名 modernized
    assert modernize_kana("みづを飲み、まづいづれ閉ぢる") == "みずを飲み、まずいずれ閉じる"


def test_projections_lossless() -> None:
    canonical = "神社の前で言って、とうきゃうへ向かふ。"
    large = project_small_to_large_sokuon(canonical)
    assert large == "神社の前で言つて、とうきやうへ向かふ。"

    ivs = project_kouki_ivs(canonical)
    assert "\uFE00" in ivs
    assert strip_ivs(ivs) == canonical

    strict_out = apply_projections(canonical, PRESETS["strict"])
    assert strip_ivs(strict_out) == large


def test_full_reverse_roundtrip_examples() -> None:
    assert seiji_to_modern("國立大學で辨當を食べてゐる。") == "国立大学で弁当を食べている。"
    assert seiji_to_modern("おはやうございます、ありがたうございます。") == "おはようございます、ありがとうございます。"
    assert seiji_to_modern("明日は雨が降るでせうから、出かけませう。") == "明日は雨が降るでしょうから、出かけましょう。"
