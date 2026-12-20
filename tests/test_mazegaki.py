"""Unit & regression tests for the 2-layer 交ぜ書き (Mazegaki) -> 正字 restoration engine."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from typing import Any

import pytest

from seiji_seikana.orthography.mazegaki import MAZEGAKI_SEIIJI_MAP
from seiji_seikana.orthography.profile import (
    PROFILE_STANDARD,
    MazegakiMode,
    OrthographyProfile,
)
from seiji_seikana.orthography.symbolic import (
    _convert_kanji_chars,
    build_lattice,
    convert_symbolic,
)

PROFILE_MAZEGAKI_ON = OrthographyProfile(mazegaki=MazegakiMode.ON)

_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")
_HIRA_RE = re.compile(r"[ぁ-ん]")


@pytest.mark.parametrize(
    ("modern", "expected"),
    [
        ("情報漏えい", "情報漏洩"),
        ("改ざん", "改竄"),
        ("隠ぺい", "隱蔽"),
        ("破たん", "破綻"),
        ("抜すい", "拔萃"),
        ("処方せん", "處方箋"),
        ("覚せい剤", "覺醒劑"),
        ("抗がん剤", "抗癌劑"),
        ("骨粗しょう症", "骨粗鬆症"),
        ("骨とう品", "骨董品"),
        ("べっ視", "蔑視"),
        ("ちょう発", "挑發"),
        ("あっ旋", "斡旋"),
        ("完ぺき", "完璧"),
        ("危ぐ", "危惧"),
        ("禁こ", "禁錮"),
        ("混とん", "混沌"),
        ("惨たん", "慘澹"),
        ("執よう", "執拗"),
        ("遮だん", "遮斷"),
        ("戦りつ", "戰慄"),
        ("贈わい", "贈賄"),
        ("弾がい", "彈劾"),
        ("治ゆ", "治癒"),
        ("抽せん", "抽籤"),
        ("鉄つい", "鐵槌"),
        ("怒とう", "怒濤"),
        ("頓ざ", "頓挫"),
        ("あ然", "啞然"),
        ("かん詰", "罐詰"),
        ("だ落", "墮落"),
        ("しん食", "浸蝕"),
        ("補てん", "補塡"),
        ("軽べつ", "輕蔑"),
        ("対じ", "對峙"),
        ("撤ぱい", "撤廢"),
        ("伝ぱ", "傳播"),
        ("投てき", "投擲"),
        ("れん価", "廉價"),
        ("のう胞", "囊胞"),
        ("き損", "毀損"),
        ("ら致", "拉致"),
        ("いん滅", "湮滅"),
        ("まん延", "蔓延"),
        ("わい曲", "歪曲"),
        ("ねつ造", "捏造"),
    ],
)
def test_mazegaki_layer1_restorations_and_off_invariance(modern: str, expected: str) -> None:
    """Layer 1 restores curated 交ぜ書き to authentic 正字 when ON, and leaves untouched when OFF."""
    assert convert_symbolic(modern, PROFILE_MAZEGAKI_ON) == expected

    # Verify in sentence context + lossless lattice source invariant
    sent = f"これは{modern}である。"
    spans = build_lattice(sent, PROFILE_MAZEGAKI_ON)
    assert "".join(sp.source for sp in spans) == sent
    assert expected in convert_symbolic(sent, PROFILE_MAZEGAKI_ON)

    # MazegakiMode.OFF (PROFILE_STANDARD) MUST NOT turn mazegaki hiragana into restored kanji
    out_off = convert_symbolic(modern, PROFILE_STANDARD)
    assert out_off != expected


def test_mazegaki_playground_preset_and_subcompounds() -> None:
    """Multi-word news sentence and compound nouns restore cleanly with full 正字."""
    preset = "サイバー攻撃による情報漏えいとデータ改ざん、隠ぺいの破たんを調査した。"
    assert (
        convert_symbolic(preset, PROFILE_MAZEGAKI_ON)
        == "サイバー攻擊による情報漏洩とデータ改竄、隱蔽の破綻を調査した。"
    )
    assert (
        convert_symbolic(preset, PROFILE_STANDARD)
        == "サイバー攻擊による情報漏えいとデータ改ざん、隱ぺいの破たんを調査した。"
    )

    assert convert_symbolic("脳梗そくを予防する。", PROFILE_MAZEGAKI_ON) == "腦梗塞を豫防する。"
    assert convert_symbolic("気管支ぜん息の治療。", PROFILE_MAZEGAKI_ON) == "氣管支喘息の治療。"
    assert convert_symbolic("名誉き損で訴えた。", PROFILE_MAZEGAKI_ON) == "名譽毀損で訴へた。"


@pytest.mark.parametrize(
    ("modern", "expected"),
    [
        ("てん補", "塡補"),
        ("ぜん動", "蠕動"),
        ("すい液", "膵液"),
        ("じん臓", "腎臟"),
        ("ほう帯", "繃帶"),
        ("ろっ骨", "肋骨"),
    ],
)
def test_mazegaki_layer2_auto_sudachi_fallback(modern: str, expected: str) -> None:
    """Layer 2 restores unseen Sino-Japanese mazegaki via Sudachi normalized_form + 正字."""
    assert modern not in MAZEGAKI_SEIIJI_MAP
    spans = build_lattice(modern, PROFILE_MAZEGAKI_ON)
    assert any(sp.reason == "mazegaki_auto" for sp in spans)
    assert convert_symbolic(modern, PROFILE_MAZEGAKI_ON) == expected


@pytest.mark.parametrize(
    ("modern", "expected"),
    [
        ("交ぜ書きの「改ざん」という表記は避けるべきだ。", "交ぜ書きの「改ざん」といふ表記は避けるべきだ。"),
        ("「き損」という交ぜ書き表記を正字に戻す。", "「き損」といふ交ぜ書き表記を正字に戾す。"),
    ],
)
def test_mazegaki_meta_quote_guard(modern: str, expected: str) -> None:
    """Meta-linguistic quoted 交ぜ書き mentions stay untouched even when MazegakiMode.ON."""
    assert convert_symbolic(modern, PROFILE_MAZEGAKI_ON) == expected


def test_mazegaki_ambiguous_lattice_candidates() -> None:
    """Context-ambiguous 交ぜ書き emit multi-candidate spans for neural disambiguation."""
    for src, expected_cands in [
        ("海岸が波でしん食される。", ("浸蝕", "侵蝕")),
        ("交通費をせい算する。", ("精算", "清算")),
        ("水に塩がよう解する。", ("溶解", "熔解")),
        ("地震で街がかい滅した。", ("潰滅", "壞滅")),
    ]:
        spans = build_lattice(src, PROFILE_MAZEGAKI_ON)
        assert "".join(sp.source for sp in spans) == src
        amb = [sp for sp in spans if sp.reason == "mazegaki_ambig"]
        assert len(amb) == 1
        assert amb[0].candidates == expected_cands


@pytest.mark.parametrize(
    "sentence",
    [
        "庭に木を植える方法を子どもに教える。",
        "くず湯をすすり、机の上の紙くずを片づけた。",
        "社内ネットワークの総合的な見直しと取り組みを行う。",
        "牧場のむこう側におり紙がある。",
        "あい染めとふじ山の風景を楽しむ。",
        "お菓子とご飯を食べた。",
        "あと殺すだけだ。",
        "手紙を書き損じる。",
        "流行り病が村に広まった。",
        "犯罪を防ぐ犯罪対策を講じた。",
        "敵と殺し合う。",
        "強い縮小が起きた。",
        "彼ら列をなして歩いた。",
        "罪か罰かを問う。",
        "誰かが来た。早そうだ。",
        "一滴か二滴か。街の灯か星か。",
        "買う回数が増えた。",
        "隣りの人に祭りの話を聞く。",
        "足もとを照らし、海べの村びとと歩く。",
        "そのまま消えて行ったのである。",
    ],
)
def test_mazegaki_zero_false_positives_on_wago_and_traps(sentence: str) -> None:
    """MazegakiMode.ON must produce zero false positives on wago, okurigana, and boundary traps."""
    out_off = convert_symbolic(sentence, PROFILE_STANDARD)
    out_on = convert_symbolic(sentence, PROFILE_MAZEGAKI_ON)
    assert out_on == out_off


def test_mazegaki_table_integrity() -> None:
    """Every Layer-1 entry must be kanji+hiragana -> canonical 正字."""
    assert len(MAZEGAKI_SEIIJI_MAP) >= 350
    for key, val in MAZEGAKI_SEIIJI_MAP.items():
        assert _KANJI_RE.search(key), f"Key {key!r} has no kanji"
        assert _HIRA_RE.search(key), f"Key {key!r} has no hiragana"
        if val != "欠缺":
            assert _convert_kanji_chars(val) == val, (
                f"Value {val!r} for {key!r} is not canonical 正字 "
                f"(expected {_convert_kanji_chars(val)!r})"
            )


def _load_dashboard_module() -> Any:
    dash_path = Path(__file__).resolve().parents[1] / "scripts" / "dashboard.py"
    spec = importlib.util.spec_from_file_location("seiji_dashboard_mazegaki_test", dash_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dashboard_endpoints_wire_mazegaki_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify /api/convert, /api/convert_batch, and /api/convert_segments respect mazegaki."""
    dash = _load_dashboard_module()
    monkeypatch.setattr(dash, "get_hybrid_converter", lambda: None)

    sample = "情報漏えいと改ざんを調査した。"

    # Single /api/convert: defaults off if omitted, respects explicit "on" / "off"
    res_default = dash.handle_convert_payload({"text": sample})
    assert "漏えい" in res_default["output"] and "改ざん" in res_default["output"]

    res_on = dash.handle_convert_payload({"text": sample, "mazegaki": "on"})
    assert "情報漏洩" in res_on["output"] and "改竄" in res_on["output"]
    assert "[MAZE:ON]" in res_on["control_tokens"]

    # Batch & segments: default "on" when omitted, respect explicit "off"
    batch_on = dash.handle_convert_batch_payload({"texts": [sample]})
    assert "情報漏洩" in batch_on["outputs"][0] and "改竄" in batch_on["outputs"][0]

    batch_off = dash.handle_convert_batch_payload({"texts": [sample], "mazegaki": "off"})
    assert "漏えい" in batch_off["outputs"][0] and "改ざん" in batch_off["outputs"][0]

    seg_on = dash.handle_convert_segments_payload({"groups": [["情報漏えい", "と改ざん"]]})
    assert seg_on["groups"] == [["情報漏洩", "と改竄"]]

    seg_off = dash.handle_convert_segments_payload(
        {"groups": [["情報漏えい", "と改ざん"]], "mazegaki": "off"}
    )
    assert seg_off["groups"] == [["情報漏えい", "と改ざん"]]
