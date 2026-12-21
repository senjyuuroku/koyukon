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


@pytest.mark.parametrize(
    ("modern", "expected"),
    [
        ("夕餉もさびしゅうございました。", "夕餉もさびしうございました。"),
        ("はよう帰って来い。", "はやう歸って來い。"),
        ("傷は浅うござりまするぞ。", "傷は淺うござりまするぞ。"),
        ("町へはいろうとするところに", "町へはひらうとするところに"),
        ("馬から身を翻しておりた。", "馬から身を飜しておりた。"),
        ("弟の方へ移ろうとしている。", "弟の方へ移らうとしてゐる。"),
        ("物の音に譬えようもなく響く。", "物の音に譬へやうもなく響く。"),
        ("南家と呼び慣わしている。", "南家と呼び慣はしてゐる。"),
        ("夢のように姿を露わす。", "夢のやうに姿を露はす。"),
        ("前途を考うることが多い。", "前途を考ふることが多い。"),
        ("漏れて答うる光もない。", "漏れて答ふる光もない。"),
        ("ずっと離れた壁ぎわに坐る。", "ずっと離れた壁ぎはに坐る。"),
        ("一すじ白い煙が立つ。", "一すぢ白い煙が立つ。"),
        ("岸づたいに歩いて行く。", "岸づたひに步いて行く。"),
        ("おとといのかえでとけはい。", "をととひのかへでとけはひ。"),
        ("これはおかしな言葉だ。", "これはをかしな言葉だ。"),
        ("寂しくてはかない気もする。", "寂しくてはかない氣もする。"),
        ("首を捻じ、眼を瞑じる。", "首を捻ぢ、眼を瞑ぢる。"),
        ("娘の行くえは知れた。", "娘の行くへは知れた。"),
        ("向うの町角が騒がしい。", "向うの町角が騷がしい。"),
        ("とりあえず、目をまわそうとする。", "とりあへず、目をまはさうとする。"),
        ("わずらわすよう、すすめる。", "わづらはすやう、すすめる。"),
        ("心は饒わしく和む。", "心は饒はしく和む。"),
        ("深刻めかそうとする態度。", "深刻めかさうとする態度。"),
        ("精気の尽きてしもうた。", "精氣の盡きてしまうた。"),
        ("かくもうて下され。", "かくまうて下され。"),
        ("賑おうている町並み。", "賑はうてゐる町竝み。"),
        ("年は姉上よりたけたまえり。", "年は姉上よりたけたまへり。"),
        ("怯ず怯ず話しかけた。", "怯づ怯づ話しかけた。"),
        ("迷える子のなかには", "迷へる子のなかには"),
        ("おお声をあげて笑った。", "おほ聲をあげて笑った。"),
        ("待っていやしないか。", "待ってゐやしないか。"),
        ("言葉づかいと気づかい。", "言葉づかひと氣づかひ。"),
        ("者とは云い難かろう。", "者とは云ひ難からう。"),
        ("人の芭蕉の出ずるあらんか。", "人の芭蕉の出づるあらんか。"),
        ("考え深そうに頷いた。", "考へ深さうに頷いた。"),
        ("それを知ったはずみに転んだ。", "それを知ったはづみに轉んだ。"),
        ("路上の花のちいさきを愛す。", "路上の花のちひさきを愛す。"),
        ("古臭いが悪くはない。", "古臭いが惡くはない。"),
        ("額際も汗ばまず歩く。", "額際も汗ばまず步く。"),
        ("鎌倉においでなされたら。", "鎌倉においでなされたら。"),
        ("弓を執って相応ずる。", "弓を執って相應ずる。"),
        ("海の深さがしずもっていた。", "海の深さがしづもってゐた。"),
        ("両がわに松が茂る。", "兩がはに松が茂る。"),
        ("うわの空で歩いていた。", "うはの空で步いてゐた。"),
        ("あわや倒れるところだった。", "あはや倒れるところだった。"),
        ("たおやかな五指をひらく。", "たをやかな五指をひらく。"),
        ("その風景をあかずいとおしんだ。", "その風景をあかずいとほしんだ。"),
        # v8.1 & Beyond-Aozora OOD fixes
        ("ようかととおかの間に利益をもうける計画だ。", "やうかととをかの間に利益をまうける計畫だ。"),
        ("従来の作風とは一線を画す画期的な場面だ。", "從來の作風とは一線を劃す劃期的な場面だ。"),
        ("しかし、今の時代は昔と違う。", "しかし、今の時代は昔と違ふ。"),
        ("なんじら祈るとき静かにせよ。", "なんぢら祈るとき靜かにせよ。"),
        ("ダビデにいいけるは神の御心なり。", "ダビデにいひけるは神の御心なり。"),
        ("黒いかげがおおいかぶさってくる。", "黑いかげがおほひかぶさってくる。"),
        # Pass 4 Daijirin4-verified philology & OOD fixes
        ("顕に酬い給ふべし。", "顯に酬い給ふべし。"),
        ("女性として愧ずべき職業だ。", "女性として愧づべき職業だ。"),
        ("禁食の為めに憂うるなかれ。", "禁食の爲めに憂ふるなかれ。"),
        ("夕日とぼくとの間には、さえぎるもの一つない。", "夕日とぼくとの間には、さへぎるもの一つない。"),
        ("進行して戴いて宜しゅうございます。", "進行して戴いて宜しうございます。"),
        ("ただひとえに願うばかりだ。", "ただひとへに願ふばかりだ。"),
        ("飯のつけようも美しい。", "飯のつけやうも美しい。"),
        ("斯いいて去った。", "斯いひて去った。"),
        ("机に向うが頭がはっきりしない。", "机に向ふが頭がはっきりしない。"),
        ("母はおなかの工合い悪く留守だ。", "母はおなかの工合ひ惡く留守だ。"),
        # v10 Daijirin4-verified OOD fixes
        ("食物を多く用うる者は幸なり。", "食物を多く用ふる者は幸なり。"),
        ("金額ばかりじやございませぬ。", "金額ばかりぢやございませぬ。"),
        ("此の二欲につきていいし所のものは。", "此の二欲につきていひし所のものは。"),
        # v11 Daijirin4-verified fixes
        ("微細な歪みが生じないよう抑える。", "微細な歪みが生じないやう抑へる。"),
        ("平気で思うさま踏ませてやる。", "平氣で思ふさま踏ませてやる。"),
        ("素朴きわまる限定でたえがたい。", "素朴きはまる限定でたへがたい。"),
        ("端厳微妙のかおばせ。", "端嚴微妙のかほばせ。"),
        ("恋をうしないし頼家は。", "戀をうしなひし賴家は。"),
    ],
)
def test_unfiltered_aozora_recall_and_precision_fixes(modern: str, expected: str) -> None:
    assert _conv(modern, PROFILE_STANDARD) == expected
