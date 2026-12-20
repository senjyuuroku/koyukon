#!/usr/bin/env python3
"""Build spotless v6 candidate gloss store (`data/processed/candidate_store_v6.sqlite`).

Strictly copies `data/processed/candidate_store.sqlite` -> `candidate_store_v6.sqlite`
so the live server's `candidate_store.sqlite` is NEVER modified.

Upgrades over v5 glosses:
  1. Balanced `<span>` nesting-depth parser for Daijirin4 `語釈` spans (fixes 2,458 truncated
     `：〘仏〙` / `：⇒` stubs and ruby-kana leakage like `駕籠かご`).
  2. Iterates ALL headwords in `cand.gloss` (not just `parts[0]`) plus `daijirin4_full_map.json`
     so entries like `云える・癒る・癒える` find `癒える -> 傷や病気が治る`.
  3. Clean 24-character definition clauses (richer disambiguation signal for near-synonyms).
  4. 4-dictionary cascade fallback: Daijirin4 -> Daijisen2023 -> Kojien7 -> Nikkoku2.
  5. Curated high-leverage gloss overrides for critical homographs and 1-to-N kanji.
  6. Deduplicates identical glosses across competing forms under the same `source`.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

from readmdict import MDX
from rich.console import Console

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
SRC_DB = PROC_DIR / "candidate_store.sqlite"
DST_DB = PROC_DIR / "candidate_store_v6.sqlite"

COLL = Path.home() / "Documents" / "Epistularum's Tidy MDX Collection [Version 2.0]"
DAIJIRIN_DIR = COLL / "01　国語" / "（三省堂）スーパー大辞林［第四版］"
DAIJISEN_DIR = COLL / "01　国語" / "（小学館）デジタル大辞泉［2023.04版］"
KOJIEN_DIR = COLL / "01　国語" / "（岩波）広辞苑［第七版］"
NIKKOKU_DIR = COLL / "01　国語" / "（小学館）日本国語大辞典［第二版］"

_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")
_TAG_RE = re.compile(r"<[^>]+>")
_RT_RP_RE = re.compile(r"<rt[^>]*>.*?</rt>|<rp[^>]*>.*?</rp>", re.DOTALL | re.IGNORECASE)

# Daijirin4 nested spans to strip completely from `語釈`
_D4_DROP_SPAN_NAMES: frozenset[str] = frozenset(
    {
        "ルビ仮名",
        "ルビG",
        "専門",
        "分野",
        "品詞",
        "用法",
        "表記注記",
        "語義Gnum",
        "大語義num",
        "出典",
        "用例",
        "季語G",
        "補説G",
    }
)

# Leading metadata/numbering strippers applied repeatedly until stable
_LEADING_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^[\s\u00a0　]+"),
    re.compile(r"^〘[^〙]*〙"),
    re.compile(r"^〔[^〕]*〕"),
    re.compile(r"^［[^］]*］"),
    re.compile(r"^《[^》]*》"),
    re.compile(r"^〈[^〉]*〉"),
    re.compile(r"^【[^】]*】"),
    re.compile(r"^（[^）]*）"),
    re.compile(r"^\([^)]*\)"),
    re.compile(r"^\[[^\]]*\]"),
    re.compile(r"^[①-⑳⑴-⒇㈠-㈩❶-❿⓫-⓴]+"),
    re.compile(r"^(?:[0-9０-９]+[.)．）、\s]|[一二三四五六七八九十]+[、．.\s　])"),
    re.compile(r"^[▽▼×・⇒→＝=◆◇●○★☆＊※]+"),
)
_INLINE_META_RE = re.compile(r"〘[^〙]*〙|〔[^〕]*〕|《[^》]*》|［[^］]*］")
_INLINE_RUBY_PAREN_RE = re.compile(r"（[ぁ-んァ-ヶー・＝゠\s]+）")
_DJS_KV_RE = re.compile(r"<K-v>.*?</K-v>", re.DOTALL)
_DJS_DROP_RE = re.compile(
    r"<hinshi[^>]*>.*?</hinshi>|<ExG[^>]*>.*?</ExG>|<rect[^>]*>.*?</rect>|"
    r"<circle[^>]*>.*?</circle>|<sub[^>]*>.*?</sub>|<span class=\"補足ロゴG\">.*?</span>",
    re.DOTALL,
)
_DJS_MEANING_RE = re.compile(r"<meaning(?:\s+([^>]*))?>(.*?)</meaning>", re.DOTALL)
_DJS_HYOKI_RE = re.compile(r'<headword class="表記">(.*?)</headword>', re.DOTALL)
_DJS_MIDASHI_RE = re.compile(r'<headword class="見出">(.*?)</headword>', re.DOTALL)
_DJS_JOGAI_RE = re.compile(r'<span class="常外[^"]*">.*?</span>', re.DOTALL)

_KJ_MIDASHI_RE = re.compile(r'<div class="midashi">(.*?)</div>', re.DOTALL)
_KJ_HONBUN_RE = re.compile(r'<div class="honbun">(.*)</div>\s*$', re.DOTALL)
_KJ_DIV_RE = re.compile(r"<div[^>]*>(.*?)</div>", re.DOTALL)
_KJ_SQUARE_BOX_RE = re.compile(
    r'<img[^>]*square_a\.svg[^>]*>(?:</img>)?.*?<img[^>]*square_b\.svg[^>]*>(?:</img>)?',
    re.DOTALL,
)
_KJ_SUB_RE = re.compile(r"<sub[^>]*>.*?</sub>", re.DOTALL)

_NK_TITLE_RE = re.compile(r'<div class="titleText">(.*?)</div>', re.DOTALL)
_NK_DIALECT_RE = re.compile(r'<div id="dialect">.*?</div>', re.DOTALL)
_NK_NORMAL_RE = re.compile(r'<p class="normal">(.*?)</p>', re.DOTALL)

_BRACKET_HW_RE = re.compile(r"【([^】]+)】")
_HW_CLEAN_RE = re.compile(r"[〈〉《》・\s\u00a0　（）()×▽▼‐\-]")
_PAREN_STRIP_RE = re.compile(r"（[^）]*）|\([^)]*\)|〔[^〕]*〕|\[[^\]]*\]")

# Curated high-leverage gloss overrides (applied after dictionary cascade)
CURATED_V6_GLOSSES: dict[tuple[str, str], str] = {
    # Core high-frequency homographs
    ("よう", "よう"): "用・用事・用件・用が済む",
    ("むこう", "むかう"): "向こう・無効：向かい側・効力がない",
    ("おる", "おる"): "織る：糸を組み合わせて布を作る",
    ("おる", "をる"): "折る・居る：曲げ折る・そこにいる",
    ("いる", "ゐる"): "居る：人や動物が存在する",
    ("いる", "いる"): "要る・入る：必要とする・中へ入る",
    ("いえる", "いえる"): "癒える：傷や病気が治る",
    ("いえる", "いへる"): "言える：言葉で表現できる",
    ("かんせい", "かんせい"): "感性・歓声：感じ取る働き・喜びの声",
    ("かんせい", "くわんせい"): "完成・管制・官製：できあがる・制御",
    ("こしょう", "こしゃう"): "故障：機械が壊れて動かなくなる",
    ("こしょう", "こせう"): "胡椒：香辛料のコショウ",
    ("こしょう", "こしょう"): "呼称：名前をつけて呼ぶこと",
    ("だいしょう", "だいせう"): "大小：大きいことと小さいこと",
    ("だいしょう", "だいしゃう"): "代償：つぐない・見返り",
    ("きゅう", "きふ"): "急・級：急ぎ・等級",
    ("きゅう", "きう"): "球・灸・旧：たま・お灸・古い",
    ("きゅう", "きゅう"): "宮・弓・窮：みや・ゆみ・きわまる",
    ("しょうかい", "しゃうくわい"): "商会：商業を営む会社",
    ("しょうかい", "せうかい"): "紹介：人や物事を引き合わせる",
    ("しょうかい", "せうくわい"): "照会：問い合わせて確かめる",
    ("たいしょう", "たいしゃう"): "対象・大将：めあてとなるもの",
    ("たいしょう", "たいせう"): "対照・対称：二つを比べ合わせる",
    ("たいしょう", "たいしょう"): "大勝・対称：大きく勝つ・釣り合う",
    ("こうしょう", "かうせふ"): "交渉：話し合って折り合いをつける",
    ("こうしょう", "かうしゃう"): "高尚・考証：気品が高い・調べる",
    ("こうしょう", "かうしょう"): "考証・講頌：文献で古い事物を調べる",
    # 1-to-N kanji & compounds (distinct per candidate!)
    ("弁ずる", "辨ずる"): "辨ずる：区別する・わきまえる・弁済する",
    ("弁ずる", "辯ずる"): "辯ずる：議論する・弁明する・説明する",
    ("弁ずる", "辦ずる"): "辦ずる：処理する・とりさばく・用を足す",
    ("弁じ", "辨じ"): "辨じ：区別し・弁済し",
    ("弁じ", "辯じ"): "辯じ：議論し・弁明し",
    ("弁ぜ", "辨ぜ"): "辨ぜ：区別せ・弁済せ",
    ("弁ぜ", "辯ぜ"): "辯ぜ：議論せ・弁明せ",
    ("代弁者", "代辯者"): "代辯者：本人に代わって意見や言葉を述べる人",
    ("代弁者", "代辨者"): "代辨者：本人に代わって弁済や支払いをする人",
    ("弁", "辨"): "辨（弁別・弁償・弁当）：違いをわきまえ区別する",
    ("弁", "瓣"): "瓣（花弁・弁膜・安全弁）：花びら・開閉する仕切り",
    ("弁", "辯"): "辯（弁護・弁論・雄弁・方言）：言葉で説明・議論する",
    ("弁", "辮"): "辮（弁髪・組み紐）：髪や紐を編むこと",
    ("弁", "辦"): "辦（合弁・買弁・処理）：仕事を処理する・共同出資",
    ("弁", "弁"): "弁（弁韓・武弁・冠）：古代の冠・朝鮮三韓の一",
    ("画", "畫"): "畫（絵画・映画・計画）：絵を描く・はかりごと",
    ("画", "劃"): "劃（区画・画期・画定）：境界を区切る・一線を画す",
    ("余", "餘"): "餘（余裕・余剰・その余）：残り・あまり・ゆとり",
    ("余", "余"): "余（一人称・余輩）：わたし・わたくし",
    ("芸", "藝"): "藝（芸術・芸能・文芸）：わざ・学問や美術の技",
    ("芸", "芸"): "芸（芸香・くさぎる）：草の名・草を取り除く",
    ("缶", "罐"): "罐（缶詰・空き缶・製缶）：金属製の密閉容器",
    ("缶", "缶"): "缶（瓦缶・ほとぎ）：素焼きの土器・酒器",
    ("台", "臺"): "臺（舞台・台風・台湾・台所）：高く築いた場所・うてな",
    ("台", "台"): "台（天台・貴台・星宿）：星座の名・相手への敬称",
    ("予", "豫"): "豫（予定・予算・予測）：あらかじめ・前もって",
    ("予", "予"): "予（一人称・予輩）：わたし・わたくし",
}


def extract_balanced_spans(doc: str, open_prefix: str) -> list[str]:
    """Extract inner HTML of every `<span ...>` starting with `open_prefix`, tracking nesting."""
    out: list[str] = []
    idx = 0
    n = len(doc)
    while idx < n:
        pos = doc.find(open_prefix, idx)
        if pos == -1:
            break
        tag_end = doc.find(">", pos)
        if tag_end == -1:
            break
        depth = 1
        cur = tag_end + 1
        while depth > 0 and cur < n:
            nxt_open = doc.find("<span", cur)
            nxt_close = doc.find("</span>", cur)
            if nxt_close == -1:
                break
            if nxt_open != -1 and nxt_open < nxt_close:
                # Ensure `<span` is actually a span tag (`<span ` or `<span>`)
                after = nxt_open + 5
                if after < n and doc[after] in (" ", ">", "\t", "\n", "\r"):
                    depth += 1
                cur = after
            else:
                depth -= 1
                if depth == 0:
                    out.append(doc[tag_end + 1 : nxt_close])
                cur = nxt_close + 7
        idx = cur
    return out


def strip_named_spans(doc: str, drop_names: frozenset[str]) -> str:
    """Remove all balanced `<span data-name="X"...>...</span>` where `X in drop_names`."""
    if 'data-name="' not in doc:
        return doc
    parts: list[str] = []
    cur = 0
    n = len(doc)
    while cur < n:
        pos = doc.find('<span data-name="', cur)
        if pos == -1:
            parts.append(doc[cur:])
            break
        name_start = pos + 17
        name_end = doc.find('"', name_start)
        if name_end == -1:
            parts.append(doc[cur:])
            break
        name = doc[name_start:name_end]
        if name not in drop_names:
            parts.append(doc[cur : name_end + 1])
            cur = name_end + 1
            continue
        # Drop this entire balanced span
        parts.append(doc[cur:pos])
        tag_end = doc.find(">", name_end)
        if tag_end == -1:
            break
        depth = 1
        scan = tag_end + 1
        while depth > 0 and scan < n:
            nxt_open = doc.find("<span", scan)
            nxt_close = doc.find("</span>", scan)
            if nxt_close == -1:
                scan = n
                break
            if nxt_open != -1 and nxt_open < nxt_close:
                after = nxt_open + 5
                if after < n and doc[after] in (" ", ">", "\t", "\n", "\r"):
                    depth += 1
                scan = after
            else:
                depth -= 1
                scan = nxt_close + 7
        cur = scan
    return "".join(parts)


def clean_definition(raw_text: str, max_len: int = 24) -> tuple[str, bool]:
    """Clean a raw definition string into a crisp <=24-char clause.

    Returns `(cleaned_def, is_weak_pointer)` where `is_weak_pointer=True` marks
    cross-references like `…に同じ` that should only be used if no substantive sense exists.
    """
    txt = html.unescape(raw_text)
    txt = txt.replace("\r", " ").replace("\n", " ").replace("\u00a0", " ").replace("　", " ")
    txt = _INLINE_RUBY_PAREN_RE.sub("", txt)
    txt = _INLINE_META_RE.sub("", txt)

    # Repeatedly strip leading tags, brackets, domain labels, and numbering
    changed = True
    while changed and txt:
        changed = False
        for pat in _LEADING_STRIP_PATTERNS:
            nxt = pat.sub("", txt)
            if nxt != txt:
                txt = nxt
                changed = True

    txt = re.sub(r"\s+", "", txt)
    if not txt:
        return "", False

    # Reject bare arrow/cross-ref stubs
    if txt.startswith(("⇒", "→", "＝", "=", "参照", "を見よ", "に同じ", "と同じ")):
        return "", False

    # Split at first sentence/semicolon boundary
    clause = re.split(r"[。；;]", txt)[0]
    # Strip dangling cross-reference suffix like `→...` or `⇒...`
    clause = re.split(r"[⇒→]", clause)[0]
    # Remove noisy quotation brackets while preserving content
    clause = clause.replace("「", "").replace("」", "").replace("『", "").replace("』", "")
    # Remove any leftover stray brackets
    clause = re.sub(r"[〘〙〔〕［］《》〈〉【】]", "", clause)

    # Re-strip leading punctuation/numbering after bracket cleanup
    clause = re.sub(r"^[、。・：:（）()①-⑳0-9０-９\s]+", "", clause)
    if len(clause) < 3:
        return "", False

    is_weak = clause.endswith(("に同じ", "と同じ", "の異称", "の別称", "の古称", "を見よ"))

    short = clause[:max_len].rstrip("、・（(「『【〔〘：:，,")
    # Drop unmatched opening parenthesis at tail
    if short.count("（") > short.count("）"):
        short = short.rsplit("（", 1)[0].rstrip("、・")
    if short.count("(") > short.count(")"):
        short = short.rsplit("(", 1)[0].rstrip("、・")

    if len(short) < 3 or short.startswith(("〘", "〔", "⇒", "→", "＝")):
        return "", False
    if "<" in short or ">" in short:
        return "", False
    return short, is_weak


def _clean_hw(raw: str) -> str:
    h = _PAREN_STRIP_RE.sub("", raw)
    h = _HW_CLEAN_RE.sub("", h).strip()
    return h


def extract_daijirin4_defs(needed_hws: set[str], hw_def: dict[str, str]) -> int:
    """Extract clean <=24-char definitions from Daijirin4 using balanced `<span>` parsing."""
    files = sorted(DAIJIRIN_DIR.glob("*.mdx"))
    if not files:
        console.print("[yellow]Daijirin4 MDX not found; skipping[/yellow]")
        return 0
    t0 = time.time()
    mdx = MDX(str(files[0]))
    added = 0
    weak_fallback: dict[str, str] = {}

    for _, v in mdx.items():  # noqa: PERF102
        s = v.decode("utf-8", errors="ignore")
        if 'data-name="見出部"' not in s or 'data-name="語釈"' not in s:
            continue
        midashi_blocks = extract_balanced_spans(s, '<span data-name="見出部"')
        if not midashi_blocks:
            continue
        hyoki_blocks = extract_balanced_spans(midashi_blocks[0], '<span data-name="標準表記"')
        if not hyoki_blocks:
            continue

        matched_hws: list[str] = []
        for hb in hyoki_blocks:
            h_clean = strip_named_spans(hb, _D4_DROP_SPAN_NAMES)
            h_clean = _TAG_RE.sub("", _RT_RP_RE.sub("", h_clean))
            h = _clean_hw(h_clean)
            if h and h in needed_hws and h not in hw_def:
                matched_hws.append(h)
        if not matched_hws:
            continue

        # Parse all `語釈` spans in order; prefer first substantive (non-pointer) definition
        best_def = ""
        best_weak = ""
        for g_html in extract_balanced_spans(s, '<span data-name="語釈"'):
            g_stripped = strip_named_spans(g_html, _D4_DROP_SPAN_NAMES)
            g_txt = _TAG_RE.sub("", _RT_RP_RE.sub("", g_stripped))
            cleaned, is_weak = clean_definition(g_txt, max_len=24)
            if cleaned:
                if not is_weak:
                    best_def = cleaned
                    break
                if not best_weak:
                    best_weak = cleaned

        if best_def:
            for h in matched_hws:
                if h not in hw_def:
                    hw_def[h] = best_def
                    added += 1
        elif best_weak:
            for h in matched_hws:
                if h not in weak_fallback:
                    weak_fallback[h] = best_weak

    for h, d in weak_fallback.items():
        if h not in hw_def:
            hw_def[h] = d
            added += 1

    console.print(f"  [green]Daijirin4[/green]   : +{added:,} headword defs ({time.time() - t0:.1f}s)")
    return added


def extract_daijisen2023_defs(needed_hws: set[str], hw_def: dict[str, str]) -> int:
    """Fallback 1: extract clean <=24-char definitions from デジタル大辞泉［2023.04版］."""
    files = sorted(DAIJISEN_DIR.glob("*.mdx"))
    if not files:
        console.print("[yellow]Daijisen2023 MDX not found; skipping[/yellow]")
        return 0
    remaining = needed_hws - hw_def.keys()
    if not remaining:
        return 0
    t0 = time.time()
    mdx = MDX(str(files[0]))
    added = 0
    djsp_fallback: dict[str, str] = {}
    weak_fallback: dict[str, str] = {}

    for k, v in mdx.items():
        ks = k.decode("utf-8", errors="ignore")
        if "［漢］" in ks:
            continue
        s = v.decode("utf-8", errors="ignore")
        if s.startswith("@@@LINK=") or "<meaning" not in s:
            continue

        is_plus = 'class="DJSP"' in s or "大辞泉プラス" in s
        cand_hws: list[str] = []
        for hm in _DJS_HYOKI_RE.findall(s):
            hm_clean = _TAG_RE.sub("", _DJS_JOGAI_RE.sub("", hm))
            hm_clean = hm_clean.replace("【", "").replace("】", "")
            for part in re.split(r"[┊・、]", hm_clean):
                h = _clean_hw(part)
                if h and h in remaining and h not in hw_def:
                    cand_hws.append(h)
        if not cand_hws:
            for mm in _DJS_MIDASHI_RE.findall(s):
                h = _clean_hw(_TAG_RE.sub("", mm))
                if h and _KANJI_RE.search(h) and h in remaining and h not in hw_def:
                    cand_hws.append(h)
        if not cand_hws:
            continue

        best_def = ""
        best_weak = ""
        for attrs, m_html in _DJS_MEANING_RE.findall(s):
            if attrs and 'class="C"' in attrs:
                continue
            if "常用漢字" in m_html:
                continue
            cleaned_html = _DJS_DROP_RE.sub("", _DJS_KV_RE.sub("", m_html))
            txt = _TAG_RE.sub("", _RT_RP_RE.sub("", cleaned_html))
            cleaned, is_weak = clean_definition(txt, max_len=24)
            if cleaned:
                if not is_weak:
                    best_def = cleaned
                    break
                if not best_weak:
                    best_weak = cleaned

        if best_def:
            if is_plus:
                for h in cand_hws:
                    if h not in djsp_fallback:
                        djsp_fallback[h] = best_def
            else:
                for h in cand_hws:
                    if h not in hw_def:
                        hw_def[h] = best_def
                        added += 1
        elif best_weak:
            for h in cand_hws:
                if h not in weak_fallback:
                    weak_fallback[h] = best_weak

    for fb in (djsp_fallback, weak_fallback):
        for h, d in fb.items():
            if h not in hw_def:
                hw_def[h] = d
                added += 1

    console.print(f"  [green]Daijisen2023[/green]: +{added:,} headword defs ({time.time() - t0:.1f}s)")
    return added


def extract_kojien7_defs(needed_hws: set[str], hw_def: dict[str, str]) -> int:
    """Fallback 2: extract clean <=24-char definitions from 広辞苑［第七版］."""
    files = sorted(KOJIEN_DIR.glob("*.mdx"))
    if not files:
        console.print("[yellow]Kojien7 MDX not found; skipping[/yellow]")
        return 0
    remaining = needed_hws - hw_def.keys()
    if not remaining:
        return 0
    t0 = time.time()
    mdx = MDX(str(files[0]))
    added = 0
    weak_fallback: dict[str, str] = {}

    for _, v in mdx.items():  # noqa: PERF102
        s = v.decode("utf-8", errors="ignore")
        if s.startswith("@@@LINK=") or '<div class="honbun">' not in s:
            continue
        mm = _KJ_MIDASHI_RE.search(s)
        if not mm:
            continue
        midashi_txt = _TAG_RE.sub("", mm.group(1))
        matched_hws: list[str] = []
        for br in _BRACKET_HW_RE.findall(midashi_txt):
            for part in re.split(r"[・、]", br):
                h = _clean_hw(part)
                if h and h in remaining and h not in hw_def:
                    matched_hws.append(h)
        if not matched_hws:
            continue

        hm = _KJ_HONBUN_RE.search(s)
        if not hm:
            continue
        best_def = ""
        best_weak = ""
        for div_html in _KJ_DIV_RE.findall(hm.group(1)):
            d_html = _KJ_SUB_RE.sub("", _KJ_SQUARE_BOX_RE.sub("", div_html))
            txt = _TAG_RE.sub("", _RT_RP_RE.sub("", d_html)).strip()
            if not txt:
                continue
            cleaned, is_weak = clean_definition(txt, max_len=24)
            if cleaned:
                if not is_weak:
                    best_def = cleaned
                    break
                if not best_weak:
                    best_weak = cleaned

        if best_def:
            for h in matched_hws:
                if h not in hw_def:
                    hw_def[h] = best_def
                    added += 1
        elif best_weak:
            for h in matched_hws:
                if h not in weak_fallback:
                    weak_fallback[h] = best_weak

    for h, d in weak_fallback.items():
        if h not in hw_def:
            hw_def[h] = d
            added += 1

    console.print(f"  [green]Kojien7[/green]     : +{added:,} headword defs ({time.time() - t0:.1f}s)")
    return added


def extract_nikkoku2_defs(needed_hws: set[str], hw_def: dict[str, str]) -> int:
    """Fallback 3: extract clean <=24-char definitions from 日本国語大辞典［第二版］."""
    files = sorted(NIKKOKU_DIR.glob("*.mdx"))
    if not files:
        console.print("[yellow]Nikkoku2 MDX not found; skipping[/yellow]")
        return 0
    remaining = needed_hws - hw_def.keys()
    if not remaining:
        return 0
    t0 = time.time()
    mdx = MDX(str(files[0]))
    added = 0
    weak_fallback: dict[str, str] = {}

    for _, v in mdx.items():  # noqa: PERF102
        s = v.decode("utf-8", errors="ignore")
        if s.startswith("@@@LINK=") or '<p class="normal">' not in s:
            continue
        tm = _NK_TITLE_RE.search(s)
        if not tm:
            continue
        title_txt = _TAG_RE.sub("", tm.group(1))
        matched_hws: list[str] = []
        for br in _BRACKET_HW_RE.findall(title_txt):
            if "─" in br:
                continue
            for part in re.split(r"[・、]", br):
                h = _clean_hw(part)
                if h and h in remaining and h not in hw_def:
                    matched_hws.append(h)
        if not matched_hws:
            continue

        # Exclude dialect definitions
        body = _NK_DIALECT_RE.sub("", s)
        best_def = ""
        best_weak = ""
        for p_html in _NK_NORMAL_RE.findall(body):
            txt = _TAG_RE.sub("", _RT_RP_RE.sub("", p_html))
            cleaned, is_weak = clean_definition(txt, max_len=24)
            if cleaned:
                if not is_weak:
                    best_def = cleaned
                    break
                if not best_weak:
                    best_weak = cleaned

        if best_def:
            for h in matched_hws:
                if h not in hw_def:
                    hw_def[h] = best_def
                    added += 1
        elif best_weak:
            for h in matched_hws:
                if h not in weak_fallback:
                    weak_fallback[h] = best_weak

    for h, d in weak_fallback.items():
        if h not in hw_def:
            hw_def[h] = d
            added += 1

    console.print(f"  [green]Nikkoku2[/green]    : +{added:,} headword defs ({time.time() - t0:.1f}s)")
    return added


def _db_stats(conn: sqlite3.Connection) -> dict[str, int]:
    total = conn.execute("SELECT COUNT(*) FROM cand").fetchone()[0]
    with_def = conn.execute("SELECT COUNT(*) FROM cand WHERE gloss LIKE '%：%'").fetchone()[0]
    broken = conn.execute(
        "SELECT COUNT(*) FROM cand "
        "WHERE gloss LIKE '%：〘%' OR gloss LIKE '%：⇒%' OR gloss LIKE '%：→%' OR gloss LIKE '%：〔%'"
    ).fetchone()[0]
    dup_sources = conn.execute(
        "SELECT COUNT(*) FROM ("
        "  SELECT source FROM cand GROUP BY source HAVING COUNT(*) > 1 AND COUNT(DISTINCT gloss) < COUNT(*)"
        ")"
    ).fetchone()[0]
    return {
        "total": total,
        "with_def": with_def,
        "broken": broken,
        "dup_sources": dup_sources,
    }


def main() -> None:
    t0 = time.time()
    if not SRC_DB.exists():
        raise FileNotFoundError(f"Source candidate store not found: {SRC_DB}")

    # 1. Copy candidate_store.sqlite -> candidate_store_v6.sqlite (never mutate original!)
    tmp_db = DST_DB.with_suffix(".sqlite.tmp")
    shutil.copy2(SRC_DB, tmp_db)
    tmp_db.replace(DST_DB)
    console.print(f"[bold]Copied {SRC_DB.name} -> {DST_DB.name}[/bold]")

    conn = sqlite3.connect(str(DST_DB))
    before = _db_stats(conn)
    console.print(
        f"BEFORE: total={before['total']:,} | with_def={before['with_def']:,} | "
        f"broken(：〘/⇒/→/〔)={before['broken']:,} | dup_gloss_sources={before['dup_sources']:,}"
    )

    # Load daijirin4_full_map.json so we can recover full headword lists where v5 truncated them
    d4_map_path = PROC_DIR / "daijirin4_full_map.json"
    d4_map: dict[str, dict[str, list[str]]] = (
        json.loads(d4_map_path.read_text(encoding="utf-8")) if d4_map_path.exists() else {}
    )

    # 2. Strip any existing broken `：...` suffix to recover clean headword lists
    rows = conn.execute("SELECT source, form, gloss FROM cand").fetchall()
    parsed_rows: list[tuple[str, str, list[str], str]] = []
    needed_hws: set[str] = set()

    for src, form, old_gloss in rows:
        base = (old_gloss or "").split("：", 1)[0].strip()
        parts = [p.strip() for p in base.split("・") if p.strip()]
        # Collect candidate headwords from existing gloss AND daijirin4_full_map
        for p in parts:
            hw = _clean_hw(p)
            if hw and _KANJI_RE.search(hw):
                needed_hws.add(hw)
        for extra_hw in d4_map.get(src, {}).get(form, []):
            hw = _clean_hw(extra_hw)
            if hw and _KANJI_RE.search(hw):
                needed_hws.add(hw)
        parsed_rows.append((src, form, parts, base))

    console.print(f"Collected {len(needed_hws):,} unique kanji headwords to look up across 4 dictionaries...")

    # 3 & 4. Balanced 4-dictionary cascade: Daijirin4 -> Daijisen2023 -> Kojien7 -> Nikkoku2
    hw_def: dict[str, str] = {}
    extract_daijirin4_defs(needed_hws, hw_def)
    extract_daijisen2023_defs(needed_hws, hw_def)
    extract_kojien7_defs(needed_hws, hw_def)
    extract_nikkoku2_defs(needed_hws, hw_def)
    console.print(
        f"[bold green]Total resolved headword definitions: {len(hw_def):,} / {len(needed_hws):,} "
        f"({100.0 * len(hw_def) / max(len(needed_hws), 1):.1f}%)[/bold green]"
    )

    # 5. Rebuild glosses iterating ALL headwords parts[0..n] + d4_map fallback
    new_gloss_map: dict[tuple[str, str], str] = {}
    matched_idx_hist: Counter[int] = Counter()

    for src, form, parts, base in parsed_rows:
        if (src, form) in CURATED_V6_GLOSSES:
            new_gloss_map[(src, form)] = CURATED_V6_GLOSSES[(src, form)]
            continue

        chosen_def = ""
        chosen_idx = -1
        for idx, p in enumerate(parts):
            hw = _clean_hw(p)
            d = hw_def.get(hw)
            if d:
                chosen_def = d
                chosen_idx = idx
                break

        if chosen_def:
            matched_idx_hist[chosen_idx] += 1
            if chosen_idx <= 1:
                head = "・".join(parts[:2])
            else:
                # Promote the headword whose definition we found so gloss & definition align!
                head_parts = [parts[chosen_idx]] + [p for p in parts[:2] if p != parts[chosen_idx]]
                head = "・".join(head_parts[:2])
            new_gloss_map[(src, form)] = f"{head}：{chosen_def}"
            continue

        # Fallback: look up any headword listed in daijirin4_full_map for (src, form)
        extra_hws = d4_map.get(src, {}).get(form, [])
        found_extra = ""
        found_extra_hw = ""
        for eh in extra_hws:
            hw = _clean_hw(eh)
            d = hw_def.get(hw)
            if d:
                found_extra = d
                found_extra_hw = eh
                break

        if found_extra:
            head_parts = [found_extra_hw] + [p for p in parts[:1] if p != found_extra_hw]
            new_gloss_map[(src, form)] = f"{'・'.join(head_parts)}：{found_extra}"
        else:
            new_gloss_map[(src, form)] = base or form

    # 6. Deduplicate identical glosses within every multi-form `source`
    by_source: dict[str, list[str]] = defaultdict(list)
    for src, form, _, _ in parsed_rows:
        by_source[src].append(form)

    dedup_alt_hw = 0
    dedup_tagged = 0
    for src, forms in by_source.items():
        if len(forms) < 2:
            continue
        # Group forms by identical gloss
        gloss_groups: dict[str, list[str]] = defaultdict(list)
        for f in forms:
            gloss_groups[new_gloss_map[(src, f)]].append(f)

        for dup_gloss, dup_forms in gloss_groups.items():
            if len(dup_forms) < 2:
                continue
            # First try to differentiate via unique headwords from d4_map
            used_glosses = {new_gloss_map[(src, f)] for f in forms}
            still_dup: list[str] = []
            # Keep the first form as-is only if another form gets differentiated cleanly
            for i, f in enumerate(dup_forms):
                if i == 0:
                    still_dup.append(f)
                    continue
                replaced = False
                for eh in d4_map.get(src, {}).get(f, []):
                    hw = _clean_hw(eh)
                    d = hw_def.get(hw)
                    cand_g = f"{eh}：{d}" if d else eh
                    if cand_g not in used_glosses and eh not in dup_gloss.split("：", 1)[0]:
                        new_gloss_map[(src, f)] = cand_g
                        used_glosses.add(cand_g)
                        dedup_alt_hw += 1
                        replaced = True
                        break
                if not replaced:
                    still_dup.append(f)

            # For any forms still sharing the exact same gloss, append distinguishing form tag
            if len(still_dup) >= 2:
                for f in still_dup:
                    g = new_gloss_map[(src, f)]
                    new_gloss_map[(src, f)] = f"{g}（{f}）"
                    dedup_tagged += 1

    # Commit all updates cleanly to candidate_store_v6.sqlite
    updates = [(g, src, form) for (src, form), g in new_gloss_map.items()]
    conn.executemany("UPDATE cand SET gloss = ? WHERE source = ? AND form = ?", updates)
    conn.commit()

    after = _db_stats(conn)
    console.print(f"\n[bold green]v6 Gloss Store built in {time.time() - t0:.1f}s![/bold green]")
    console.print(
        f"AFTER : total={after['total']:,} | with_def={after['with_def']:,} | "
        f"broken(：〘/⇒/→/〔)={after['broken']:,} | dup_gloss_sources={after['dup_sources']:,}"
    )
    console.print(
        f"  Headword index hits: parts[0]={matched_idx_hist[0]:,}, "
        f"parts[1]={matched_idx_hist[1]:,}, parts[2+]={sum(v for k, v in matched_idx_hist.items() if k >= 2):,}"
    )
    console.print(
        f"  Deduplication: {dedup_alt_hw:,} resolved via distinct headwords, "
        f"{dedup_tagged:,} disambiguated with spelling tag"
    )

    # Sample verification checks
    console.print("\n[bold]Sample verification checks:[/bold]")
    sample_sources = [
        "よう",
        "かんせい",
        "いえる",
        "弁ずる",
        "おる",
        "いる",
        "むこう",
        "こしょう",
        "だいしょう",
        "きゅう",
        "しょうかい",
        "たいしょう",
        "こうしょう",
        "弁",
        "画",
        "余",
        "芸",
        "缶",
        "台",
    ]
    for src in sample_sources:
        srows = conn.execute(
            "SELECT form, gloss FROM cand WHERE source = ? ORDER BY form", (src,)
        ).fetchall()
        console.print(f"  [cyan]{src}[/cyan]: {srows}")

    conn.close()


if __name__ == "__main__":
    main()
