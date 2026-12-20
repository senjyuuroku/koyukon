#!/usr/bin/env python3
"""Build ultra-clean v6 training & dev datasets for LatticeSpanScorer (100% Local!).

Fixes all 6 data-quality bugs identified in the v5 audit while preserving strict zero-leakage
guards (5 held-out TEST_AUTHORS & all benchmark sentences in gold_v1/v2/v3/v4_web +
aozora_twins_test excluded):
  1. Clean HTML extraction: strips `<rt>`/`<rp>` first, inline tags -> `""` (NEVER `"\n"`),
     and only splits lines on block tags (`</p>`, `</div>`, `<br>`, `</h[1-6]>`, `</li>`),
     eliminating the 8.6% broken fragments starting with particles/punctuation.
  2. Clean Kanji->Kana masking filter across all masked streams (`modern_epub_masked`,
     `aozora_masked`, `nipponica_2022`, `britannica`):
       - Rejects `接頭辞`, `接尾辞`, `固有名詞`, and `数詞`.
       - Rejects single-kanji masking (`len(sf) == 1`) when kanji-adjacent, and rejects
         `len(rd) <= 2` Sino-Japanese/short morphemes when kanji-adjacent or after `接頭辞`.
       - Fixes ウ音便 mislabelling: skips masking ワア行五段 verbs ending in `う` when
         followed by `て`/`た` (eliminates mislabelled `沿うて->そふ` / `酔うて->ゑふ`).
       - Multi-span masking: masks 1-3 valid non-bound words per sentence.
  3. Unlocks ALL 4,241 non-test Aozora `新字旧仮名` books via kana-only DP `align_lattice`
     (allowing kanji spans `(sp.source, *sp.candidates)` and folding small/large `っゃゅょ`)
     plus all 80 `旧字新仮名` books via kanji-only DP, with global per-`(source, gold_form)`
     caps across ALL spans (balancing `いる->ゐる` ~6,000 cap vs `いる->いる`).
  4. Unlocks ALL ~1.54M clean 2022 Encyclopedia sentences (`Nipponica 2022` + `Britannica`),
     sampled uniformly across ALL articles via `zlib.crc32` (95% train / 5% dev by article
     hash, zero article leakage) with `high_cap=450` for high-value modern homographs.
  5. Fixes Dual-Homograph Synthesis (`synth_dual_pair` + `synth_dual_same`):
       - 2:1 Opposite-Sense : Same-Sense ratio (16,000 opp + 8,000 same train; 800 + 400 dev).
       - Explicit high-density coverage of all hard homographs.
       - Joins clauses with comma connectors (`が、`, `ので、`, `し、`, `一方で、`, `、`) into
         a SINGLE sentence (NEVER `。`, which `hybrid.py` splits on!).
       - Excludes interchangeable near-synonyms (`ぼうぜん`, `しゅぎょう`, `かんしょう`).
  6. Caps `lattice_miss` to <=3 per `(source, gold_form)` / `source` so no single book floods dev.
  7. Deterministic clean Train/Dev split validated against `candidate_store_v6.sqlite`.

Outputs:
  data/processed/span_train_v6.jsonl
  data/processed/span_dev_v6.jsonl
"""

from __future__ import annotations

import argparse
import html
import json
import multiprocessing as mp
import random
import re
import sqlite3
import time
import zipfile
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from readmdict import MDX
from rich.console import Console
from sudachipy import Dictionary, SplitMode

from seiji_seikana.models.candidates import NULL_FORM, align_lattice
from seiji_seikana.orthography.kanji_tables import SHIN_TO_SEI_AMBIGUOUS
from seiji_seikana.orthography.profile import (
    PROFILE_STANDARD,
    JionMode,
    OrthographyProfile,
)
from seiji_seikana.orthography.reverse import seiji_to_modern
from seiji_seikana.orthography.symbolic import (
    KANA_HOMOGRAPH_CANDIDATES,
    LatticeSpan,
    build_lattice,
)

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
BENCH_DIR = REPO_ROOT / "data" / "benchmark"
CAND_STORE_V6 = PROC_DIR / "candidate_store_v6.sqlite"

COLL = Path.home() / "Documents" / "Epistularum's Tidy MDX Collection [Version 2.0]"
NIPPONICA_DIR = COLL / "12　百科" / "（小学館）日本大百科全書［2022.09版］"
BRITANNICA_DIR = COLL / "12　百科" / "（TBSブリタニカ）ブリタニカ国際大百科事典［小項目第三版］"

# Strict held-out test author exclusion set (always unioned with aozora_twins_test.jsonl)
TEST_AUTHORS: frozenset[str] = frozenset(
    {
        "デカルトルネ",
        "堀辰雄",
        "宮沢賢治",
        "森鴎外",
        "瀬沼夏葉",
    }
)

BENCHMARK_FILES: tuple[Path, ...] = (
    BENCH_DIR / "gold_v1.jsonl",
    BENCH_DIR / "gold_v2_hard.jsonl",
    BENCH_DIR / "gold_v3_ultimate.jsonl",
    BENCH_DIR / "gold_v4_web.jsonl",
    PROC_DIR / "aozora_twins_test.jsonl",
)

KATA_TO_HIRA = str.maketrans(
    "ァアィイゥウェエォオカガキギクグケゲコゴサザシジスズセゼソゾタダチヂッツヅテデトド"
    "ナニヌネノハバパヒビピフブプヘベペホボポマミムメモャヤュユョヨラリルレロヮワヰヱヲンヴヵヶ",
    "ぁあぃいぅうぇえぉおかがきぎくぐけげこごさざしじすずせぜそぞただちぢっつづてでとど"
    "なにぬねのはばぱひびぴふぶぷへべぺほぼぽまみむめもゃやゅゆょよらりるれろゎわゐゑをんゔゕゖ",
)
_FOLD_SMALL = str.maketrans("っゃゅょぁぃぅぇぉゎ", "つやゆよあいうえおわ")

_HIRA_RE = re.compile(r"^[ぁ-んー]+$")
_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")
_AMBIG_KANJI_SET = frozenset(SHIN_TO_SEI_AMBIGUOUS.keys())

# Clean HTML extraction regexes (inline tags -> "", block tags -> "\n")
_HTML_DROP_RE = re.compile(
    r"<rt[^>]*>.*?</rt>|<rp[^>]*>.*?</rp>|"
    r"<style[^>]*>.*?</style>|<script[^>]*>.*?</script>|"
    r"<h[1-6][^>]*>.*?</h[1-6]>|"
    r"<w>.*?</w>|<ww>.*?</ww>|"
    r'<div class="description_linklist">.*',
    re.DOTALL | re.IGNORECASE,
)
_BLOCK_TAG_RE = re.compile(
    r"(?:</p>|</div>|<br\s*/?>|</li>|</tr>|<hr\s*/?>|</blockquote\s*>)",
    re.IGNORECASE,
)
_INLINE_TAG_RE = re.compile(r"<[^>]+>")
_NIPPONICA_FURIGANA_RE = re.compile(r"(?<=[\u4E00-\u9FFF々])\([ぁ-んァ-ヶー・]+\)")
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？])(?![」』）)])")
_BAD_LEADING_CHARS = frozenset("・→⇒：）)]］」』、。，．［[をっゃゅょぁぃぅぇぉ")
_NOISE_SUBSTRINGS = ("底本：", "青空文庫", "入力：", "校正：", "［編集部］", "→")

# Book-level historical kana markers to verify genuine 新字旧仮名 works
_REKISHI_BOOK_MARKERS = (
    "ゐる",
    "ゐた",
    "ゐて",
    "ゐない",
    "をり",
    "をる",
    "思ひ",
    "言ひ",
    "いふ",
    "さうだ",
    "さうして",
    "やうに",
    "やうな",
    "まづ",
    "なほ",
    "づつ",
    "はひ",
    "でせう",
    "ませう",
    "けふ",
    "ゐ",
    "ゑ",
)

# High-value modern & literary homographs (higher encyclopedia & masked caps)
HIGH_VALUE_HOMOGRAPHS: frozenset[str] = frozenset(
    {
        "いえる",
        "かんせい",
        "だいしょう",
        "こしょう",
        "せいちょう",
        "きゅう",
        "おる",
        "かいてん",
        "じき",
        "かちょう",
        "しょうかい",
        "たいしょう",
        "こうしょう",
        "がいちゅう",
        "いけん",
        "こい",
        "かじ",
        "じしん",
        "あい",
        "とうとう",
        "いる",
        "そう",
        "こう",
        "よう",
        "みず",
        "ふじ",
        "かし",
        "じゅう",
        "きょう",
        "むこう",
    }
)

# Hard homographs explicitly targeted in dual synthesis
HARD_DUAL_HOMOGRAPHS: frozenset[str] = frozenset(
    {
        "いえる",
        "かんせい",
        "だいしょう",
        "こしょう",
        "きゅう",
        "おる",
        "がいちゅう",
        "いけん",
        "せいちょう",
        "かいてん",
        "こい",
        "かじ",
        "じしん",
        "そう",
        "いる",
        "あい",
        "しょうかい",
        "たいしょう",
        "こうしょう",
        "よう",
        "とうとう",
    }
)

# Interchangeable near-synonyms excluded from dual-homograph synthesis
DUAL_SYNTH_EXCLUDE: frozenset[str] = frozenset(
    {
        "ぼうぜん",
        "しゅぎょう",
        "かんしょう",
    }
)

# Global per-(source, gold_form) span caps for corpus & partial Aozora streams
GLOBAL_SPAN_CAPS: dict[tuple[str, str], int] = {
    ("いる", "ゐる"): 6000,
    ("いた", "ゐた"): 5000,
    ("いて", "ゐて"): 5000,
    ("いない", "ゐない"): 4000,
    ("そう", "さう"): 7000,
    ("よう", "やう"): 7000,
    ("こう", "かう"): 7000,
    ("おる", "をる"): 6000,
}
DEFAULT_CORPUS_SPAN_CAP = 8000

# Curated exact (kanji_surface, modern_kana) -> rekishi_kana mask overrides
EXTRA_MASK_OVERRIDES: dict[tuple[str, str], str] = {
    ("居る", "おる"): "をる",
    ("折る", "おる"): "をる",
    ("織る", "おる"): "おる",
    ("要る", "いる"): "いる",
    ("入る", "いる"): "いる",
    ("居る", "いる"): "ゐる",
    ("癒える", "いえる"): "いえる",
    ("言える", "いえる"): "いへる",
    ("沿う", "そう"): "そふ",
    ("添う", "そう"): "そふ",
    ("酔う", "よう"): "ゑふ",
    ("用", "よう"): "よう",
    ("漸く", "ようやく"): "やうやく",
    ("要約", "ようやく"): "えうやく",
    ("地震", "じしん"): "ぢしん",
    ("自信", "じしん"): "じしん",
    ("自身", "じしん"): "じしん",
    ("火事", "かじ"): "くわじ",
    ("家事", "かじ"): "かじ",
    ("鍛冶", "かじ"): "かぢ",
    ("舵", "かじ"): "かぢ",
    ("藤", "ふじ"): "ふぢ",
    ("富士", "ふじ"): "ふじ",
    ("恋", "こい"): "こひ",
    ("鯉", "こい"): "こひ",
    ("濃い", "こい"): "こい",
    ("藍", "あい"): "あゐ",
    ("愛", "あい"): "あい",
    ("水", "みず"): "みづ",
    ("違憲", "いけん"): "ゐけん",
    ("意見", "いけん"): "いけん",
    ("外注", "がいちゅう"): "ぐわいちゅう",
    ("害虫", "がいちゅう"): "がいちゅう",
    ("菓子", "かし"): "くわし",
    ("歌詞", "かし"): "かし",
    ("回転", "かいてん"): "くわいてん",
    ("開店", "かいてん"): "かいてん",
    ("完成", "かんせい"): "くわんせい",
    ("官製", "かんせい"): "くわんせい",
    ("管制", "かんせい"): "くわんせい",
    ("感性", "かんせい"): "かんせい",
    ("閑静", "かんせい"): "かんせい",
    ("故障", "こしょう"): "こしゃう",
    ("胡椒", "こしょう"): "こせう",
    ("呼称", "こしょう"): "こしょう",
    ("成長", "せいちょう"): "せいちゃう",
    ("成鳥", "せいちょう"): "せいてう",
    ("代償", "だいしょう"): "だいしゃう",
    ("大小", "だいしょう"): "だいせう",
    ("急", "きゅう"): "きふ",
    ("級", "きゅう"): "きふ",
    ("球", "きゅう"): "きう",
    ("旧", "きゅう"): "きう",
    ("灸", "きゅう"): "きう",
    ("宮", "きゅう"): "きゅう",
    ("弓", "きゅう"): "きゅう",
    ("商会", "しょうかい"): "しゃうくわい",
    ("紹介", "しょうかい"): "せうかい",
    ("照会", "しょうかい"): "せうくわい",
    ("詳解", "しょうかい"): "しゃうかい",
    ("対象", "たいしょう"): "たいしゃう",
    ("大将", "たいしょう"): "たいしゃう",
    ("大正", "たいしょう"): "たいしゃう",
    ("対照", "たいしょう"): "たいせう",
    ("対称", "たいしょう"): "たいしょう",
    ("大勝", "たいしょう"): "たいしょう",
    ("交渉", "こうしょう"): "かうせふ",
    ("高尚", "こうしょう"): "かうしゃう",
    ("考証", "こうしょう"): "かうしょう",
    ("鉱床", "こうしょう"): "くわうしゃう",
    ("口承", "こうしょう"): "こうしょう",
    ("公証", "こうしょう"): "こうしょう",
    ("工廠", "こうしょう"): "こうしゃう",
    ("課長", "かちょう"): "くわちゃう",
    ("家長", "かちょう"): "かちゃう",
    ("花鳥", "かちょう"): "くわてう",
    ("加重", "かちょう"): "かちょう",
    ("滔々", "とうとう"): "たうたう",
    ("滔滔", "とうとう"): "たうたう",
    ("到頭", "とうとう"): "たうとう",
    ("等々", "とうとう"): "とうとう",
    ("今日", "きょう"): "けふ",
    ("直に", "じきに"): "ぢきに",
    ("時期", "じき"): "じき",
    ("無効", "むこう"): "むかう",
}


def _profile_dict(p: OrthographyProfile) -> dict[str, str]:
    return {
        "kakikae": p.kakikae.value,
        "jion": p.jion.value,
        "you": p.you.value,
        "mazegaki": p.mazegaki.value,
    }


def _is_kanji_char(ch: str) -> bool:
    return ("\u4E00" <= ch <= "\u9FFF") or ch in ("々", "ヶ")


def clean_html_to_sentences(
    raw_html: str,
    *,
    min_len: int = 12,
    max_len: int = 135,
    require_period: bool = False,
) -> list[str]:
    """Extract clean, unbroken Japanese sentences from EPUB/MDX HTML.

    1. Strips `<rt>`, `<rp>`, `<style>`, `<script>`, `<h1-6>`, `<w>`, `<ww>`, link lists.
    2. Converts ONLY block tags (`</p>`, `</div>`, `<br>`, `</li>`, `</tr>`, `<hr>`) to `\\n`.
    3. Converts ALL remaining inline tags (`<span>`, `<a>`, `<ruby>`, `<rb>`, `<em>`, ...) to `""`.
    4. Unescapes HTML entities and strips inline Nipponica kanji(hiragana) furigana.
    """
    txt = _HTML_DROP_RE.sub("", raw_html)
    txt = _BLOCK_TAG_RE.sub("\n", txt)
    txt = _INLINE_TAG_RE.sub("", txt)
    txt = html.unescape(txt)
    txt = _NIPPONICA_FURIGANA_RE.sub("", txt)

    out: list[str] = []
    for line in txt.splitlines():
        line = re.sub(r"[ \t\u00a0\u3000]+", " ", line).strip()
        if len(line) < min_len or not _KANJI_RE.search(line):
            continue
        if any(ns in line for ns in _NOISE_SUBSTRINGS):
            continue
        for sent in _SENT_SPLIT_RE.split(line):
            sent = sent.strip()
            if not (min_len <= len(sent) <= max_len):
                continue
            if sent[0] in _BAD_LEADING_CHARS:
                continue
            if require_period and not sent.endswith("。"):
                continue
            if not _KANJI_RE.search(sent):
                continue
            if any(ns in sent for ns in _NOISE_SUBSTRINGS):
                continue
            out.append(sent)
    return out


def load_exclusions() -> tuple[set[str], set[str]]:
    """Load strict zero-leakage test author & benchmark sentence exclusion sets."""
    test_authors = set(TEST_AUTHORS)
    twins_test = PROC_DIR / "aozora_twins_test.jsonl"
    if twins_test.exists():
        for line in twins_test.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if r.get("author"):
                    test_authors.add(r["author"])

    bench_texts: set[str] = set()
    for p in BENCHMARK_FILES:
        if not p.exists():
            continue
        for line in p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("modern"):
                bench_texts.add(r["modern"].strip())
            if r.get("seiji"):
                bench_texts.add(r["seiji"].strip())
    return test_authors, bench_texts


def build_auto_mask_table() -> dict[tuple[str, str], str]:
    """Build exact (kanji_surface, modern_kana) -> rekishi_kana lookup from Daijirin4."""
    d4 = json.loads((PROC_DIR / "daijirin4_full_map.json").read_text(encoding="utf-8"))
    table: dict[tuple[str, str], str] = {}
    for mod_kana, rek_dict in d4.items():
        if not _HIRA_RE.match(mod_kana) or len(mod_kana) < 2:
            continue
        if len(rek_dict) < 2 and mod_kana not in KANA_HOMOGRAPH_CANDIDATES:
            continue
        hw_to_reks: dict[str, set[str]] = defaultdict(set)
        for rek_k, hws in rek_dict.items():
            for h in hws:
                if _KANJI_RE.search(h):
                    hw_to_reks[h].add(rek_k)
        for h, reks in hw_to_reks.items():
            if len(reks) == 1:
                table[(h, mod_kana)] = next(iter(reks))
    table.update(EXTRA_MASK_OVERRIDES)
    return table


def collect_clean_mask_hits(
    sent: str,
    tok,
    mask_table: dict[tuple[str, str], str],
) -> list[tuple[int, int, str, str]]:
    """Return validated `(char_start, char_end, mod_kana, rek_kana)` masking hits in `sent`.

    Enforces ALL v6 masking purity rules:
      - Rejects `接頭辞`, `接尾辞`, `固有名詞`, `数詞`.
      - Rejects `len(sf) == 1` when preceded OR followed by a kanji, or preceded by `接頭辞`.
      - Rejects `len(rd) <= 2` Sino-Japanese / short morphemes when kanji-adjacent.
      - Rejects ワア行五段 verbs ending in `う` immediately followed by `て`/`た` (ウ音便 fix).
    """
    ms = list(tok.tokenize(sent, SplitMode.C))
    hits: list[tuple[int, int, str, str]] = []
    pos = 0
    n_sent = len(sent)
    prev_pos0 = ""

    for m in ms:
        sf = m.surface()
        end = pos + len(sf)
        pos_tag = m.part_of_speech()
        pos0 = pos_tag[0]
        pos1 = pos_tag[1] if len(pos_tag) > 1 else ""

        if _KANJI_RE.search(sf):
            rd = m.reading_form().translate(KATA_TO_HIRA)
            rek = mask_table.get((sf, rd))
            if rek is not None:
                # 1. Reject bound affixes, proper nouns, and numerals
                if pos0 in ("接頭辞", "接尾辞") or pos1 in ("固有名詞", "数詞"):
                    pos = end
                    prev_pos0 = pos0
                    continue

                prev_is_kanji = pos > 0 and _is_kanji_char(sent[pos - 1])
                next_is_kanji = end < n_sent and _is_kanji_char(sent[end])
                n_kanji = sum(1 for c in sf if _is_kanji_char(c))

                # 2. Reject single-kanji tokens (incl. 1-kanji+okurigana like 顔覆い) when
                #    kanji-adjacent or immediately after a prefix (kills 一よう女史, おえつ, 顔おおい)
                if (len(sf) == 1 or n_kanji == 1) and (
                    prev_is_kanji or next_is_kanji or prev_pos0 == "接頭辞"
                ):
                    pos = end
                    prev_pos0 = pos0
                    continue

                # 3. Reject len(rd) <= 2 morphemes when kanji-adjacent
                if len(rd) <= 2 and (prev_is_kanji or next_is_kanji):
                    pos = end
                    prev_pos0 = pos0
                    continue

                # 4. Fix ウ音便 label bug: skip ワア行五段 verbs ending in う before て/た
                rest = sent[end:]
                if pos0 == "動詞" and rd.endswith("う") and rest.startswith(("て", "た")):
                    pos = end
                    prev_pos0 = pos0
                    continue

                hits.append((pos, end, rd, rek))

        pos = end
        prev_pos0 = pos0
    return hits


def apply_multi_mask(
    sent: str,
    chosen_hits: list[tuple[int, int, str, str]],
    kind: str,
    stream: str,
    is_dev: bool,
    bench_texts: set[str],
) -> dict | None:
    """Mask 1-3 non-overlapping hits in `sent` and verify ALL spans in `build_lattice`."""
    if not chosen_hits:
        return None
    ordered = sorted(chosen_hits, key=lambda x: x[0])
    # Reject overlapping spans
    for i in range(len(ordered) - 1):
        if ordered[i][1] > ordered[i + 1][0]:
            return None

    parts: list[str] = []
    targets: list[tuple[int, int, str, str]] = []
    prev_end = 0
    shift = 0
    for s0, e0, rd, rek in ordered:
        parts.append(sent[prev_end:s0])
        parts.append(rd)
        t_b = s0 + shift
        t_e = t_b + len(rd)
        targets.append((t_b, t_e, rd, rek))
        shift += len(rd) - (e0 - s0)
        prev_end = e0
    parts.append(sent[prev_end:])
    masked = "".join(parts)

    if masked in bench_texts or len(masked) > 150:
        return None

    mspans = build_lattice(masked, PROFILE_STANDARD)
    target_map = {(t_b, t_e): (rd, rek) for t_b, t_e, rd, rek in targets}
    labels: list[dict] = []
    p_cur = 0
    a_idx = 0
    for sp in mspans:
        p_end = p_cur + len(sp.source)
        if sp.is_ambiguous:
            hit = target_map.get((p_cur, p_end))
            if hit is not None:
                rd, rek = hit
                if a_idx < 15 and sp.source == rd and rek in sp.candidates:
                    labels.append(
                        {
                            "amb_idx": a_idx,
                            "source": rd,
                            "gold_form": rek,
                            "kind": kind,
                        }
                    )
            a_idx += 1
        p_cur = p_end

    if len(labels) != len(targets):
        return None

    return {
        "modern": masked,
        "profile": _profile_dict(PROFILE_STANDARD),
        "labels": labels,
        "pairs": [],
        "stream": stream,
        "is_dev": is_dev,
    }


def align_lattice_kana_only(spans: list[LatticeSpan], gold_raw: str) -> list[int] | None:
    """Exact DP alignment for `新字旧仮名` books: allows kanji spans to match their modern
    surface `(sp.source, *sp.candidates)` and folds small/large `っゃゅょ` during alignment.

    Returns the chosen candidate index into `sp.candidates` for pure-kana spans (and -1 for
    kanji spans that matched `sp.source` instead of a historical kanji candidate).
    """
    gold_f = gold_raw.translate(_FOLD_SMALL)
    n_gold = len(gold_f)
    span_cands: list[tuple[tuple[str, ...], tuple[int, ...]]] = []

    for sp in spans:
        if _KANJI_RE.search(sp.source):
            # Allow modern surface (idx=-1) plus all historical candidates (idx=0..k-1)
            raw_cands: list[str] = [sp.source]
            orig_idxs: list[int] = [-1]
            seen = {sp.source}
            for ci, c in enumerate(sp.candidates):
                if c not in seen:
                    seen.add(c)
                    raw_cands.append(c)
                    orig_idxs.append(ci)
                elif c == sp.source:
                    orig_idxs[0] = ci
            folded = tuple(c.translate(_FOLD_SMALL) for c in raw_cands)
            span_cands.append((folded, tuple(orig_idxs)))
        else:
            folded = tuple(c.translate(_FOLD_SMALL) for c in sp.candidates)
            span_cands.append((folded, tuple(range(len(sp.candidates)))))

    layers: list[dict[int, tuple[int, int]]] = [{0: (-1, -1)}]
    for folded_cands, orig_idxs in span_cands:
        prev = layers[-1]
        if not prev:
            return None
        nxt: dict[int, tuple[int, int]] = {}
        for pos in prev:
            for local_i, cand_f in enumerate(folded_cands):
                clen = len(cand_f)
                end = pos + clen
                if end <= n_gold and gold_f[pos:end] == cand_f:
                    oi = orig_idxs[local_i]
                    if end not in nxt or (oi >= 0 and (nxt[end][1] < 0 or oi < nxt[end][1])):
                        nxt[end] = (pos, oi)
        layers.append(nxt)

    if n_gold not in layers[-1]:
        return None

    chosen = [-1] * len(spans)
    cur = n_gold
    for i in range(len(spans), 0, -1):
        prev_pos, oi = layers[i][cur]
        chosen[i - 1] = oi
        cur = prev_pos
    return chosen


def align_lattice_kanji_only(spans: list[LatticeSpan], gold_raw: str) -> list[int] | None:
    """Exact DP alignment for `旧字新仮名` books: allows pure-kana spans to match modern surface."""
    n_gold = len(gold_raw)
    span_cands: list[tuple[tuple[str, ...], tuple[int, ...]]] = []

    for sp in spans:
        if not _KANJI_RE.search(sp.source):
            raw_cands = [sp.source]
            orig_idxs = [-1]
            seen = {sp.source}
            for ci, c in enumerate(sp.candidates):
                if c not in seen:
                    seen.add(c)
                    raw_cands.append(c)
                    orig_idxs.append(ci)
                elif c == sp.source:
                    orig_idxs[0] = ci
            span_cands.append((tuple(raw_cands), tuple(orig_idxs)))
        else:
            span_cands.append((tuple(sp.candidates), tuple(range(len(sp.candidates)))))

    layers: list[dict[int, tuple[int, int]]] = [{0: (-1, -1)}]
    for cands, orig_idxs in span_cands:
        prev = layers[-1]
        if not prev:
            return None
        nxt: dict[int, tuple[int, int]] = {}
        for pos in prev:
            for local_i, cand in enumerate(cands):
                end = pos + len(cand)
                if end <= n_gold and gold_raw[pos:end] == cand:
                    oi = orig_idxs[local_i]
                    if end not in nxt or (oi >= 0 and (nxt[end][1] < 0 or oi < nxt[end][1])):
                        nxt[end] = (pos, oi)
        layers.append(nxt)

    if n_gold not in layers[-1]:
        return None

    chosen = [-1] * len(spans)
    cur = n_gold
    for i in range(len(spans), 0, -1):
        prev_pos, oi = layers[i][cur]
        chosen[i - 1] = oi
        cur = prev_pos
    return chosen


def _find_single_null_span(spans: list[LatticeSpan], gold: str) -> tuple[int, str] | None:
    """If `gold` misses the lattice at exactly ONE ambiguous span, return (amb_idx, gold_sub)."""
    amb_list = [(i, sp) for i, sp in enumerate(spans) if sp.is_ambiguous]
    if not amb_list:
        return None
    pos_l = 0
    first_bad = -1
    for i, sp in enumerate(spans):
        if not sp.is_ambiguous:
            c = sp.best
            if gold.startswith(c, pos_l):
                pos_l += len(c)
            else:
                return None
        else:
            matched = [c for c in sp.candidates if gold.startswith(c, pos_l)]
            if matched:
                pos_l += len(matched[0])
            else:
                first_bad = i
                break
    if first_bad < 0:
        return None

    pos_r = len(gold)
    for i in range(len(spans) - 1, first_bad, -1):
        sp = spans[i]
        matched = [
            c for c in sp.candidates if pos_r >= len(c) and gold[pos_r - len(c) : pos_r] == c
        ]
        if not matched:
            return None
        pos_r -= len(matched[0])

    if pos_r <= pos_l or (pos_r - pos_l) > len(spans[first_bad].source) + 3:
        return None
    gold_sub = gold[pos_l:pos_r]
    if gold_sub in spans[first_bad].candidates:
        return None
    amb_idx = sum(1 for k in range(first_bad) if spans[k].is_ambiguous)
    return amb_idx, gold_sub


def _extract_epub_sentences(epub_path: str) -> list[str]:
    """Extract clean, unbroken Japanese sentences from an Aozora EPUB."""
    out: list[str] = []
    try:
        with zipfile.ZipFile(epub_path) as zf:
            names = [
                n
                for n in zf.namelist()
                if n.endswith((".xhtml", ".html"))
                and not any(
                    sk in n.lower() for sk in ("title", "nav", "toc", "colophon", "cover")
                )
            ]
            for name in names:
                raw = zf.read(name).decode("utf-8", errors="ignore")
                bm = re.search(r"<body[^>]*>(.*?)</body>", raw, re.DOTALL | re.IGNORECASE)
                if not bm:
                    continue
                out.extend(clean_html_to_sentences(bm.group(1), min_len=12, max_len=135))
    except (zipfile.BadZipFile, OSError, KeyError):
        return []
    return out


# ---- Multiprocessing workers ----
_W_TOK = None
_W_MASK: dict[tuple[str, str], str] = {}
_W_BENCH: set[str] = set()


def _init_worker(mask_table: dict[tuple[str, str], str], bench_texts: set[str]) -> None:
    global _W_TOK, _W_MASK, _W_BENCH
    _W_TOK = Dictionary(dict="full").tokenizer()
    _W_MASK = mask_table
    _W_BENCH = bench_texts


def _mask_sentence_with_multispan(
    sent: str,
    is_dev: bool,
    stream: str,
    kind: str,
    local_counts: Counter[tuple[str, str]],
    high_cap_local: int,
    base_cap_local: int,
    rng: random.Random,
) -> list[dict]:
    """Emit natural opposite-sense dual (if present) and/or 1-3 span masked row for `sent`."""
    out: list[dict] = []
    hits = collect_clean_mask_hits(sent, _W_TOK, _W_MASK)
    if not hits:
        return out

    # 1. Check natural opposite-sense dual within the same sentence
    by_rd: dict[str, list[tuple[int, int, str, str]]] = defaultdict(list)
    for h in hits:
        by_rd[h[2]].append(h)
    for rd, hlist in by_rd.items():
        if rd in DUAL_SYNTH_EXCLUDE:
            continue
        reks = {h[3] for h in hlist}
        if len(reks) >= 2:
            chosen_two = []
            seen_r: set[str] = set()
            for h in hlist:
                if h[3] not in seen_r:
                    seen_r.add(h[3])
                    chosen_two.append(h)
                    if len(chosen_two) == 2:
                        break
            row = apply_multi_mask(
                sent, chosen_two, "masked_dual", "masked_dual_nat", is_dev, _W_BENCH
            )
            if row is not None and len(row["labels"]) == 2:
                a0 = row["labels"][0]["amb_idx"]
                a1 = row["labels"][1]["amb_idx"]
                row["pairs"] = [[a0, a1]]
                out.append(row)

    # 2. Select 1-3 valid non-bound hits under local caps
    eligible = [
        h
        for h in hits
        if local_counts[(h[2], h[3])]
        < (high_cap_local if h[2] in HIGH_VALUE_HOMOGRAPHS else base_cap_local)
    ]
    if not eligible:
        return out

    # Prioritize high-value homographs first, then sample 1-3 hits for rich multi-span context
    eligible.sort(key=lambda h: (0 if h[2] in HIGH_VALUE_HOMOGRAPHS else 1, h[0]))
    if len(eligible) >= 2 and rng.random() < 0.65:
        k = min(len(eligible), rng.choice((2, 2, 3)))
        chosen = eligible[:k]
    else:
        chosen = [eligible[0]]

    row = apply_multi_mask(sent, chosen, kind, stream, is_dev, _W_BENCH)
    if row is None and len(chosen) > 1:
        # Fallback to single-span masking if multi-mask shifted tokenization boundaries
        row = apply_multi_mask(sent, [chosen[0]], kind, stream, is_dev, _W_BENCH)
    if row is not None:
        for lb in row["labels"]:
            local_counts[(lb["source"], lb["gold_form"])] += 1
        out.append(row)
    return out


def _process_aozora_chunk(
    rows: list[tuple[str, str, bool]],
) -> tuple[list[dict], list[dict], list[dict]]:
    """Process `aozora_reverse_train` / `aozora_twins_train` rows: corpus + nulls + clean masking."""
    corpus_rows: list[dict] = []
    null_rows: list[dict] = []
    masked_rows: list[dict] = []
    local_counts: Counter[tuple[str, str]] = Counter()
    rng = random.Random(101 + len(rows))

    for modern, seiji, is_dev in rows:
        modern = modern.strip()
        seiji = seiji.strip()
        if not (8 <= len(modern) <= 220) or modern in _W_BENCH or seiji in _W_BENCH:
            continue
        if modern[0] in _BAD_LEADING_CHARS:
            continue
        spans = build_lattice(modern, PROFILE_STANDARD)
        amb_spans = [(i, sp) for i, sp in enumerate(spans) if sp.is_ambiguous]
        if amb_spans:
            chosen = align_lattice(spans, seiji)
            if chosen is not None:
                labels = []
                for amb_idx, (sp_i, sp) in enumerate(amb_spans):
                    if amb_idx >= 15:
                        break
                    labels.append(
                        {
                            "amb_idx": amb_idx,
                            "source": sp.source,
                            "gold_form": sp.candidates[chosen[sp_i]],
                            "kind": sp.reason,
                        }
                    )
                if labels:
                    corpus_rows.append(
                        {
                            "modern": modern,
                            "profile": _profile_dict(PROFILE_STANDARD),
                            "labels": labels,
                            "pairs": [],
                            "stream": "aozora_corpus",
                            "is_dev": is_dev,
                        }
                    )
            else:
                miss = _find_single_null_span(spans, seiji)
                if miss is not None and miss[0] < 15:
                    amb_idx, gold_sub = miss
                    null_rows.append(
                        {
                            "modern": modern,
                            "profile": _profile_dict(PROFILE_STANDARD),
                            "labels": [
                                {
                                    "amb_idx": amb_idx,
                                    "source": amb_spans[amb_idx][1].source,
                                    "gold_form": NULL_FORM,
                                    "kind": "lattice_miss",
                                }
                            ],
                            "pairs": [],
                            "stream": "lattice_miss",
                            "is_dev": is_dev,
                            "_gold_sub": gold_sub,
                        }
                    )

        if 12 <= len(modern) <= 130:
            masked_rows.extend(
                _mask_sentence_with_multispan(
                    modern,
                    is_dev=is_dev,
                    stream="aozora_masked",
                    kind="masked_kana",
                    local_counts=local_counts,
                    high_cap_local=40,
                    base_cap_local=18,
                    rng=rng,
                )
            )
    return corpus_rows, null_rows, masked_rows


def _process_partial_aozora_chunk(items: list[tuple[str, bool, str]]) -> list[dict]:
    """Process ALL non-test `新字旧仮名` (kana-only DP) & `旧字新仮名` (kanji-only DP) EPUBs."""
    out: list[dict] = []
    for epub_path, is_dev, mode in items:
        sents = _extract_epub_sentences(epub_path)
        if not sents:
            continue

        # Book-level historical-kana authenticity verification for 新字旧仮名
        if mode == "shinji_kyukana":
            marked = sum(
                1 for s in sents if any(mk in s for mk in _REKISHI_BOOK_MARKERS)
            )
            if marked < 2 or (marked / len(sents)) < 0.04:
                continue

        for gold_raw in sents:
            if gold_raw in _W_BENCH:
                continue
            modern = seiji_to_modern(
                gold_raw, reverse_kakikae=False, normalize_large_sokuon=True
            ).strip()
            if (
                not (12 <= len(modern) <= 145)
                or modern in _W_BENCH
                or modern[0] in _BAD_LEADING_CHARS
            ):
                continue

            spans = build_lattice(modern, PROFILE_STANDARD)
            amb_spans = [(i, sp) for i, sp in enumerate(spans) if sp.is_ambiguous]
            if not amb_spans:
                continue

            labels: list[dict] = []
            if mode == "shinji_kyukana":
                chosen = align_lattice_kana_only(spans, gold_raw)
                if chosen is None:
                    continue
                for amb_idx, (sp_i, sp) in enumerate(amb_spans):
                    if amb_idx >= 15:
                        break
                    if _HIRA_RE.match(sp.source) and sp.source != "い":
                        ci = chosen[sp_i]
                        if 0 <= ci < len(sp.candidates):
                            labels.append(
                                {
                                    "amb_idx": amb_idx,
                                    "source": sp.source,
                                    "gold_form": sp.candidates[ci],
                                    "kind": "aozora_shinji_kyukana",
                                }
                            )
            elif mode == "kyuji_shinkana":
                chosen = align_lattice_kanji_only(spans, gold_raw)
                if chosen is None:
                    continue
                for amb_idx, (sp_i, sp) in enumerate(amb_spans):
                    if amb_idx >= 15:
                        break
                    if any(c in _AMBIG_KANJI_SET for c in sp.source):
                        ci = chosen[sp_i]
                        if 0 <= ci < len(sp.candidates):
                            labels.append(
                                {
                                    "amb_idx": amb_idx,
                                    "source": sp.source,
                                    "gold_form": sp.candidates[ci],
                                    "kind": "aozora_kyuji_shinkana",
                                }
                            )

            if labels:
                out.append(
                    {
                        "modern": modern,
                        "profile": _profile_dict(PROFILE_STANDARD),
                        "labels": labels,
                        "pairs": [],
                        "stream": mode,
                        "is_dev": is_dev,
                    }
                )
    return out


def _process_modern_epubs_chunk(items: list[tuple[str, bool]]) -> list[dict]:
    """Scan modern `新字新仮名` EPUBs with clean HTML extraction & clean multi-span masking."""
    out: list[dict] = []
    local_counts: Counter[tuple[str, str]] = Counter()
    rng = random.Random(202 + len(items))

    for epub_path, is_dev in items:
        sents = _extract_epub_sentences(epub_path)
        for sent in sents:
            if sent in _W_BENCH or not (12 <= len(sent) <= 125):
                continue
            out.extend(
                _mask_sentence_with_multispan(
                    sent,
                    is_dev=is_dev,
                    stream="modern_epub_masked",
                    kind="masked_epub",
                    local_counts=local_counts,
                    high_cap_local=45,
                    base_cap_local=20,
                    rng=rng,
                )
            )
    return out


def _mask_encyclopedia_chunk(items: list[tuple[str, bool, str]]) -> list[dict]:
    """Run clean multi-span Kanji->Kana masking over modern encyclopedia sentences."""
    out: list[dict] = []
    local_counts: Counter[tuple[str, str]] = Counter()
    rng = random.Random(303 + len(items))

    for sent, is_dev, stream in items:
        if sent in _W_BENCH or not (14 <= len(sent) <= 130):
            continue
        out.extend(
            _mask_sentence_with_multispan(
                sent,
                is_dev=is_dev,
                stream=stream,
                kind=stream,
                local_counts=local_counts,
                high_cap_local=90,
                base_cap_local=35,
                rng=rng,
            )
        )
    return out


def extract_all_encyclopedia_sentences(
    mdx_dir: Path,
    stream_name: str,
    *,
    max_articles: int | None = None,
) -> list[tuple[str, bool, str]]:
    """Extract clean modern Japanese prose sentences across ALL articles in an encyclopedia MDX.

    Splits train/dev strictly by article key hash (`zlib.crc32(k) % 20 == 0` -> 5% dev,
    95% train) so there is ZERO article leakage between train and dev, and returns sentences
    deterministically ordered by `zlib.crc32` for uniform coverage across all articles!
    """
    files = sorted(mdx_dir.glob("*.mdx"))
    if not files:
        console.print(f"[yellow]MDX not found in {mdx_dir}; skipping[/yellow]")
        return []
    t0 = time.time()
    mdx = MDX(str(files[0]))
    ranked: list[tuple[int, str, bool, str]] = []
    n_articles = 0

    for k, v in mdx.items():
        if max_articles is not None and n_articles >= max_articles:
            break
        raw = v.decode("utf-8", errors="ignore")
        if raw.startswith("@@@LINK="):
            continue
        n_articles += 1
        art_hash = zlib.crc32(k)
        is_dev = (art_hash % 20) == 0
        for sent in clean_html_to_sentences(raw, min_len=16, max_len=125, require_period=True):
            s_hash = zlib.crc32(sent.encode("utf-8"))
            ranked.append((s_hash, sent, is_dev, stream_name))

    # Deterministic uniform ordering across ALL articles (eliminates alphabetical bias!)
    ranked.sort(key=lambda x: x[0])
    sents = [(s, d, st) for _, s, d, st in ranked]
    console.print(
        f"  Extracted {len(sents):,} clean sentences across {n_articles:,} articles from "
        f"{mdx_dir.name} in {time.time() - t0:.1f}s"
    )
    return sents


def apply_global_span_caps(
    rows: list[dict],
    rng: random.Random,
    *,
    max_rows: int | None = None,
    global_counts: Counter[tuple[str, str]] | None = None,
    scale: float = 1.0,
) -> list[dict]:
    """Enforce global per-`(source, gold_form)` caps across ALL spans (including multi-span rows).

    Filters out individual over-capped spans from `r["labels"]` rather than dropping co-occurring
    rare spans; drops a row only when no uncapped labels remain.
    """
    if global_counts is None:
        global_counts = Counter()
    shuffled = list(rows)
    rng.shuffle(shuffled)
    kept: list[dict] = []

    for r in shuffled:
        if max_rows is not None and len(kept) >= max_rows:
            break
        kept_labels: list[dict] = []
        for lb in r["labels"]:
            key = (lb["source"], lb["gold_form"])
            cap = int(GLOBAL_SPAN_CAPS.get(key, DEFAULT_CORPUS_SPAN_CAP) * scale)
            if global_counts[key] < cap:
                kept_labels.append(lb)
        if kept_labels:
            for lb in kept_labels:
                global_counts[(lb["source"], lb["gold_form"])] += 1
            if len(kept_labels) == len(r["labels"]):
                kept.append(r)
            else:
                kept.append({**r, "labels": kept_labels})
    return kept


def balance_masked_rows(
    rows: list[dict],
    rng: random.Random,
    *,
    cap: int,
    high_cap: int,
    max_total: int | None = None,
) -> list[dict]:
    """Balance masked rows per `(source, gold_form)` across all spans, keeping multi-form sources."""
    shuffled = list(rows)
    rng.shuffle(shuffled)
    pair_counts: Counter[tuple[str, str]] = Counter()
    forms_per_src: dict[str, set[str]] = defaultdict(set)
    for r in shuffled:
        for lb in r["labels"]:
            forms_per_src[lb["source"]].add(lb["gold_form"])

    kept: list[dict] = []
    for r in shuffled:
        if max_total is not None and len(kept) >= max_total:
            break
        if r.get("pairs"):
            kept.append(r)
            continue
        good_labels: list[dict] = []
        for lb in r["labels"]:
            src, form = lb["source"], lb["gold_form"]
            if len(forms_per_src[src]) < 2 and src not in KANA_HOMOGRAPH_CANDIDATES:
                continue
            lim = high_cap if src in HIGH_VALUE_HOMOGRAPHS else cap
            if pair_counts[(src, form)] < lim:
                good_labels.append(lb)
        if good_labels:
            for lb in good_labels:
                pair_counts[(lb["source"], lb["gold_form"])] += 1
            kept.append(r if len(good_labels) == len(r["labels"]) else {**r, "labels": good_labels})
    return kept


def cap_lattice_miss_rows(
    rows: list[dict],
    rng: random.Random,
    *,
    max_per_pair: int = 3,
    max_per_source: int = 3,
    max_total: int = 2000,
) -> list[dict]:
    """Cap `lattice_miss` rows to <=3 per `(source, gold_sub)` and <=3 per `source`."""
    shuffled = list(rows)
    rng.shuffle(shuffled)
    pair_cnt: Counter[tuple[str, str]] = Counter()
    src_cnt: Counter[str] = Counter()
    kept: list[dict] = []
    for r in shuffled:
        if len(kept) >= max_total:
            break
        lb = r["labels"][0]
        src = lb["source"]
        gsub = r.get("_gold_sub", lb["gold_form"])
        if pair_cnt[(src, gsub)] >= max_per_pair or src_cnt[src] >= max_per_source:
            continue
        pair_cnt[(src, gsub)] += 1
        src_cnt[src] += 1
        clean_r = {k: v for k, v in r.items() if not k.startswith("_") and k != "is_dev"}
        kept.append(clean_r)
    return kept


def _join_clauses_single_sentence(s1: str, s2: str, rng: random.Random, same_sense: bool) -> tuple[str, int] | None:
    """Join two clean clauses into a SINGLE sentence using comma connectors (NEVER `。`).

    Returns `(combined_text, offset_of_s2)` or `None` if either clause contains internal `。`.
    """
    c1 = s1.strip()
    c2 = s2.strip()
    if not c1 or not c2:
        return None
    # Strip trailing sentence-final punctuation from c1; reject if internal `。` remains
    c1_body = c1.rstrip("。！？")
    if not c1_body or "。" in c1_body or c1_body.endswith(("」", "』")):
        return None
    if "。" in c2[:-1] or c2[0] in _BAD_LEADING_CHARS:
        return None

    last_ch = c1_body[-1]
    if last_ch in "るたすくぐむぶぬういだ":
        conns = (
            ("し、", "ので、", "、また、", "、")
            if same_sense
            else ("が、", "一方で、", "ので、", "し、", "、")
        )
    else:
        conns = (
            ("であり、", "、また、", "、")
            if same_sense
            else ("であり、一方で、", "、一方で、", "、")
        )
    conn = rng.choice(conns)
    combined = f"{c1_body}{conn}{c2}"
    if len(combined) > 150 or "。" in combined[:-1]:
        return None
    return combined, len(c1_body) + len(conn)


def synthesize_dual_pairs(
    pool: list[dict],
    rng: random.Random,
    max_pairs: int,
    *,
    same_sense: bool,
    target_sources: frozenset[str] | None = None,
) -> list[dict]:
    """Synthesize single-sentence comma-joined dual-homograph rows (opposite or same sense).

    Excludes interchangeable near-synonyms (`DUAL_SYNTH_EXCLUDE`) and verifies both spans
    align cleanly in `build_lattice(combined, PROFILE_STANDARD)`.
    """
    by_src_form: dict[str, dict[str, list[tuple[str, int]]]] = defaultdict(lambda: defaultdict(list))
    for r in pool:
        modern = r["modern"]
        if len(modern) > 68 or "。" in modern[:-1] or modern[0] in _BAD_LEADING_CHARS:
            continue
        for lb in r["labels"]:
            src = lb["source"]
            if src in DUAL_SYNTH_EXCLUDE:
                continue
            if target_sources is not None and src not in target_sources:
                continue
            by_src_form[src][lb["gold_form"]].append((modern, int(lb["amb_idx"])))

    multi_sources = [s for s, fd in by_src_form.items() if len(fd) >= 2]
    if not multi_sources:
        return []
    rng.shuffle(multi_sources)

    # Cache (modern, amb_idx) -> (char_start, char_end) for speed
    bounds_cache: dict[tuple[str, int], tuple[int, int] | None] = {}

    def _get_bounds(text_s: str, target_a: int) -> tuple[int, int] | None:
        key = (text_s, target_a)
        if key not in bounds_cache:
            p, a = 0, 0
            found = None
            for sp in build_lattice(text_s, PROFILE_STANDARD):
                if sp.is_ambiguous:
                    if a == target_a:
                        found = (p, p + len(sp.source))
                        break
                    a += 1
                p += len(sp.source)
            bounds_cache[key] = found
        return bounds_cache[key]

    out: list[dict] = []
    per_src_cap = max(8, max_pairs // max(len(multi_sources), 1) + 8)

    for src in multi_sources:
        forms = list(by_src_form[src].keys())
        made = 0
        for _ in range(per_src_cap * 4):
            if made >= per_src_cap or len(out) >= max_pairs:
                break
            if same_sense:
                f1 = rng.choice(forms)
                f2 = f1
                cands_f1 = by_src_form[src][f1]
                if len(cands_f1) < 2:
                    continue
                (m1, a1_orig), (m2, a2_orig) = rng.sample(cands_f1, 2)
            else:
                f1, f2 = rng.sample(forms, 2)
                m1, a1_orig = rng.choice(by_src_form[src][f1])
                m2, a2_orig = rng.choice(by_src_form[src][f2])

            joined = _join_clauses_single_sentence(m1, m2, rng, same_sense=same_sense)
            if joined is None:
                continue
            combined, offset2 = joined

            b1 = _get_bounds(m1, a1_orig)
            b2 = _get_bounds(m2, a2_orig)
            if b1 is None or b2 is None:
                continue
            t1_b, t1_e = b1
            t2_b, t2_e = b2[0] + offset2, b2[1] + offset2

            p_cur, a_idx = 0, 0
            a1 = a2 = -1
            for sp in build_lattice(combined, PROFILE_STANDARD):
                p_end = p_cur + len(sp.source)
                if sp.is_ambiguous:
                    if p_cur == t1_b and p_end == t1_e and sp.source == src and f1 in sp.candidates:
                        a1 = a_idx
                    if p_cur == t2_b and p_end == t2_e and sp.source == src and f2 in sp.candidates:
                        a2 = a_idx
                    a_idx += 1
                p_cur = p_end

            if 0 <= a1 < 15 and 0 <= a2 < 15 and a1 != a2:
                out.append(
                    {
                        "modern": combined,
                        "profile": _profile_dict(PROFILE_STANDARD),
                        "labels": [
                            {
                                "amb_idx": a1,
                                "source": src,
                                "gold_form": f1,
                                "kind": "dual_same" if same_sense else "dual_opp",
                            },
                            {
                                "amb_idx": a2,
                                "source": src,
                                "gold_form": f2,
                                "kind": "dual_same" if same_sense else "dual_opp",
                            },
                        ],
                        "pairs": [] if same_sense else [[a1, a2]],
                        "stream": "synth_dual_same" if same_sense else "synth_dual_pair",
                    }
                )
                made += 1
    return out


def make_profile_rows(masked_pool: list[dict], rng: random.Random, cap: int) -> list[dict]:
    """Generate `JION:OFF` conditioning rows so the scorer respects profile switches."""
    p_joff = OrthographyProfile(jion=JionMode.OFF)
    cand_rows = [
        r
        for r in masked_pool
        if len(r["labels"]) == 1 and r["labels"][0]["gold_form"] != r["labels"][0]["source"]
    ]
    rng.shuffle(cand_rows)
    out: list[dict] = []
    for r in cand_rows:
        if len(out) >= cap:
            break
        lb = r["labels"][0]
        src = lb["source"]
        spans_joff = build_lattice(r["modern"], p_joff)
        amb = [sp for sp in spans_joff if sp.is_ambiguous]
        if lb["amb_idx"] < len(amb):
            sp = amb[lb["amb_idx"]]
            if sp.source == src and src in sp.candidates and sp.candidates[0] == src:
                out.append(
                    {
                        "modern": r["modern"],
                        "profile": _profile_dict(p_joff),
                        "labels": [
                            {
                                "amb_idx": lb["amb_idx"],
                                "source": src,
                                "gold_form": src,
                                "kind": "profile_jion_off",
                            }
                        ],
                        "pairs": [],
                        "stream": "profile_jion_off",
                    }
                )
    return out


def verify_v6_gloss_store(train_rows: list[dict], dev_rows: list[dict]) -> None:
    """Verify `candidate_store_v6.sqlite` exists and audit gloss cleanliness on observed spans."""
    if not CAND_STORE_V6.exists():
        console.print(f"[yellow]Warning: {CAND_STORE_V6} not found![/yellow]")
        return
    conn = sqlite3.connect(f"file:{CAND_STORE_V6}?mode=ro", uri=True)
    obs: set[tuple[str, str]] = set()
    for r in train_rows + dev_rows:
        for lb in r["labels"]:
            if lb["gold_form"] != NULL_FORM:
                obs.add((lb["source"], lb["gold_form"]))
    found = 0
    broken = 0
    for src, form in obs:
        row = conn.execute(
            "SELECT gloss FROM cand WHERE source = ? AND form = ?", (src, form)
        ).fetchone()
        if row:
            found += 1
            if "：〘" in row[0] or "：⇒" in row[0]:
                broken += 1
    conn.close()
    console.print(
        f"  [green]candidate_store_v6.sqlite check[/green]: "
        f"{found:,}/{len(obs):,} observed (source, form) pairs present | broken_gloss={broken}"
    )


def run_smoke_test() -> None:
    """Fast in-memory smoke test exercising every v6 pipeline stage without writing outputs."""
    console.print("[bold cyan]Running v6 data pipeline smoke test (no files written)...[/bold cyan]")
    t0 = time.time()
    test_authors, bench_texts = load_exclusions()
    assert TEST_AUTHORS.issubset(test_authors), f"Missing TEST_AUTHORS: {TEST_AUTHORS - test_authors}"
    console.print(
        f"  Exclusions loaded: {len(test_authors)} test authors, {len(bench_texts):,} benchmark texts"
    )

    # 1. Clean HTML extraction test
    sample_html = (
        '<p>彼は<ruby><rb>感性</rb><rp>（</rp><rt>かんせい</rt><rp>）</rp></ruby>を'
        '<a href="x">磨いて</a><span class="em">傷が癒える</span>のを待った。</p>'
        '<p>・broken bullet fragment</p><p>をbroken particle start。</p>'
    )
    extracted = clean_html_to_sentences(sample_html, min_len=8)
    assert extracted == ["彼は感性を磨いて傷が癒えるのを待った。"], f"Bad HTML extract: {extracted}"
    console.print(f"  [green]HTML extraction OK[/green]: {extracted}")

    # 2. Clean masking filter test (ウ音便, single-kanji adjacent, proper nouns, multi-span)
    mask_table = build_auto_mask_table()
    _init_worker(mask_table, bench_texts)
    hits_soute = collect_clean_mask_hits("川に沿うて歩く。", _W_TOK, mask_table)
    assert all(h[2] != "そう" for h in hits_soute), f"ウ音便 沿うて leaked: {hits_soute}"
    hits_youte = collect_clean_mask_hits("酒に酔うて眠る。", _W_TOK, mask_table)
    assert all(h[2] != "よう" for h in hits_youte), f"ウ音便 酔うて leaked: {hits_youte}"
    hits_adj = collect_clean_mask_hits("一葉女史と信玄公が顔覆いを外した。", _W_TOK, mask_table)
    assert all(h[2] not in ("よう", "こう", "おおい") for h in hits_adj), f"Kanji-adj leaked: {hits_adj}"
    hits_good = collect_clean_mask_hits(
        "完成した作品に豊かな感性が宿り、故障した機械も直った。", _W_TOK, mask_table
    )
    assert len(hits_good) >= 2, f"Expected multi-span hits, got {hits_good}"
    multi_row = apply_multi_mask(
        "完成した作品に豊かな感性が宿り、故障した機械も直った。",
        hits_good[:3],
        "smoke",
        "smoke",
        False,
        bench_texts,
    )
    assert multi_row is not None and len(multi_row["labels"]) >= 2, f"Multi-mask failed: {multi_row}"
    console.print(f"  [green]Mask filter & multi-span OK[/green]: {multi_row['modern']} -> {multi_row['labels']}")

    # 3. Kana-only DP alignment test on synthetic 新字旧仮名 sentence
    gold_sk = "彼は鉄道のそばにゐて、静かに思ひにふけつてゐた。"
    mod_sk = seiji_to_modern(gold_sk, reverse_kakikae=False, normalize_large_sokuon=True)
    sp_sk = build_lattice(mod_sk, PROFILE_STANDARD)
    ch_sk = align_lattice_kana_only(sp_sk, gold_sk)
    assert ch_sk is not None, f"Kana-only DP failed on: {gold_sk} / {mod_sk}"
    console.print(f"  [green]Kana-only DP align OK[/green]: {mod_sk} <- {gold_sk}")

    # 4. Real EPUB + Encyclopedia sample extraction
    idx = json.loads((PROC_DIR / "aozora_index.json").read_text(encoding="utf-8"))
    sk_epubs = [
        (w["epub_path"], False, "shinji_kyukana")
        for w in idx["works"]
        if w.get("ortho") == "新字旧仮名"
        and w.get("author", "") not in test_authors
        and w.get("epub_path")
        and Path(w["epub_path"]).exists()
    ][:5]
    sk_rows = _process_partial_aozora_chunk(sk_epubs)
    console.print(f"  [green]Sample 新字旧仮名 EPUBs (5)[/green]: {len(sk_rows)} aligned rows")

    ency_sample = extract_all_encyclopedia_sentences(NIPPONICA_DIR, "nipponica_2022", max_articles=40)
    ency_masked = _mask_encyclopedia_chunk(ency_sample[:200])
    console.print(
        f"  [green]Sample Nipponica (40 articles)[/green]: {len(ency_sample)} sents -> {len(ency_masked)} masked rows"
    )

    # 5. Comma-joined dual synthesis test
    rng = random.Random(42)
    synth_pool = [
        r
        for s in (
            "芸術家の豊かな感性を育てる。",
            "計画がようやく完成した。",
            "機械の故障を修理する。",
            "料理に黒胡椒を振る。",
            "鋭い感性で音楽を聴く。",
            "新しい橋が完成した。",
        )
        for r in _mask_sentence_with_multispan(
            s, False, "smoke", "smoke", Counter(), 10, 10, rng
        )
    ]
    duals_opp = synthesize_dual_pairs(synth_pool, rng, 10, same_sense=False)
    duals_same = synthesize_dual_pairs(synth_pool, rng, 10, same_sense=True)
    for d in duals_opp + duals_same:
        assert "。" not in d["modern"][:-1], f"Internal period in dual: {d['modern']}"
    console.print(
        f"  [green]Comma-joined dual synthesis OK[/green]: opp={len(duals_opp)}, same={len(duals_same)}"
    )
    if duals_opp:
        console.print(f"    sample opp : {duals_opp[0]['modern']} | pairs={duals_opp[0]['pairs']}")
    if duals_same:
        console.print(f"    sample same: {duals_same[0]['modern']} | pairs={duals_same[0]['pairs']}")

    verify_v6_gloss_store(sk_rows[:100] + ency_masked[:100], [])
    console.print(f"[bold green]Smoke test PASSED in {time.time() - t0:.1f}s![/bold green]")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean v6 span training & dev datasets.")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast in-memory smoke test without writing output JSONL files.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, mp.cpu_count()),
        help="Number of parallel worker processes.",
    )
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    t0 = time.time()
    rng = random.Random(42)
    n_workers = max(1, args.workers)

    # 0. Load strict zero-leakage exclusions
    test_authors, bench_texts = load_exclusions()
    dev_wids = set(json.loads((PROC_DIR / "dev_wids.json").read_text(encoding="utf-8")))
    mask_table = build_auto_mask_table()
    console.print(
        f"[bold]v6 Data Builder[/bold] | workers={n_workers} | "
        f"excluded_authors={len(test_authors)} | excluded_bench_texts={len(bench_texts):,} | "
        f"mask_table={len(mask_table):,}"
    )

    # 1. Process Aozora `旧字旧仮名` (`aozora_reverse_train` + `aozora_twins_train` -> dev)
    aozora_items: list[tuple[str, str, bool]] = []
    with (PROC_DIR / "aozora_reverse_train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("author", "") in test_authors:
                continue
            mod = r["modern"].strip()
            if mod in bench_texts or r["seiji"].strip() in bench_texts:
                continue
            aozora_items.append((mod, r["seiji"].strip(), str(r["wid"]) in dev_wids))

    with (PROC_DIR / "aozora_twins_train.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("author", "") in test_authors:
                continue
            mod = r["modern"].strip()
            if mod in bench_texts or r["seiji"].strip() in bench_texts:
                continue
            aozora_items.append((mod, r["seiji"].strip(), True))

    console.print(f"\n[bold]1. Processing {len(aozora_items):,} Aozora 旧字旧仮名 rows...[/bold]")
    t1 = time.time()
    ao_chunks = [aozora_items[i : i + 2000] for i in range(0, len(aozora_items), 2000)]
    corpus_tr_raw: list[dict] = []
    corpus_dv_raw: list[dict] = []
    null_tr_raw: list[dict] = []
    null_dv_raw: list[dict] = []
    ao_masked_tr_raw: list[dict] = []
    ao_masked_dv_raw: list[dict] = []

    with mp.Pool(n_workers, initializer=_init_worker, initargs=(mask_table, bench_texts)) as pool:
        for c_rows, n_rows, m_rows in pool.imap_unordered(_process_aozora_chunk, ao_chunks):
            for r in c_rows:
                (corpus_dv_raw if r.pop("is_dev") else corpus_tr_raw).append(r)
            for r in n_rows:
                (null_dv_raw if r.pop("is_dev") else null_tr_raw).append(r)
            for r in m_rows:
                (ao_masked_dv_raw if r.pop("is_dev") else ao_masked_tr_raw).append(r)

    console.print(
        f"  [green]Aozora 旧字旧仮名 done[/green] ({time.time() - t1:.1f}s): "
        f"corpus={len(corpus_tr_raw):,}/{len(corpus_dv_raw):,} | "
        f"nulls={len(null_tr_raw):,}/{len(null_dv_raw):,} | "
        f"masked={len(ao_masked_tr_raw):,}/{len(ao_masked_dv_raw):,}"
    )

    # 2. Unlock ALL 4,241 non-test Aozora `新字旧仮名` + all 80 `旧字新仮名` books via DP!
    idx = json.loads((PROC_DIR / "aozora_index.json").read_text(encoding="utf-8"))
    partial_jobs: list[tuple[str, bool, str]] = []
    modern_epub_jobs: list[tuple[str, bool]] = []

    for w in idx["works"]:
        if (
            w.get("author", "") in test_authors
            or not w.get("epub_path")
            or not Path(w["epub_path"]).exists()
        ):
            continue
        ortho = w.get("ortho")
        is_dev = (zlib.crc32(str(w["wid"]).encode("utf-8")) % 20) == 0
        if ortho == "新字旧仮名":
            partial_jobs.append((w["epub_path"], is_dev, "shinji_kyukana"))
        elif ortho == "旧字新仮名":
            partial_jobs.append((w["epub_path"], is_dev, "kyuji_shinkana"))
        elif ortho == "新字新仮名":
            modern_epub_jobs.append((w["epub_path"], is_dev))

    rng.shuffle(partial_jobs)
    n_sk = sum(1 for j in partial_jobs if j[2] == "shinji_kyukana")
    n_ks = sum(1 for j in partial_jobs if j[2] == "kyuji_shinkana")
    console.print(
        f"\n[bold]2. Mining ALL {n_sk:,} 新字旧仮名 (kana-only DP) + "
        f"{n_ks:,} 旧字新仮名 (kanji-only DP) EPUBs...[/bold]"
    )
    t2 = time.time()
    p_chunks = [partial_jobs[i : i + 25] for i in range(0, len(partial_jobs), 25)]
    part_tr_raw: list[dict] = []
    part_dv_raw: list[dict] = []
    with mp.Pool(n_workers, initializer=_init_worker, initargs=(mask_table, bench_texts)) as pool:
        for res in pool.imap_unordered(_process_partial_aozora_chunk, p_chunks):
            for r in res:
                (part_dv_raw if r.pop("is_dev") else part_tr_raw).append(r)

    console.print(
        f"  [green]Partial Aozora done[/green] ({time.time() - t2:.1f}s): "
        f"raw train={len(part_tr_raw):,} | dev={len(part_dv_raw):,}"
    )

    # Apply global per-(source, gold_form) span caps across BOTH corpus + partial Aozora!
    tr_global_spans: Counter[tuple[str, str]] = Counter()
    dv_global_spans: Counter[tuple[str, str]] = Counter()

    corpus_tr = apply_global_span_caps(corpus_tr_raw, rng, global_counts=tr_global_spans, scale=1.0)
    part_tr = apply_global_span_caps(
        part_tr_raw, rng, max_rows=120_000, global_counts=tr_global_spans, scale=1.0
    )
    corpus_dv = apply_global_span_caps(
        corpus_dv_raw, rng, max_rows=8_000, global_counts=dv_global_spans, scale=0.12
    )
    part_dv = apply_global_span_caps(
        part_dv_raw, rng, max_rows=6_000, global_counts=dv_global_spans, scale=0.12
    )

    # Upsample standalone 余/餘 & 予/豫 corpus rows (x3) for syntactic pronoun vs noun precision
    yo_extra = [
        r for r in corpus_tr if any(lb["source"] in ("余", "予") for lb in r["labels"])
    ]
    corpus_tr.extend(yo_extra * 2)
    console.print(
        f"  After global span caps: corpus={len(corpus_tr):,}/{len(corpus_dv):,} | "
        f"partial={len(part_tr):,}/{len(part_dv):,} | "
        f"いる->ゐる train spans={tr_global_spans[('いる', 'ゐる')]:,}"
    )

    # 3. Scan modern `新字新仮名` EPUBs (clean HTML + clean multi-span masking)
    rng.shuffle(modern_epub_jobs)
    console.print(
        f"\n[bold]3. Scanning {len(modern_epub_jobs):,} modern 新字新仮名 EPUBs...[/bold]"
    )
    t3 = time.time()
    ep_chunks = [modern_epub_jobs[i : i + 60] for i in range(0, len(modern_epub_jobs), 60)]
    epub_masked_tr_raw: list[dict] = []
    epub_masked_dv_raw: list[dict] = []
    with mp.Pool(n_workers, initializer=_init_worker, initargs=(mask_table, bench_texts)) as pool:
        for res in pool.imap_unordered(_process_modern_epubs_chunk, ep_chunks):
            for r in res:
                (epub_masked_dv_raw if r.pop("is_dev") else epub_masked_tr_raw).append(r)

    ao_epub_masked_tr = balance_masked_rows(
        ao_masked_tr_raw + epub_masked_tr_raw, rng, cap=120, high_cap=320, max_total=55_000
    )
    ao_epub_masked_dv = balance_masked_rows(
        ao_masked_dv_raw + epub_masked_dv_raw, rng, cap=20, high_cap=40, max_total=3_500
    )
    console.print(
        f"  [green]Modern EPUB + Aozora masking done[/green] ({time.time() - t3:.1f}s): "
        f"train={len(ao_epub_masked_tr):,} | dev={len(ao_epub_masked_dv):,}"
    )

    # 4. Unlock ALL ~1.54M clean 2022 Encyclopedia sentences (`Nipponica 2022` + `Britannica`)
    console.print(
        "\n[bold]4. Extracting & uniformly sampling ALL Nipponica 2022 + Britannica articles...[/bold]"
    )
    t4 = time.time()
    ency_items = extract_all_encyclopedia_sentences(
        NIPPONICA_DIR, "nipponica_2022"
    ) + extract_all_encyclopedia_sentences(BRITANNICA_DIR, "britannica")
    rng.shuffle(ency_items)

    console.print(
        f"  Masking {len(ency_items):,} encyclopedia sentences uniformly across {n_workers} cores..."
    )
    enc_chunks = [ency_items[i : i + 5000] for i in range(0, len(ency_items), 5000)]
    ency_tr_raw: list[dict] = []
    ency_dv_raw: list[dict] = []
    with mp.Pool(n_workers, initializer=_init_worker, initargs=(mask_table, bench_texts)) as pool:
        for res in pool.imap_unordered(_mask_encyclopedia_chunk, enc_chunks):
            for r in res:
                (ency_dv_raw if r.pop("is_dev") else ency_tr_raw).append(r)

    ency_tr = balance_masked_rows(
        ency_tr_raw, rng, cap=140, high_cap=450, max_total=133_000
    )
    ency_dv = balance_masked_rows(
        ency_dv_raw, rng, cap=18, high_cap=45, max_total=7_000
    )
    console.print(
        f"  [green]Encyclopedia masking done[/green] ({time.time() - t4:.1f}s): "
        f"raw={len(ency_tr_raw):,}/{len(ency_dv_raw):,} -> "
        f"balanced train={len(ency_tr):,} | dev={len(ency_dv):,}"
    )

    # 5. Synthesize 2:1 Opposite-Sense : Same-Sense Dual Pairs (single sentence, comma-joined!)
    console.print(
        "\n[bold]5. Synthesizing 2:1 Opposite-Sense (16k) : Same-Sense (8k) comma-joined duals...[/bold]"
    )
    t5 = time.time()
    masked_pool_tr = ao_epub_masked_tr + ency_tr
    masked_pool_dv = ao_epub_masked_dv + ency_dv

    duals_opp_tr = synthesize_dual_pairs(
        masked_pool_tr, rng, 8_000, same_sense=False, target_sources=HARD_DUAL_HOMOGRAPHS
    ) + synthesize_dual_pairs(masked_pool_tr, rng, 8_000, same_sense=False)
    duals_same_tr = synthesize_dual_pairs(
        masked_pool_tr, rng, 4_000, same_sense=True, target_sources=HARD_DUAL_HOMOGRAPHS
    ) + synthesize_dual_pairs(masked_pool_tr, rng, 4_000, same_sense=True)

    duals_opp_dv = synthesize_dual_pairs(
        masked_pool_dv, rng, 400, same_sense=False, target_sources=HARD_DUAL_HOMOGRAPHS
    ) + synthesize_dual_pairs(masked_pool_dv, rng, 400, same_sense=False)
    duals_same_dv = synthesize_dual_pairs(
        masked_pool_dv, rng, 200, same_sense=True, target_sources=HARD_DUAL_HOMOGRAPHS
    ) + synthesize_dual_pairs(masked_pool_dv, rng, 200, same_sense=True)

    console.print(
        f"  [green]Dual synthesis done[/green] ({time.time() - t5:.1f}s): "
        f"train opp={len(duals_opp_tr):,}, same={len(duals_same_tr):,} | "
        f"dev opp={len(duals_opp_dv):,}, same={len(duals_same_dv):,}"
    )

    # 6. Profile conditioning (`JION:OFF`) + capped `lattice_miss` (<=3 per source/pair!)
    prof_tr = make_profile_rows(masked_pool_tr, rng, cap=3_000)
    prof_dv = make_profile_rows(masked_pool_dv, rng, cap=250)
    nulls_tr = cap_lattice_miss_rows(null_tr_raw, rng, max_per_pair=3, max_per_source=3, max_total=2_000)
    nulls_dv = cap_lattice_miss_rows(null_dv_raw, rng, max_per_pair=3, max_per_source=3, max_total=250)

    # 7. Assemble, deduplicate train/dev overlap, verify zero benchmark leakage, and write!
    final_train = (
        corpus_tr
        + part_tr
        + ao_epub_masked_tr
        + ency_tr
        + duals_opp_tr
        + duals_same_tr
        + prof_tr
        + nulls_tr
    )
    final_dev_raw = (
        corpus_dv
        + part_dv
        + ao_epub_masked_dv
        + ency_dv
        + duals_opp_dv
        + duals_same_dv
        + prof_dv
        + nulls_dv
    )

    # Strip any stray internal keys & enforce strict zero train/dev/benchmark overlap
    final_train = [
        {k: v for k, v in r.items() if k != "is_dev" and not k.startswith("_")}
        for r in final_train
        if r["modern"] not in bench_texts
    ]
    train_moderns = {r["modern"] for r in final_train}
    final_dev = [
        {k: v for k, v in r.items() if k != "is_dev" and not k.startswith("_")}
        for r in final_dev_raw
        if r["modern"] not in bench_texts and r["modern"] not in train_moderns
    ]

    rng.shuffle(final_train)
    rng.shuffle(final_dev)

    # Strict invariants
    assert not (train_moderns & bench_texts), "Benchmark leakage detected in train!"
    assert not ({r["modern"] for r in final_dev} & bench_texts), "Benchmark leakage in dev!"
    assert not (train_moderns & {r["modern"] for r in final_dev}), "Train/dev overlap detected!"

    tr_path = PROC_DIR / "span_train_v6.jsonl"
    dv_path = PROC_DIR / "span_dev_v6.jsonl"
    with tr_path.open("w", encoding="utf-8") as f:
        for r in final_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with dv_path.open("w", encoding="utf-8") as f:
        for r in final_dev:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Audit summary
    tr_streams = Counter(r["stream"] for r in final_train)
    dv_streams = Counter(r["stream"] for r in final_dev)
    bad_dual_periods = sum(
        1
        for r in final_train + final_dev
        if r["stream"] in ("synth_dual_pair", "synth_dual_same") and "。" in r["modern"][:-1]
    )
    console.print(f"\n[bold green]v6 Datasets built in {time.time() - t0:.1f}s![/bold green]")
    console.print(f"  {tr_path.name}: {len(final_train):,} rows | {dict(tr_streams)}")
    console.print(f"  {dv_path.name}  : {len(final_dev):,} rows | {dict(dv_streams)}")
    console.print(f"  Dual internal-period count: {bad_dual_periods} (must be 0)")
    verify_v6_gloss_store(final_train, final_dev)

    console.print("\n[bold]Hard homograph span distribution (train):[/bold]")
    for s in sorted(HARD_DUAL_HOMOGRAPHS):
        cnt = Counter(
            lb["gold_form"]
            for r in final_train
            for lb in r["labels"]
            if lb["source"] == s
        )
        console.print(f"    {s:10s}: {dict(cnt)}")


if __name__ == "__main__":
    main()
