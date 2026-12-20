#!/usr/bin/env python3
"""Build data/processed/candidate_store.sqlite + daijirin4_full_map.json + dev_wids.json.

Strict zero-leakage guarantees:
  - Excludes ALL 5 held-out test authors (aozora_twins_test.jsonl).
  - Excludes ALL 175 benchmark sentences (gold_v1, gold_v2_hard, gold_v3_ultimate).
  - Deterministically holds out 5% of aozora_reverse_train.jsonl `wid`s as dev (`dev_wids.json`).
  - Excludes `aozora_twins_train.jsonl` AND `dev_wids` from `n_gold` counts so dev is 100% honest.

Populates `cand(source, form, n_gold, n_lex, jion, kakikae_tier, gloss)` with:
  - Empirical corpus `n_gold` counts from exact DP alignment against `build_lattice()`.
  - Authoritative modern kanji glosses (`gloss`) for BOTH changed AND identity spellings,
    extracted from all 250k entries of スーパー大辞林［第四版］ + nikkoku2, ranked by corpus freq.
  - Curated glosses for 1-to-N kanji (`辨/瓣/辯/辮/辦/弁`, `畫/劃`, `臺/台`, etc.) & contextual kakikae.
  - Accurate `jion` and `kakikae_tier` profile gating flags.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import re
import sqlite3
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path

from readmdict import MDX
from rich.console import Console
from sudachipy import Dictionary, SplitMode

from seiji_seikana.eval.metrics import BenchmarkExample, evaluate_predictions, load_benchmark
from seiji_seikana.eval.telemetry import record_benchmark
from seiji_seikana.models.candidates import CandidateStore, align_lattice, convert_with_prior
from seiji_seikana.orthography.kanji_tables import KAKIKAE_ENTRIES
from seiji_seikana.orthography.profile import (
    PROFILE_STANDARD,
    JionMode,
    KakikaeMode,
    OrthographyProfile,
    YouMode,
)
from seiji_seikana.orthography.symbolic import (
    JION_KANA,
    KANA_HOMOGRAPH_CANDIDATES,
    build_lattice,
)

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
BENCH_DIR = REPO_ROOT / "data" / "benchmark"
COLL = Path.home() / "Documents" / "Epistularum's Tidy MDX Collection [Version 2.0]"
DAIJIRIN_DIR = COLL / "01　国語" / "（三省堂）スーパー大辞林［第四版］"

KATA_TO_HIRA = str.maketrans(
    "ァアィイゥウェエォオカガキギクグケゲコゴサザシジスズセゼソゾタダチヂッツヅテデトド"
    "ナニヌネノハバパヒビピフブプヘベペホボポマミムメモャヤュユョヨラリルレロヮワヰヱヲンヴヵヶ",
    "ぁあぃいぅうぇえぉおかがきぎくぐけげこごさざしじすずせぜそぞただちぢっつづてでとど"
    "なにぬねのはばぱひびぴふぶぷへべぺほぼぽまみむめもゃやゅゆょよらりるれろゎわゐゑをんゔゕゖ",
)
_HIRA_RE = re.compile(r"^[ぁ-んー]+$")
_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")
_PURE_KANJI_RE = re.compile(r"^[\u4E00-\u9FFF々ヶ]+$")

# Curated high-precision glosses for 1-to-N kanji, key verbs/particles, & homographs
CURATED_GLOSSES: dict[tuple[str, str], str] = {
    # 1-to-N kanji
    ("弁", "辨"): "弁別・弁償・弁当",
    ("弁", "瓣"): "花弁・弁膜・安全弁",
    ("弁", "辯"): "弁護・弁論・雄弁・方言",
    ("弁", "辮"): "弁髪・組み紐",
    ("弁", "辦"): "合弁・買弁・処理",
    ("弁", "弁"): "弁韓・武弁・冠",
    ("画", "畫"): "絵画・映画・計画・字画",
    ("画", "劃"): "区画・画期・画定・画する",
    ("台", "臺"): "舞台・台風・台湾・台所",
    ("台", "台"): "天台・貴台・台覧・星宿",
    ("欠", "缺"): "欠点・欠陥・欠席・欠乏",
    ("欠", "欠"): "欠伸・あくび",
    ("芸", "藝"): "芸術・芸能・文芸・園芸",
    ("芸", "芸"): "芸香・芸草・くさぎる",
    ("缶", "罐"): "缶詰・空き缶・製缶",
    ("缶", "缶"): "瓦缶・ほとぎ・土器",
    ("余", "餘"): "余裕・余剰・余暇・余生",
    ("余", "余"): "余(一人称)・余輩",
    ("予", "豫"): "予定・予算・予測・予防",
    ("予", "予"): "予(一人称)・予輩",
    ("岳", "嶽"): "山岳・霊岳・高山",
    ("岳", "岳"): "岳父・岳母・岳飛",
    ("糸", "絲"): "絹糸・製糸・糸竹",
    ("糸", "糸"): "糸・細い糸",
    ("虫", "蟲"): "昆虫・害虫・虫類",
    ("虫", "虫"): "虫・まむし",
    ("万", "萬"): "一万・万年・万歳・万能",
    ("万", "万"): "万字・まんじ",
    # Compound 1-to-N multi
    ("代弁", "代辯"): "代弁(言葉・意見)",
    ("代弁", "代辨"): "代弁(弁済・支払い)",
    ("合弁", "合辦"): "合弁会社・共同出資",
    ("合弁", "合瓣"): "合弁花・花びら",
    ("画する", "劃する"): "区切る・一線を画す",
    ("画する", "畫する"): "計画する・描く",
    ("画す", "劃す"): "区切る・一線を画す",
    ("画す", "畫す"): "計画する・描く",
    ("画し", "劃し"): "区切る・一線を画す",
    ("画し", "畫し"): "計画する・描く",
    # Contextual kakikae
    ("注文", "註文"): "注釈・書き入れ",
    ("注文", "注文"): "発注・依頼・オーダー",
    ("記念", "紀念"): "思い出の品・しるし",
    ("記念", "記念"): "記念日・メモリアル",
    ("衣料", "衣糧"): "衣服と食糧",
    ("衣料", "衣料"): "衣類・織物・アパレル",
    ("台風", "臺風"): "台風(正字)",
    ("台風", "颱風"): "台風(書きかえ)",
    ("台風", "台風"): "台風",
    # Key wago verbs / particles / adverbs
    ("いる", "ゐる"): "居る・存在する",
    ("いる", "いる"): "要る・入る・射る・煎る",
    ("いた", "ゐた"): "居た・存在した",
    ("いた", "いた"): "要った・射た・煎た",
    ("いて", "ゐて"): "居て・存在して",
    ("いて", "いて"): "射て・煎て・凍て",
    ("いない", "ゐない"): "居ない・不在",
    ("いない", "いない"): "射ない・以内",
    ("います", "ゐます"): "居ます・存在します",
    ("います", "います"): "射ます・煎ます",
    ("おる", "をる"): "居る・折る・曲げる",
    ("おる", "おる"): "織る・機織り",
    ("おり", "をり"): "居り・折り・折",
    ("おり", "おり"): "織り・澱・檻",
    ("おら", "をら"): "居ら・折ら",
    ("おら", "おら"): "織ら",
    ("くらい", "くらゐ"): "位・程度・ぐらい",
    ("くらい", "くらい"): "暗い・食らい",
    ("ぐらい", "ぐらゐ"): "位・程度",
    ("ぐらい", "ぐらい"): "暗い",
    ("ずつ", "づつ"): "ずつ・配分",
    ("ずつ", "ずつ"): "ずつ",
    ("そう", "さう"): "そう・そのよう・副詞",
    ("そう", "そふ"): "沿う・添う",
    ("そう", "そう"): "僧・層・総・相",
    ("こう", "かう"): "こう・このよう・講・校",
    ("こう", "こふ"): "請う・乞う・劫",
    ("こう", "くわう"): "光・広・皇・黄",
    ("こう", "かふ"): "甲・岬",
    ("こう", "こう"): "公・功・口・工・候",
    ("よう", "やう"): "様・よう・陽・洋",
    ("よう", "えう"): "要・幼・曜・腰",
    ("よう", "えふ"): "葉",
    ("よう", "よふ"): "酔う",
    ("よう", "ゑふ"): "酔う・酒に酔う",
    ("よう", "よう"): "用・容・溶・擁",
    ("ようやく", "やうやく"): "漸く・やっと・ついに",
    ("ようやく", "えうやく"): "要約・まとめ",
    ("じしん", "ぢしん"): "地震・揺れ",
    ("じしん", "じしん"): "自信・自身",
    ("かじ", "くわじ"): "火事・火災",
    ("かじ", "かじ"): "家事・炊事",
    ("かじ", "かぢ"): "舵・鍛冶・梶",
    ("こい", "こひ"): "恋・鯉・乞い",
    ("こい", "こい"): "濃い・故意・来い",
    ("あい", "あひ"): "愛・相・合・間",
    ("あい", "あゐ"): "藍・藍色",
    ("あい", "あい"): "愛・哀・愛情",
    ("みず", "みづ"): "水・川の水",
    ("みず", "みず"): "見ず・見ないで",
    ("ふじ", "ふじ"): "富士・富士山・不治",
    ("ふじ", "ふぢ"): "藤・藤棚・藤色",
    ("かし", "くわし"): "菓子・お菓子",
    ("かし", "かし"): "歌詞・貸し・樫",
    ("かいてん", "くわいてん"): "回転・回る",
    ("かいてん", "かいてん"): "開店・店を開く",
    ("かんせい", "くわんせい"): "完成・官製・慣性",
    ("かんせい", "かんせい"): "感性・歓声・閑静・管制",
    ("がいちゅう", "ぐわいちゅう"): "外注・外部委託",
    ("がいちゅう", "がいちゅう"): "害虫・作物を荒らす虫",
    ("いけん", "ゐけん"): "違憲・憲法違反・威権",
    ("いけん", "いけん"): "意見・考え",
    ("きゅうきゅう", "きうきふ"): "救急・救急車・応急",
    ("きゅうきゅう", "きふきふ"): "汲々・急々",
    ("きゅうきゅう", "きうきう"): "久々・休々",
    ("きゅうきゅう", "きゅうきゅう"): "窮究",
    ("こしょう", "こせう"): "胡椒・スパイス",
    ("こしょう", "こしゃう"): "故障・壊れる・不具合",
    ("こしょう", "こしょう"): "呼称・名前・呼び方",
    ("じき", "ぢき"): "直に・もうすぐ・すぐ",
    ("じき", "じき"): "時期・季節・時機",
    ("きょう", "けふ"): "今日・きょう",
    ("きょう", "きゃう"): "京・京都・経・狂",
    ("きょう", "けう"): "橋・孝・教・興",
    ("きょう", "きょう"): "興・凶・胸・強・恐",
    ("せいちょう", "せいてう"): "成鳥・成長した鳥・清聴",
    ("せいちょう", "せいちゃう"): "成長・生長・政庁",
    ("だいしょう", "だいしゃう"): "代償・対価・代将",
    ("だいしょう", "だいせう"): "大小・大きい小さい",
    ("みょう", "めう"): "妙・不思議・絶妙",
    ("みょう", "みゃう"): "明・明日・名",
    ("きゅう", "きう"): "灸・旧・救・休・究",
    ("きゅう", "きふ"): "急・級・給・吸・及",
    ("きゅう", "きゅう"): "球・宮・弓・窮・丘",
    ("じゅう", "じふ"): "十・汁・什",
    ("じゅう", "ぢゅう"): "重・住・中・充",
    ("じゅう", "じう"): "柔・獣・銃",
    ("じゅう", "じゅう"): "銃・従・縦・充・絨",
    ("ちゅう", "ちう"): "宙・昼・柱・注・抽・駐",
    ("ちゅう", "ちゅう"): "中・忠・虫・仲・沖",
}

# Pure wago forms that must NEVER be flagged as jion=1 even if they match vowel-u/fu patterns
WAGO_NON_JION: frozenset[str] = frozenset(
    {
        "さう",
        "かう",
        "やう",
        "けふ",
        "きのふ",
        "ゆふ",
        "いふ",
        "まうす",
        "まうし",
        "まうける",
        "おほい",
        "おほきい",
        "おほきな",
        "おほく",
        "とほい",
        "とほく",
        "とほる",
        "とほり",
        "こほり",
        "あふひ",
        "あをい",
        "あを",
        "こゑ",
        "うへ",
        "まへ",
        "いへ",
        "かは",
        "にほひ",
        "ゐる",
        "ゐた",
        "ゐて",
        "ゐない",
        "ゐます",
        "をる",
        "をり",
        "をら",
        "をす",
        "をどる",
        "をどり",
        "をとこ",
        "をんな",
        "ゐなか",
        "まゐる",
        "まゐり",
        "くらゐ",
        "ぐらゐ",
        "づつ",
        "みづ",
        "こひ",
        "あひ",
        "あゐ",
        "ふぢ",
        "はぢ",
        "うぢ",
        "くづ",
        "かぢ",
        "やうやく",
        "ちゃうど",
        "ありがたう",
        "おはやう",
        "おめでたう",
        "ほんたう",
        "ずゐぶん",
        "すなはち",
        "いはゆる",
        "いはば",
        "あはれ",
        "たとひ",
        "なほ",
        "まづ",
        "いづれ",
        "みづから",
        "おのづから",
        "めづらしい",
        "はづかしい",
        "しづか",
        "ぢっと",
        "ゑふ",
        "そふ",
        "こふ",
        "おふ",
        "あふ",
        "はへ",
        "あは",
        "おひ",
        "をひ",
        "あるひは",
        "おほひ",
        "まひ",
        "たひ",
    }
)


def canon_rekishi(modern_kana: str, rek: str) -> str:
    """Canonicalize historical kana to match symbolic.py (_hist): large くわ/ぐわ, small ゃゅょ."""
    r = rek.replace("くゎ", "くわ").replace("ぐゎ", "ぐわ")
    if re.search("[ゃゅょ]", modern_kana):
        r = re.sub(
            r"(?<=[きしちにひみりぎじぢび])[やゆよ]",
            lambda m: "ゃゅょ"["やゆよ".index(m[0])],
            r,
        )
    return r


def _expand_daijirin_rek(parts: list[str], rek_raw: str) -> str | None:
    """Expand Daijirin4 `—` elision in 歴史仮名 using `語構成` parts of 見出仮名."""
    clean_parts = [re.sub(r"[・‐\-\s\u00a0　（）()［］\[\]〔〕]", "", p).translate(KATA_TO_HIRA) for p in parts]
    clean_parts = [p for p in clean_parts if p]
    mod_full = "".join(clean_parts)
    rek = re.sub(r"[・‐\-\s\u00a0　（）()［］\[\]〔〕]", "", rek_raw).translate(KATA_TO_HIRA)
    if not rek:
        return mod_full
    if "—" not in rek:
        return rek
    if len(clean_parts) < 2:
        return None
    if rek.count("—") == 1:
        left, right = rek.split("—")
        if left and not right:
            # prefix changed, rest kept: e.g. じ|しん + ぢ— -> ぢしん; かい|てん + くわい— -> くわいてん
            return left + "".join(clean_parts[1:])
        if right and not left:
            # suffix changed, prefix kept: e.g. こ|い + —ゐ -> こゐ
            return "".join(clean_parts[:-1]) + right
        if left and right and len(clean_parts) >= 3:
            return left + "".join(clean_parts[1:-1]) + right
        if left and right:
            return left + right
    elif rek.count("—") == 2 and rek.startswith("—") and rek.endswith("—") and len(clean_parts) == 3:
        mid = rek.strip("—")
        return clean_parts[0] + mid + clean_parts[2]
    return None


def extract_daijirin4_full() -> dict[str, dict[str, list[str]]]:
    """Scan all ~250k entries in Daijirin4 MDX (both changed & identity historical kana)."""
    t0 = time.time()
    mdx_files = sorted(DAIJIRIN_DIR.glob("*.mdx"))
    if not mdx_files:
        console.print(f"[yellow]Daijirin4 MDX not found in {DAIJIRIN_DIR}; falling back to JSONL[/yellow]")
        return {}
    mdx = MDX(str(mdx_files[0]))

    re_midashi = re.compile(r'<span data-name="見出部">(.*?)</span><span data-name="解説部"', re.S)
    re_kana = re.compile(r'<span data-name="見出仮名">(.*?)</span>(?=<span data-name="(?:歴史仮名|アクセントG|表記G)")', re.S)
    re_rek = re.compile(r'<span data-name="歴史仮名">(.*?)</span>(?=<span data-name="(?:アクセントG|表記G)")', re.S)
    re_hyoki = re.compile(r'<span data-name="標準表記">(.*?)</span>', re.S)
    re_rt = re.compile(r"<rt>.*?</rt>", re.S)
    re_tag = re.compile(r"<[^>]+>")
    re_split_part = re.compile(r'<span data-name="語構成">[^<]*</span>')

    # modern_kana -> rekishi_kana -> list[hyoki]
    d4: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    n_entries = 0
    n_identity = 0
    n_changed = 0

    for _, v in mdx.items():
        s = v.decode("utf-8", errors="ignore")
        if 'data-name="見出部"' not in s:
            continue
        mm = re_midashi.search(s)
        if not mm:
            continue
        head = mm.group(1)
        mk = re_kana.search(head)
        if not mk:
            continue
        kana_html = mk.group(1)
        parts = [re_tag.sub("", p) for p in re_split_part.split(kana_html)]
        modern_kana = re.sub(r"[・‐\-\s\u00a0　（）()［］\[\]〔〕]", "", "".join(parts)).translate(KATA_TO_HIRA)
        if not modern_kana or not _HIRA_RE.match(modern_kana):
            continue

        mr = re_rek.search(head)
        if mr:
            rek_raw = re_tag.sub("", mr.group(1))
            rek = _expand_daijirin_rek(parts, rek_raw)
            if not rek or not _HIRA_RE.match(rek):
                continue
            rek = canon_rekishi(modern_kana, rek)
        else:
            rek = modern_kana

        hyokis: list[str] = []
        for h_html in re_hyoki.findall(head):
            h = re_tag.sub("", re_rt.sub("", h_html))
            h = re.sub(r"[〈〉《》・\s\u00a0　（）()]", "", h).strip()
            if h and _KANJI_RE.search(h) and h not in hyokis:
                hyokis.append(h)

        if not hyokis:
            continue

        n_entries += 1
        if rek == modern_kana:
            n_identity += 1
        else:
            n_changed += 1

        bucket = d4[modern_kana][rek]
        for h in hyokis:
            if h not in bucket:
                bucket.append(h)

    out = {k: dict(v) for k, v in d4.items()}
    (PROC_DIR / "daijirin4_full_map.json").write_text(
        json.dumps(out, ensure_ascii=False), encoding="utf-8"
    )
    console.print(
        f"[green]Extracted Daijirin4 full map[/green] in {time.time() - t0:.1f}s: "
        f"{n_entries:,} entries ({n_identity:,} identity, {n_changed:,} changed), "
        f"{len(out):,} unique modern readings"
    )
    return out


# ---- Parallel worker for Aozora corpus DP alignment ----
_WORKER_TOK = None


def _init_worker() -> None:
    global _WORKER_TOK
    _WORKER_TOK = Dictionary(dict="full").tokenizer()


def _align_chunk(rows: list[tuple[str, str]]) -> tuple[int, int, Counter, Counter]:
    """Align a chunk of (modern, seiji) rows; return (n_total, n_aligned, n_gold, surf_freq)."""
    n_total = 0
    n_aligned = 0
    n_gold: Counter[tuple[str, str]] = Counter()
    surf_freq: Counter[tuple[str, str]] = Counter()
    tok = _WORKER_TOK

    for modern, seiji in rows:
        n_total += 1
        # Collect kanji surface frequencies for gloss ranking
        for m in tok.tokenize(modern, SplitMode.C):
            sf = m.surface()
            if _KANJI_RE.search(sf):
                rd = m.reading_form().translate(KATA_TO_HIRA)
                if rd and _HIRA_RE.match(rd):
                    surf_freq[(sf, rd)] += 1

        spans = build_lattice(modern, PROFILE_STANDARD)
        chosen = align_lattice(spans, seiji)
        if chosen is None:
            continue
        n_aligned += 1
        for sp, ci in zip(spans, chosen, strict=True):
            if sp.is_ambiguous:
                n_gold[(sp.source, sp.candidates[ci])] += 1
    return n_total, n_aligned, n_gold, surf_freq


def is_jion_form(source: str, form: str, headwords: list[str]) -> bool:
    """Return True if `form` is a Sino-Japanese 字音仮名遣い spelling of `source`."""
    if form == source or not _HIRA_RE.match(source) or not _HIRA_RE.match(form):
        return False
    if form in WAGO_NON_JION:
        return False
    if not JION_KANA.search(form):
        # Also catch ぢしん / ぢき / ぢしょ / ゐけん / ゐし / ゐぢ / ゐん / ゑん / をん
        if not re.search(r"^(?:ぢしん|ぢき|ぢしょ|ゐけん|ゐし|ゐぢ|ゐん|ゑん|をん)", form):
            return False
    # If headwords exist, check whether at least one headword is pure kanji 漢語 (no okurigana)
    if headwords:
        has_kango = any(_PURE_KANJI_RE.match(h) for h in headwords)
        if not has_kango:
            return False
    return True


def main() -> None:
    t0 = time.time()

    # 1. Load held-out authors & benchmark sentences (strict zero leakage)
    test_authors = {
        json.loads(line)["author"]
        for line in (PROC_DIR / "aozora_twins_test.jsonl").open(encoding="utf-8")
    }
    bench_texts: set[str] = set()
    for bfn in ("gold_v1.jsonl", "gold_v2_hard.jsonl", "gold_v3_ultimate.jsonl"):
        p = BENCH_DIR / bfn
        if p.exists():
            for line in p.open(encoding="utf-8"):
                if line.strip():
                    bench_texts.add(json.loads(line)["modern"])
    console.print(f"Excluding {len(test_authors)} test authors & {len(bench_texts)} benchmark sentences")

    # 2. Extract complete Daijirin4 map (changed + identity spellings!)
    d4_map = extract_daijirin4_full()

    # 3. Load aozora_reverse_train.jsonl and split 95% train / 5% dev by `wid`
    rev_path = PROC_DIR / "aozora_reverse_train.jsonl"
    train_pairs: list[tuple[str, str]] = []
    dev_wids: set[str] = set()
    all_wids: set[str] = set()
    n_dev_rows = 0
    n_leaked_skipped = 0

    with rev_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            wid = str(row["wid"])
            author = row.get("author", "")
            modern = row["modern"]
            seiji = row["seiji"]
            if author in test_authors or modern in bench_texts:
                n_leaked_skipped += 1
                continue
            all_wids.add(wid)
            if zlib.crc32(wid.encode("utf-8")) % 20 == 0:
                dev_wids.add(wid)
                n_dev_rows += 1
                continue
            train_pairs.append((modern, seiji))

    (PROC_DIR / "dev_wids.json").write_text(
        json.dumps(sorted(dev_wids), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    console.print(
        f"Split aozora_reverse_train: {len(train_pairs):,} train rows "
        f"({len(all_wids) - len(dev_wids)} wids), {n_dev_rows:,} dev rows "
        f"({len(dev_wids)} wids saved to dev_wids.json), skipped={n_leaked_skipped}"
    )

    # 4. Parallel DP alignment across 6 cores
    t_align = time.time()
    n_workers = min(6, mp.cpu_count())
    chunk_size = 2000
    chunks = [train_pairs[i : i + chunk_size] for i in range(0, len(train_pairs), chunk_size)]
    n_total = 0
    n_aligned = 0
    n_gold: Counter[tuple[str, str]] = Counter()
    surf_freq: Counter[tuple[str, str]] = Counter()

    with mp.Pool(n_workers, initializer=_init_worker) as pool:
        for ct, ca, cg, sf in pool.imap_unordered(_align_chunk, chunks):
            n_total += ct
            n_aligned += ca
            n_gold.update(cg)
            surf_freq.update(sf)

    console.print(
        f"[green]DP aligned {n_aligned:,}/{n_total:,} ({100.0 * n_aligned / max(n_total, 1):.2f}%) "
        f"in {time.time() - t_align:.1f}s[/green] | "
        f"{len(n_gold):,} unique (source, form) pairs, {sum(n_gold.values()):,} total ambig span counts"
    )

    # 5. Collect lexicon entries (`n_lex` + headwords) from master_lexicon.sqlite + Daijirin4
    lex_hws: dict[tuple[str, str], list[str]] = defaultdict(list)
    lex_seen: dict[tuple[str, str], set[str]] = defaultdict(set)
    n_lex: Counter[tuple[str, str]] = Counter()

    # 5a. Daijirin4 (higher priority: weight 2 per headword)
    d4_hw_set: set[str] = set()
    for mod_k, rek_dict in d4_map.items():
        for rek_k, hws in rek_dict.items():
            key = (mod_k, rek_k)
            n_lex[key] += len(hws) * 2
            for h in hws:
                d4_hw_set.add(h)
                if h not in lex_seen[key]:
                    lex_seen[key].add(h)
                    lex_hws[key].append(h)

    # 5b. master_lexicon.sqlite (`kana_map`)
    lex_db = sqlite3.connect(f"file:{PROC_DIR / 'master_lexicon.sqlite'}?mode=ro", uri=True)
    for mod_k, rek_raw, hws_str, src in lex_db.execute(
        "SELECT modern_kana, rekishi_kana, headwords, source FROM kana_map"
    ):
        rek_k = canon_rekishi(mod_k, rek_raw)
        key = (mod_k, rek_k)
        n_lex[key] += 2 if src == "daijirin4" else 1
        for h in re.split(r"[・,、]", hws_str or ""):
            h = h.strip()
            if h and _KANJI_RE.search(h) and h not in lex_seen[key]:
                lex_seen[key].add(h)
                lex_hws[key].append(h)
    lex_db.close()

    # 5c. Identity kanji readings seen in corpus (covers any modern words not in Daijirin4 identity)
    # Only add to (rd, rd) if `sf` is NOT registered under a non-identity rekishi_kana for `rd`
    non_id_hws_by_rd: dict[str, set[str]] = defaultdict(set)
    for (mk, rk), hws in lex_hws.items():
        if mk != rk:
            non_id_hws_by_rd[mk].update(hws)
    for (sf, rd), cnt in surf_freq.most_common():
        if cnt < 3:
            break
        if sf not in non_id_hws_by_rd.get(rd, set()):
            key = (rd, rd)
            if sf not in lex_seen[key]:
                lex_seen[key].add(sf)
                lex_hws[key].append(sf)

    # 6. Kakikae tier lookup
    kakikae_tiers: dict[tuple[str, str], str] = {}
    for e in KAKIKAE_ENTRIES:
        if e.modern != e.seiji:
            kakikae_tiers[(e.modern, e.seiji)] = e.tier

    # 7. Union all (source, form) keys to populate candidate_store.sqlite
    all_keys: set[tuple[str, str]] = (
        set(n_gold.keys())
        | set(n_lex.keys())
        | set(CURATED_GLOSSES.keys())
        | set(kakikae_tiers.keys())
    )
    # Also ensure every KANA_HOMOGRAPH_CANDIDATES pair is present
    for src, forms in KANA_HOMOGRAPH_CANDIDATES.items():
        for f in forms:
            all_keys.add((src, f))

    # Build final rows with frequency-ranked crisp glosses
    db_path = PROC_DIR / "candidate_store.sqlite"
    tmp_path = PROC_DIR / "candidate_store.sqlite.tmp"
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute(
        """
        CREATE TABLE cand (
            source TEXT NOT NULL,
            form TEXT NOT NULL,
            n_gold INTEGER NOT NULL,
            n_lex INTEGER NOT NULL,
            jion INTEGER NOT NULL,
            kakikae_tier TEXT NOT NULL,
            gloss TEXT NOT NULL,
            PRIMARY KEY (source, form)
        )
        """
    )

    rows_to_insert: list[tuple[str, str, int, int, int, str, str]] = []
    for src, form in sorted(all_keys):
        ng = n_gold.get((src, form), 0)
        nl = n_lex.get((src, form), 0)
        tier = kakikae_tiers.get((src, form), "")
        hws = lex_hws.get((src, form), [])
        jion = 1 if is_jion_form(src, form, hws) else 0

        if (src, form) in CURATED_GLOSSES:
            gloss = CURATED_GLOSSES[(src, form)]
        elif hws:
            # Rank headwords by (corpus frequency, in Daijirin4, shorter is cleaner)
            ranked = sorted(
                hws,
                key=lambda h: (
                    surf_freq.get((h, src), 0),
                    1 if h in d4_hw_set else 0,
                    -len(h),
                ),
                reverse=True,
            )
            gloss = "・".join(ranked[:3])
        else:
            gloss = src

        rows_to_insert.append((src, form, ng, nl, jion, tier, gloss))

    conn.executemany(
        "INSERT INTO cand (source, form, n_gold, n_lex, jion, kakikae_tier, gloss) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows_to_insert,
    )
    conn.execute("CREATE INDEX idx_cand_source ON cand(source)")
    conn.commit()
    conn.close()
    tmp_path.replace(db_path)

    console.print(
        f"[bold green]Wrote {db_path}[/bold green]: {len(rows_to_insert):,} rows "
        f"({db_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s"
    )

    # 8. Spot-check glosses on key hard homographs!
    store = CandidateStore(db_path)
    console.print("\n[bold]Spot-checking CandidateStore glosses & priors:[/bold]")
    for sample_src in ("じしん", "かじ", "かし", "かいてん", "かんせい", "がいちゅう", "いけん", "きゅうきゅう", "いる", "弁"):
        spans = build_lattice(sample_src, PROFILE_STANDARD)
        for sp in spans:
            if sp.source == sample_src:
                cs = store.candidates(sp, PROFILE_STANDARD)[:-1]
                desc = ", ".join(f"{c.form}[{c.gloss}]({c.log_prior:.2f})" for c in cs[:4])
                console.print(f"  {sample_src} -> {desc}")

    # 9. Evaluate Prior-Only baseline on ALL 4 benchmarks + 17 profile cases!
    console.print("\n[bold]Evaluating CandidateStore Prior-Only Baseline across all benchmarks:[/bold]")
    eval_sets = [
        ("gold_v1", BENCH_DIR / "gold_v1.jsonl"),
        ("gold_v2_hard", BENCH_DIR / "gold_v2_hard.jsonl"),
        ("gold_v3_ultimate", BENCH_DIR / "gold_v3_ultimate.jsonl"),
        ("aozora_twins_test", PROC_DIR / "aozora_twins_test.jsonl"),
    ]
    for name, path in eval_sets:
        if name == "aozora_twins_test":
            raw_rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
            examples = [
                BenchmarkExample(
                    id=f"twin_{i}",
                    category=r.get("author", "aozora"),
                    modern=r["modern"],
                    seiji=r["seiji"],
                )
                for i, r in enumerate(raw_rows)
            ]
        else:
            examples = load_benchmark(path)
        preds = [convert_with_prior(ex.modern, PROFILE_STANDARD, store) for ex in examples]
        rep = evaluate_predictions(examples, preds)
        om = rep.overall
        console.print(
            f"  {name:18s}: exact={om.exact_acc:.2%} ({om.exact_matches}/{om.total}) "
            f"| char={om.char_acc:.2%} | CER={om.cer:.2%} | RT={om.roundtrip_rate:.2%}"
        )
        record_benchmark(model="Symbolic + Count Prior (v0)", dataset=name, report=rep)

    # Check all 17 profile cases
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from eval_profiles import PROFILE_TEST_CASES

    prof_ok = 0
    for tc in PROFILE_TEST_CASES:
        pred = convert_with_prior(tc.modern, tc.profile, store)
        if pred == tc.expected:
            prof_ok += 1
        else:
            console.print(f"  [red]PROFILE MISS {tc.id} ({tc.mode})[/red]: GOLD={tc.expected} | PRED={pred}")
    console.print(f"  [bold]Profile obedience (Prior v0): {prof_ok}/{len(PROFILE_TEST_CASES)}[/bold]")


if __name__ == "__main__":
    main()
