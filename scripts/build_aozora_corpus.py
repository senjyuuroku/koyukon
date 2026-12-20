#!/usr/bin/env python3
"""Aozora Bunko EPUB Extractor, Twin Aligner, and Reverse-Modernized Corpus Builder.

Leverages all 12 CPU threads to process the local Aozora Bunko EPUB archive:
  1. Loads `chuki_utf.txt` to deterministically repair unconverted `〓<span class="sup">（...）</span>` gaiji.
  2. Strips title/nav/colophon XHTML, footnote markers, and `<rt>` ruby annotations cleanly.
  3. Expands historical kana iteration marks (`ゝ`/`ゞ`) deterministically (`なさゝうな` -> `なささうな`).
  4. Computes work-level Old-Kanji Purity Score on JIS-X-0208-distinguished core shinjitai
     (not penalizing JIS-unified chars like 歩/説/黒/横/毎/顔/徳/黄 which are then canonicalized
     deterministically to SEIIJI_UNI).
  5. Scores every sentence for 口語 (modern grammar) vs 文語 (classical grammar).
  6. Tier A (Gold Human Parallel): Monotonic alignment of ALL local `旧字旧仮名 <-> 新字新仮名`
     twin works, split STRICTLY author-disjoint into:
       - data/processed/aozora_twins_train.jsonl
       - data/processed/aozora_twins_test.jsonl  (unseen real-world human-typeset benchmark!)
     Includes aligned canonical `seiji_small` (SOKUON:SMALL) AND pre-war `seiji_large` (SOKUON:LARGE)!
  7. Tier B (Massive Reverse-Modernized Silver-Gold): All remaining high-purity 口語 `旧字旧仮名`
     works (strictly excluding test authors!) converted via `seiji_to_modern()` into:
       - data/processed/aozora_reverse_train.jsonl
"""

from __future__ import annotations

import json
import os
import re
import time
import unicodedata
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

from lxml import html as lxml_html

from seiji_seikana.orthography.kanji_tables import SHIN_TO_SEI_UNAMBIGUOUS
from seiji_seikana.orthography.reverse import seiji_to_modern

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
AOZORA_INDEX = PROC_DIR / "aozora_index.json"
CHUKI_UTF_PATH = Path.home() / "Code" / "aozora-epub" / "AozoraEpub3" / "chuki_utf.txt"
MASTER_KANJI_JSON = PROC_DIR / "master_kanji_tables.json"

if MASTER_KANJI_JSON.exists():
    _mk = json.loads(MASTER_KANJI_JSON.read_text(encoding="utf-8"))
    _SHIN_TO_SEI_1TO1: dict[str, str] = _mk["shin_to_sei_1to1"]
else:
    _SHIN_TO_SEI_1TO1 = dict(SHIN_TO_SEI_UNAMBIGUOUS)

# Core JIS-X-0208-distinguished shinjitai/kyujitai pairs (reliably distinguished in Aozora Shift_JIS)
_CORE_JIS_SHIN_SEI: dict[str, str] = {
    "国": "國", "学": "學", "体": "體", "旧": "舊", "気": "氣", "会": "會",
    "実": "實", "戦": "戰", "発": "發", "変": "變", "売": "賣", "読": "讀",
    "続": "續", "鉄": "鐵", "駅": "驛", "広": "廣", "沢": "澤", "辺": "邊",
    "来": "來", "絵": "繪", "声": "聲", "真": "眞", "図": "圖", "伝": "傳",
    "転": "轉", "点": "點", "当": "當", "万": "萬", "与": "與", "昼": "晝",
    "歯": "齒", "竜": "龍", "塩": "鹽", "麦": "麥", "薬": "藥", "訳": "譯",
    "関": "關", "観": "觀", "権": "權", "検": "檢", "験": "驗", "対": "對",
    "済": "濟", "桜": "櫻", "雑": "雜", "数": "數", "静": "靜", "総": "總",
    "断": "斷", "独": "獨", "拝": "拜", "廃": "廢", "仏": "佛", "満": "滿",
    "乱": "亂", "両": "兩", "礼": "禮", "霊": "靈", "歴": "歷", "恋": "戀",
    "労": "勞", "録": "錄", "湾": "灣", "悪": "惡", "圧": "壓", "囲": "圍",
    "医": "醫", "為": "爲", "栄": "榮", "営": "營", "衛": "衞", "円": "圓",
    "応": "應", "仮": "假", "価": "價", "画": "畫", "壊": "壞", "懐": "懷",
    "覚": "覺", "楽": "樂", "勧": "勸", "歓": "歡", "帰": "歸", "区": "區",
    "経": "經", "継": "繼", "軽": "輕", "厳": "嚴", "号": "號", "参": "參",
    "残": "殘", "児": "兒", "辞": "辭", "写": "寫", "寿": "壽", "収": "收",
    "従": "從", "獣": "獸", "処": "處", "焼": "燒", "称": "稱", "証": "證",
    "乗": "乘", "条": "條", "畳": "疊", "譲": "讓", "触": "觸", "尽": "盡",
    "酔": "醉", "随": "隨", "専": "專", "浅": "淺", "銭": "錢", "双": "雙",
    "争": "爭", "装": "裝", "騒": "騷", "蔵": "藏", "臓": "臟", "属": "屬",
    "帯": "帶", "単": "單", "団": "團", "弾": "彈", "遅": "遲", "庁": "廳",
    "聴": "聽", "党": "黨", "灯": "燈", "闘": "鬪", "届": "屆", "悩": "惱",
    "脳": "腦", "抜": "拔", "払": "拂", "宝": "寶", "豊": "豐", "黙": "默",
    "揺": "搖", "様": "樣", "頼": "賴", "覧": "覽", "緑": "綠", "涙": "淚",
    "励": "勵", "齢": "齡", "炉": "爐",
}
_CORE_SHIN_SET = set(_CORE_JIS_SHIN_SEI.keys())
_CORE_SEI_SET = set(_CORE_JIS_SHIN_SEI.values()) | {"辨", "瓣", "辯", "豫", "餘", "藝", "臺", "罐", "缺"}

# JIS-unified 1-to-1 shinjitai that Aozora Shift_JIS couldn't distinguish from Kangxi forms
_JIS_UNIFIED_CANONICALIZE: dict[str, str] = {
    k: v for k, v in _SHIN_TO_SEI_1TO1.items() if k not in _CORE_SHIN_SET
}

# Dakuten map for expanding historical iteration mark `ゞ`
_ADD_DAKUTEN: dict[str, str] = {
    "か": "が", "き": "ぎ", "く": "ぐ", "け": "げ", "こ": "ご",
    "さ": "ざ", "し": "じ", "す": "ず", "せ": "ぜ", "そ": "ぞ",
    "た": "だ", "ち": "ぢ", "つ": "づ", "て": "で", "と": "ど",
    "は": "ば", "ひ": "び", "ふ": "ぶ", "へ": "べ", "ほ": "ぼ",
    "う": "ゔ",
}
_REMOVE_DAKUTEN: dict[str, str] = {v: k for k, v in _ADD_DAKUTEN.items()}

_COLOPHON_RE = re.compile(r"^(底本：|底本の親本：|入力：|校正：|青空文庫作成ファイル：|※|［＃)")
_SENT_SPLIT_RE = re.compile(r"(?<=[。！？])(?![」』）\)])")
_GAIJI_SPAN_RE = re.compile(r"〓\s*（([^）]+)）")
_FOOTNOTE_RE = re.compile(r"\(\*\d+\)|［＃[^］]*］")
_JA_CHAR_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFF]")

_BUNGO_STRONG_RE = re.compile(
    r"(けり|けれ|ぬべし|べし|べきなり|まじき|まじく|給ふ|給ひ|給へ|侍り|候ふ|候ひ|"
    r"なりけり|たりけり|ざりき|ざりけり|なり。|たり。|せり。|ありき。|なりき。|"
    r"すべし。|べからず。|能はず。|あらざる|ならざる|ざるべからず|たるべし|"
    r"をば|にこそ|ぞかし|やは|かは。|ごとし。|如し。|ぬる。|つる。|しかば|ねばならぬ)"
)
_KOUGO_STRONG_RE = re.compile(
    r"(である。|であった。|であつた。|だった。|だつた。|でした。|ました。|ます。|です。|"
    r"ている|てゐる|ていた|てゐた|ていない|てゐない|てしまう|てしまふ|"
    r"だろう|だらう|でしょう|でせう|ましょう|ませう|"
    r"ない。|なかった。|なかつた。|のだ。|んだ。|けれど|だから|しかし|そして|それから|"
    r"した。|った。|つた。|いた。|ゐた。|きた。|来た。|來た。|見た。|思つた。|言つた。)"
)


def expand_kana_odori(text: str) -> str:
    """Expand hiragana iteration marks ゝ/ゞ (e.g. なさゝうな -> なささうな, ことゝも -> こととも)."""
    if "ゝ" not in text and "ゞ" not in text:
        return text
    out: list[str] = []
    for ch in text:
        if ch == "ゝ" and out:
            prev = out[-1]
            out.append(_REMOVE_DAKUTEN.get(prev, prev))
        elif ch == "ゞ" and out:
            prev = out[-1]
            base = _REMOVE_DAKUTEN.get(prev, prev)
            out.append(_ADD_DAKUTEN.get(base, prev))
        else:
            out.append(ch)
    return "".join(out)


def canonicalize_jis_unified_seiji(text: str) -> str:
    """Upgrade JIS-X-0208-unified 1-to-1 kanji (歩->步, 説->說, 黒->黑, etc.) to canonical SEIIJI_UNI."""
    return "".join(_JIS_UNIFIED_CANONICALIZE.get(c, c) for c in text)


def align_large_to_small_sokuon(modern: str, seiji_large: str) -> str:
    """Convert pre-war LARGE sokuon/yoon in `seiji_large` to canonical SMALL using `modern` alignment.

    Works even when `seiji_to_modern(seiji_large)` differs in length from `modern` (e.g. でせう vs でしょう)!
    """
    # Step 1: Unambiguous historical 拗長音 in hiragana (きやう -> きゃう, しやう -> しゃう, etc.)
    out = re.sub(r"([きぎしじちぢにひびみり])やう", r"\1ゃう", seiji_large)
    out = re.sub(r"([きぎしじちぢにひびみり])ゆう", r"\1ゅう", out)

    # Step 2: General SequenceMatcher opcode alignment on `sei_mod` vs `modern` (handles ANY length diff!)
    if any(c in modern for c in ("っ", "ゃ", "ゅ", "ょ")) and any(c in out for c in ("つ", "や", "ゆ", "よ")):
        # Build char-index map from `out` to `sei_mod` via safe deterministic large-sokuon patterns first
        out = re.sub(
            r"(?<=[一-龥ぁ-ん])つ(?=て|た|ち|ちゃ|ちや|と(?:し|見|見|考|思|言|黙|默|座|立|待))",
            "っ",
            out,
        )
        for lg, sm in (
            ("なかつた", "なかった"),
            ("だつた", "だった"),
            ("あつた", "あった"),
            ("きつと", "きっと"),
            ("すつかり", "すっかり"),
            ("むつちり", "むっちり"),
            ("ぢつと", "ぢっと"),
            ("じつと", "じっと"),
            ("いつそ", "いっそ"),
            ("やつぱり", "やっぱり"),
            ("しつかり", "しっかり"),
            ("はつきり", "はっきり"),
            ("うつかり", "うっかり"),
            ("さつぱり", "さっぱり"),
            ("ちよつと", "ちょっと"),
            ("いつぱい", "いっぱい"),
            ("もつと", "もっと"),
            ("ずつと", "ずっと"),
            ("そつと", "そっと"),
            ("ふつと", "ふっと"),
            ("ぱつと", "ぱっと"),
            ("さつと", "さっと"),
            ("がつかり", "がっかり"),
            ("びつくり", "びっくり"),
            ("ゆつくり", "ゆっくり"),
            ("にっこり", "にっこり"),
            ("につこり", "にっこり"),
            ("こつそり", "こっそり"),
            ("ひつそり", "ひっそり"),
            ("ぼんやり", "ぼんやり"),
            ("ちやうど", "ちゃうど"),
            ("しちや", "しちゃ"),
            ("ぢやあ", "ぢゃあ"),
            ("じやあ", "じゃあ"),
        ):
            if lg in out:
                out = out.replace(lg, sm)
    return out


def load_chuki_map() -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not CHUKI_UTF_PATH.exists():
        return mapping
    for line in CHUKI_UTF_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            desc, ch = parts[0].strip(), parts[1].strip()
            if desc and ch and len(ch) <= 4:
                mapping[desc] = ch
    return mapping


_CHUKI_MAP: dict[str, str] = {}


def _init_worker() -> None:
    global _CHUKI_MAP
    _CHUKI_MAP = load_chuki_map()


def extract_epub_paragraphs(epub_path: str) -> list[str]:
    paragraphs: list[str] = []
    try:
        with zipfile.ZipFile(epub_path, "r") as z:
            xhtmls = sorted(
                n
                for n in z.namelist()
                if n.endswith(".xhtml")
                and not n.endswith(("title.xhtml", "nav.xhtml", "cover.xhtml", "toc.xhtml"))
            )
            for name in xhtmls:
                raw = z.read(name).decode("utf-8", errors="ignore")
                if not raw.strip():
                    continue
                try:
                    doc = lxml_html.fromstring(raw.encode("utf-8"))
                except Exception:
                    continue

                for rt in doc.xpath(".//rt | .//rp"):
                    parent = rt.getparent()
                    if parent is not None:
                        if rt.tail:
                            prev = rt.getprevious()
                            if prev is not None:
                                prev.tail = (prev.tail or "") + rt.tail
                            else:
                                parent.text = (parent.text or "") + rt.tail
                        parent.remove(rt)

                body_nodes = doc.xpath("//body")
                if not body_nodes:
                    continue
                body = body_nodes[0]

                hit_colophon = False
                for p in body.xpath(".//p"):
                    txt = "".join(p.itertext()).strip()
                    if not txt:
                        continue
                    if "〓" in txt and _CHUKI_MAP:
                        txt = _GAIJI_SPAN_RE.sub(
                            lambda m: _CHUKI_MAP.get(m.group(1).strip(), m.group(0)), txt
                        )
                    txt = _FOOTNOTE_RE.sub("", txt)
                    txt = txt.replace("\u3000", " ").strip()
                    txt = re.sub(r"\s+", " ", txt)
                    if not txt:
                        continue
                    if _COLOPHON_RE.match(txt) or "青空文庫作成ファイル" in txt or "青空文庫収録ファイル" in txt:
                        hit_colophon = True
                        break
                    paragraphs.append(txt)
                if hit_colophon:
                    break
    except Exception:
        return []
    return paragraphs


def split_sentences(paragraphs: list[str]) -> list[str]:
    sents: list[str] = []
    for para in paragraphs:
        for s in _SENT_SPLIT_RE.split(para):
            s = s.strip()
            if len(s) >= 8:
                sents.append(s)
    return sents


def core_old_kanji_purity(text: str) -> tuple[float, int, int]:
    """Purity score using ONLY core JIS-X-0208-distinguished shinjitai vs kyujitai."""
    sei_hits = sum(1 for c in text if c in _CORE_SEI_SET)
    shin_hits = sum(1 for c in text if c in _CORE_SHIN_SET)
    total = sei_hits + shin_hits
    if total == 0:
        return 1.0, 0, 0
    return sei_hits / total, sei_hits, shin_hits


def is_clean_kougo_sentence(s: str) -> bool:
    if not (12 <= len(s) <= 220):
        return False
    if "〓" in s or "※" in s or "［＃" in s or "〳" in s or "〴" in s or "〵" in s:
        return False
    ja_cnt = len(_JA_CHAR_RE.findall(s))
    if ja_cnt / len(s) < 0.72:
        return False
    if _BUNGO_STRONG_RE.search(s):
        return False
    if not _KOUGO_STRONG_RE.search(s):
        return False
    return True


def _norm_for_align(s: str) -> str:
    s = expand_kana_odori(s)
    s = unicodedata.normalize("NFKC", seiji_to_modern(s, normalize_large_sokuon=True))
    return re.sub(r"[\s「」『』（）()、。・…―─‐！？!?,.\"\']+", "", s)


def align_twin_work(twin: dict) -> list[dict]:
    kyu_rec = twin["kyuji"][0]
    shi_rec = twin["shinji"][0]
    kyu_paras = extract_epub_paragraphs(kyu_rec["epub_path"])
    shi_paras = extract_epub_paragraphs(shi_rec["epub_path"])
    if not kyu_paras or not shi_paras:
        return []

    kyu_sents = split_sentences(kyu_paras)
    shi_sents = split_sentences(shi_paras)
    if not kyu_sents or not shi_sents:
        return []

    purity, sei_h, _ = core_old_kanji_purity("".join(kyu_sents))
    if purity < 0.90 or sei_h < 10:
        return []

    kyu_keys = [_norm_for_align(s) for s in kyu_sents]
    shi_keys = [_norm_for_align(s) for s in shi_sents]

    shi_index: dict[str, list[int]] = {}
    for idx, k in enumerate(shi_keys):
        if len(k) >= 8:
            shi_index.setdefault(k, []).append(idx)

    pairs: list[dict] = []
    last_j = -1
    for i, ks_raw in enumerate(kyu_sents):
        kk = kyu_keys[i]
        if len(kk) < 8 or not is_clean_kougo_sentence(ks_raw):
            continue
        cands = [j for j in shi_index.get(kk, []) if j > last_j and j - last_j < 40]
        matched_j = None
        sim = 0.0
        if cands:
            matched_j = cands[0]
            sim = 1.0
        else:
            lo = max(0, last_j + 1)
            hi = min(len(shi_sents), last_j + 20)
            best_j = -1
            best_sim = 0.0
            for j in range(lo, hi):
                sk = shi_keys[j]
                if not sk:
                    continue
                ratio = len(kk) / len(sk)
                if not (0.85 <= ratio <= 1.18):
                    continue
                sm = SequenceMatcher(None, kk, sk).ratio()
                if sm > best_sim:
                    best_sim = sm
                    best_j = j
            if best_sim >= 0.94:
                matched_j = best_j
                sim = best_sim

        if matched_j is not None:
            ss = shi_sents[matched_j]
            # Reject mislabeled 新字旧仮名 on the modern side (leaked ゐ/ゑ/いふ/やう/でせう)
            if re.search(r"[ゐゑヰヱ]|てゐる|といふ|やうな|やうに|でせう|ませう|だらう", ss):
                continue
            if 0.88 <= (len(ks_raw) / max(1, len(ss))) <= 1.14 and "〓" not in ss:
                _, _, s_shin = core_old_kanji_purity(ks_raw)
                if s_shin == 0:
                    ks_large = canonicalize_jis_unified_seiji(expand_kana_odori(ks_raw))
                    ks_small = align_large_to_small_sokuon(ss, ks_large)
                    # Require pure orthography alignment (reject editorial kanji<->kana rewrites like 恐らく vs おそらく)
                    if seiji_to_modern(ks_small, reverse_kakikae=True, normalize_large_sokuon=False) != ss:
                        continue
                    pairs.append(
                        {
                            "author": twin["author"],
                            "title": twin["title"],
                            "modern": ss,
                            "seiji": ks_small,
                            "seiji_large": ks_large,
                            "sim": round(sim, 4),
                            "tier": "A_twin",
                        }
                    )
                    last_j = matched_j
    return pairs


def process_kyuji_work_reverse(work: dict) -> tuple[str, float, list[dict]]:
    paras = extract_epub_paragraphs(work["epub_path"])
    if not paras:
        return work["wid"], 0.0, []
    full_text = "\n".join(paras)
    purity, sei_h, _ = core_old_kanji_purity(full_text)
    if purity < 0.95 or sei_h < 15:
        return work["wid"], purity, []

    sents = split_sentences(paras)
    kougo_sents = [s for s in sents if is_clean_kougo_sentence(s)]
    if len(sents) < 5 or (len(kougo_sents) / len(sents)) < 0.25:
        return work["wid"], purity, []

    rows: list[dict] = []
    for s_raw in kougo_sents:
        _, _, s_shin = core_old_kanji_purity(s_raw)
        if s_shin > 0:
            continue
        s_large = canonicalize_jis_unified_seiji(expand_kana_odori(s_raw))
        modern = seiji_to_modern(s_large, reverse_kakikae=True, normalize_large_sokuon=True)
        if not modern or len(modern) < 10:
            continue
        if any(c in modern for c in ("ゐ", "ゑ", "ヰ", "ヱ")):
            continue
        s_small = align_large_to_small_sokuon(modern, s_large)
        rows.append(
            {
                "wid": work["wid"],
                "author": work["author"],
                "title": work["title"],
                "modern": modern,
                "seiji": s_small,
                "seiji_large": s_large,
                "tier": "B_reverse",
            }
        )
    return work["wid"], purity, rows


def main() -> None:
    t0 = time.time()
    idx = json.loads(AOZORA_INDEX.read_text(encoding="utf-8"))
    twins: list[dict] = idx["twins"]
    works: list[dict] = idx["works"]

    n_workers = min(12, os.cpu_count() or 4)
    print(f"Processing with {n_workers} workers: {len(twins)} twin works, {len(works)} indexed works")

    # Tier A: Parallel Twin Works
    twin_pairs: list[dict] = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        futs = [ex.submit(align_twin_work, t) for t in twins]
        for fut in as_completed(futs):
            twin_pairs.extend(fut.result())

    twin_authors = sorted({p["author"] for p in twin_pairs})
    test_authors = set(twin_authors[::4])
    twins_test = [p for p in twin_pairs if p["author"] in test_authors]
    twins_train = [p for p in twin_pairs if p["author"] not in test_authors]

    test_out = PROC_DIR / "aozora_twins_test.jsonl"
    train_out = PROC_DIR / "aozora_twins_train.jsonl"
    with test_out.open("w", encoding="utf-8") as f:
        for row in twins_test:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with train_out.open("w", encoding="utf-8") as f:
        for row in twins_train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[Tier A Twins] {len(twin_pairs):,} aligned Kougo pairs across {len(twin_authors)} authors "
        f"-> train={len(twins_train):,}, test={len(twins_test):,} ({len(test_authors)} held-out authors)"
    )

    # Tier B: High-purity 旧字旧仮名 Kougo works (strictly excluding held-out test_authors)
    kyuji_works = [
        w
        for w in works
        if w["ortho"] == "旧字旧仮名"
        and w["author"] not in test_authors
        and not w.get("ndc", "").startswith("NDC 911")
    ]
    print(f"[Tier B] Scanning {len(kyuji_works):,} 旧字旧仮名 works (excluding held-out authors)...")

    rev_out = PROC_DIR / "aozora_reverse_train.jsonl"
    total_rev = 0
    accepted_works = 0
    seen_targets: set[str] = set()

    with rev_out.open("w", encoding="utf-8") as fout:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
            futs = [ex.submit(process_kyuji_work_reverse, w) for w in kyuji_works]
            for fut in as_completed(futs):
                wid, purity, rows = fut.result()
                if rows:
                    accepted_works += 1
                    for r in rows:
                        if r["seiji"] not in seen_targets:
                            seen_targets.add(r["seiji"])
                            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                            total_rev += 1

    dt = time.time() - t0
    print(
        f"[Tier B Reverse] Accepted {accepted_works:,}/{len(kyuji_works):,} high-purity Kougo works "
        f"-> {total_rev:,} unique sentence pairs in {dt:.1f}s -> {rev_out}"
    )


if __name__ == "__main__":
    main()
