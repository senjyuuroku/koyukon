"""Build v9 multi-domain training & dev span datasets (`span_train_v9.jsonl`, `span_dev_v9.jsonl`).

Combines:
  1. All ~387k rows of `span_train_v8_1.jsonl` (selectively re-aligned to Pass-4 `build_lattice()`).
  2. NEW `imperial_diet_v9`: ~15k-25k clean spoken parliamentary 正字・正仮名 sentences from the
     90th Imperial Diet (June-Oct 1946) across 12 fresh policy domains, STRICTLY speaker-disjoint
     from `BEYOND_HELDOUT` (and zero sentence overlap with `BEYOND_DEV`).
  3. NEW `wikisource_non_aozora_v9`: ~15k-25k clean non-Aozora historical Japanese sentences from
     Ja-Wikisource (essays, history, textbooks, statutory law, Meiji bungo), STRICTLY work-disjoint
     from `BEYOND_HELDOUT` and all Aozora titles/authors (and zero sentence overlap with `BEYOND_DEV`).
  4. NEW `contrast_v9`: Targeted zero-leakage multi-way & 1-to-N kanji contrast rows (`艘/層/総/然う`,
     `余/餘`, `予/豫`, `たいしょう`, `なんじ`, `はひる/はゐる` dual-in-sentence, `弁` 6-way, `画`, `あい`).

Enforces automated zero-leakage assertions against ALL benchmarks (`gold_v1..v6_extreme`,
`aozora_twins_test`, 15 heldout Aozora works, AND `BEYOND_DEV` + `BEYOND_HELDOUT`).
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from rich.console import Console

from seiji_seikana.models.span_scorer import profile_from_dict
from seiji_seikana.orthography.profile import PROFILE_STANDARD
from seiji_seikana.orthography.reverse import seiji_to_modern
from seiji_seikana.orthography.symbolic import _convert_kanji_chars, build_lattice

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
BENCH_DIR = REPO_ROOT / "data" / "benchmark"
SCRATCH = Path(
    "/home/tism/.gemini/antigravity-cli/brain/9c8ccdbc-8ec5-4c39-bb00-416f194ae2a0/scratch"
)
CACHE_DIR = SCRATCH / "beyond_aozora_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

V8_1_TRAIN = PROC_DIR / "span_train_v8_1.jsonl"
V8_1_DEV = PROC_DIR / "span_dev_v8_1.jsonl"
V9_TRAIN = PROC_DIR / "span_train_v9.jsonl"
V9_DEV = PROC_DIR / "span_dev_v9.jsonl"
TWINS_CACHE = Path(
    os.environ.get("KOYUKON_TWINS_CACHE", str(PROC_DIR / "unfiltered_twins_cache.json"))
)

PROF_STD = {"kakikae": "standard", "jion": "on", "you": "conservative", "mazegaki": "off"}

_PASS4_TRIGGERS = (
    "酬い",
    "報い",
    "愧ず",
    "恥ず",
    "怖ず",
    "閉ず",
    "綴ず",
    "出ず",
    "撫ず",
    "憂う",
    "恋う",
    "強う",
    "さえぎ",
    "ひとえに",
    "宜しゅう",
    "よろしゅう",
    "よう",
    "向う",
    "いいて",
    "いいけ",
    "いいたま",
    "工合い",
    "唄うたい",
    "しかし",
    "なんじ",
    "おおいかぶ",
    "一そう",
    "にはい",
    "へはい",
)

SMALL_TO_LARGE = str.maketrans(
    "ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ",
    "あいうえおつやゆよわアイウエオツヤユヨワ",
)
HIST_MARKER_RE = re.compile(
    r"[ゐゑ]|てゐ|といふ|と云ふ|やうな|やうに|さうな|でせう|ませう|だらう|"
    r"思ひ|思ふ|言ふ|言は|云ふ|云は|行ふ|行ひ|扱ふ|違ふ|從ふ|從ひ|貰ひ|買ふ|使ふ|"
    r"給ふ|給へ|たまふ|たまへ|候ふ|居り|先づ|茲に|於て|於き"
)
MOD_KANA_POLLUTE_RE = re.compile(
    r"思いま|言い|言う|言わ|行いま|行われ|違い|従い|従う|でしょう|ましょう|だろう|ような|ように|ていま|ており"
)
HIRA_RE = re.compile(r"[\u3041-\u3096]")
KATA_RE = re.compile(r"[\u30A1-\u30F6]")
KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")
BAD_CHAR_RE = re.compile(r"[〓■□◆◇★☆※†‡\[\]［］《》\|｜{}<>＜＞=＝_＿/／\\〔〕]")
WHITESPACE_RE = re.compile(r"[\r\n\t\u3000 ]+")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？])")
DAKUTEN = str.maketrans(
    "かきくけこさしすせそたちつてとはひふへほ",
    "がぎぐげござじずぜぞだぢづでどばびぶべぼ",
)
_LARGE_TSU_SAFE_RE = re.compile(
    r"(?<=[一-龥])つ(?=(?:て|た|たり|たら|ても|ては))|"
    r"(?<=よ)つ(?=(?:て|た))|(?<=も)つ(?=(?:て|た))|(?<=な)つ(?=(?:て|た))|"
    r"(?<=あ)つ(?=(?:て|た))|(?<=い)つ(?=(?:て|た))|(?<=や)つ(?=(?:て|た))|"
    r"(?<=と)つ(?=(?:て|た))|(?<=き)つ(?=(?:て|た))|(?<=し)つ(?=(?:て|た))"
)


def expand_odori(s: str) -> str:
    out: list[str] = []
    for ch in s:
        if ch == "ゝ" and out:
            out.append(out[-1])
        elif ch == "ゞ" and out:
            out.append(out[-1].translate(DAKUTEN))
        else:
            out.append(ch)
    return "".join(out)


def clean_modern(gold: str) -> str:
    m = seiji_to_modern(gold)

    def _sub(match: re.Match[str]) -> str:
        idx = match.start()
        if idx > 0 and m[idx - 1] in ("つ", "づ", "ず"):
            return "つ"
        return "っ"

    m = _LARGE_TSU_SAFE_RE.sub(_sub, m)
    m = m.replace("じやない", "じゃない").replace("じやありませ", "じゃありませ").replace("じやなか", "じゃなか")
    return m


def is_clean_hist_sentence(g: str) -> bool:
    if not (18 <= len(g) <= 155):
        return False
    if BAD_CHAR_RE.search(g) or re.search(r"[（(][ぁ-んァ-ヶ]{1,8}[）)]", g):
        return False
    if re.match(r"^[0-9０-９]{1,3}", g):
        return False
    n_hira = len(HIRA_RE.findall(g))
    n_kata = len(KATA_RE.findall(g))
    n_kanji = len(KANJI_RE.findall(g))
    if n_hira < 7 or n_kanji < 3 or n_hira / len(g) < 0.25 or n_kata > n_hira * 0.45:
        return False
    if MOD_KANA_POLLUTE_RE.search(g):
        return False
    return sum(1 for c in g if "a" <= c.lower() <= "z" or "0" <= c <= "9") <= 3


def realign_row(r: dict) -> dict | None:
    prof = profile_from_dict(r["profile"])
    spans = build_lattice(r["modern"], prof)
    amb_spans = [sp for sp in spans if sp.is_ambiguous]
    if not amb_spans:
        return None
    used_new: set[int] = set()
    idx_map: dict[int, int] = {}
    new_labels: list[dict] = []
    for lb in r.get("labels", []):
        old_i = int(lb["amb_idx"])
        src = lb["source"]
        gf = lb["gold_form"]
        matches = [
            ni for ni, sp in enumerate(amb_spans) if ni not in used_new and sp.source == src
        ]
        if not matches:
            continue
        exact = [ni for ni in matches if gf in amb_spans[ni].candidates]
        pool = exact if exact else matches
        best_ni = min(pool, key=lambda ni: abs(ni - old_i))
        used_new.add(best_ni)
        idx_map[old_i] = best_ni
        nlb = dict(lb)
        nlb["amb_idx"] = best_ni
        new_labels.append(nlb)
    if not new_labels:
        return None
    new_pairs = [
        [idx_map[int(p[0])], idx_map[int(p[1])]]
        for p in r.get("pairs", [])
        if len(p) == 2 and int(p[0]) in idx_map and int(p[1]) in idx_map
    ]
    out = dict(r)
    out["labels"] = new_labels
    out["pairs"] = new_pairs
    return out


def align_historical_sentence(modern: str, gold_raw: str, kind: str) -> list[dict] | None:
    """Align `build_lattice(modern)` greedily against authentic historical `gold_raw`."""
    spans = build_lattice(modern, PROFILE_STANDARD)
    if not any(sp.is_ambiguous for sp in spans):
        return None

    g_large = gold_raw.translate(SMALL_TO_LARGE)
    pos = 0
    amb_idx = 0
    labels: list[dict] = []

    for sp in spans:
        if not sp.is_ambiguous:
            cand0 = sp.candidates[0]
            # Allow either canonical Seiji (cand0) or original source kanji (e.g. 爲/為, 萬/万)
            # so minor non-ambiguous kanji print variants in Diet/Wikisource don't drop clean kana spans!
            opts = [cand0, sp.source] if cand0 != sp.source else [cand0]
            matched_len = -1
            for opt in opts:
                ol = len(opt)
                if pos + ol <= len(gold_raw) and (
                    gold_raw[pos : pos + ol] == opt
                    or g_large[pos : pos + ol] == opt.translate(SMALL_TO_LARGE)
                ):
                    matched_len = ol
                    break
            if matched_len < 0:
                return None
            pos += matched_len
        else:
            cur_amb = amb_idx
            amb_idx += 1
            matched_form: str | None = None
            matched_len = -1
            for cand in sorted(sp.candidates, key=len, reverse=True):
                cl = len(cand)
                if pos + cl <= len(gold_raw) and (
                    gold_raw[pos : pos + cl] == cand
                    or g_large[pos : pos + cl] == cand.translate(SMALL_TO_LARGE)
                ):
                    matched_form = cand
                    matched_len = cl
                    break
            if matched_form is None:
                return None
            pos += matched_len
            labels.append(
                {
                    "amb_idx": cur_amb,
                    "source": sp.source,
                    "gold_form": matched_form,
                    "kind": kind,
                }
            )

    if pos != len(gold_raw) or not labels:
        return None
    return labels


def load_exclusions() -> tuple[set[str], set[str], set[str], set[str]]:
    """Return (forbidden_sents, heldout_diet_speakers, heldout_ws_groups, aozora_titles_authors)."""
    forb: set[str] = set()
    for bpath in sorted(BENCH_DIR.glob("gold_v*.jsonl")):
        for line in bpath.open(encoding="utf-8"):
            if line.strip():
                forb.add(json.loads(line)["modern"].strip())

    tw_test = PROC_DIR / "aozora_twins_test.jsonl"
    if tw_test.exists():
        for line in tw_test.open(encoding="utf-8"):
            if line.strip():
                forb.add(json.loads(line)["modern"].strip())

    if TWINS_CACHE.exists():
        for w in json.loads(TWINS_CACHE.read_text(encoding="utf-8")):
            if w.get("heldout"):
                for m, _ in w["pairs"]:
                    forb.add(m.strip())

    ho_diet_speakers: set[str] = set()
    ho_ws_groups: set[str] = set()
    split_p = SCRATCH / "beyond_aozora_split.jsonl"
    if split_p.exists():
        for line in split_p.open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            forb.add(r["modern"].strip())
            if r.get("split") == "heldout":
                gk = r.get("group_key", "")
                if gk.startswith("diet:"):
                    ho_diet_speakers.add(gk[5:])
                else:
                    ho_ws_groups.add(gk)
                    if ":" in gk:
                        ho_ws_groups.add(gk.split(":", 1)[1])

    idx = json.loads((PROC_DIR / "aozora_index.json").read_text(encoding="utf-8"))
    aoz_names = {w["title"].strip() for w in idx["works"] if len(w.get("title", "").strip()) >= 2}
    aoz_names |= {w["author"].strip() for w in idx["works"] if len(w.get("author", "").strip()) >= 3}
    return forb, ho_diet_speakers, ho_ws_groups, aoz_names


def mine_imperial_diet_v9(
    forb: set[str],
    ho_speakers: set[str],
    seen_modern: set[str],
    target_rows: int = 16000,
) -> list[dict]:
    """Mine clean spoken parliamentary 正字・正仮名 sentences strictly speaker-disjoint from HELDOUT."""
    topics = [
        ("工業", "kogyo"),
        ("交通", "kotsu"),
        ("貿易", "boeki"),
        ("社會", "shakai"),
        ("文化", "bunka"),
        ("治安", "chian"),
        ("司法", "shiho"),
        ("厚生", "kosei"),
        ("通信", "tsushin"),
        ("食糧", "shokuryo"),
        ("復興", "fukko"),
        ("地方", "chiho"),
        ("警察", "keisatsu"),
        ("金融", "kinyu"),
        ("産業", "sangyo"),
        ("税制", "zeisei"),
    ]
    MEGA_HUBS = {"いる", "いた", "いて", "いない", "います", "よう", "そう", "こう", "おる", "おり"}
    hub_cnt: Counter[str] = Counter()
    rows: list[dict] = []
    speakers_used: set[str] = set()

    for kw, slug in topics:
        if len(rows) >= target_rows:
            break
        cache_f = CACHE_DIR / f"diet90_train_{slug}.json"
        if cache_f.exists():
            recs = json.loads(cache_f.read_text(encoding="utf-8"))
        else:
            u = "https://teikokugikai-i.ndl.go.jp/api/emp/speech?" + urllib.parse.urlencode(
                {
                    "any": f"{kw} 思ひます",
                    "maximumRecords": 80,
                    "recordPacking": "json",
                    "from": "1946-06-20",
                    "until": "1946-10-15",
                }
            )
            try:
                req = urllib.request.Request(u, headers={"User-Agent": "koyukon-research/1.0"})
                with urllib.request.urlopen(req, timeout=25) as r:
                    d = json.loads(r.read().decode("utf-8"))
                recs = d.get("speechRecord", [])
                cache_f.write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")
                time.sleep(0.25)
            except (OSError, ValueError, KeyError) as exc:
                console.print(f"[yellow]Diet90 fetch warn ({kw}): {exc}[/yellow]")
                continue

        for rec in recs:
            if len(rows) >= target_rows:
                break
            speaker = (rec.get("speaker") or "").strip()
            if not speaker or speaker == "会議録情報" or speaker in ho_speakers:
                continue
            speech = rec.get("speech", "")
            speech = re.sub(r"^○[^\u3000\s]+[\u3000\s]+", "", speech.strip())
            speech = re.sub(r"〔[^〕]{0,80}〕", "", speech)
            speech = re.sub(r"（拍手[^）]{0,20}）", "", speech)
            speech = WHITESPACE_RE.sub("", speech)
            if len(speech) < 80:
                continue
            if len(HIST_MARKER_RE.findall(speech)) / max(1, len(speech)) * 1000 < 4.0:
                continue
            if "。" in speech:
                raw_sents = SENT_SPLIT_RE.split(speech)
            else:
                chunked = re.sub(
                    r"(ます|ました|ません|であります|でありました|ございます|ございました|思ひます|存します|存じます)、",
                    r"\1。\n",
                    speech,
                )
                raw_sents = [x.strip() for x in chunked.splitlines() if x.strip()]

            for raw_s in raw_sents:
                if len(rows) >= target_rows:
                    break
                g = expand_odori(raw_s.strip())
                if not is_clean_hist_sentence(g):
                    continue
                m = clean_modern(g)
                if not m or m == g or "ゐ" in m or "ゑ" in m:
                    continue
                ms = m.strip()
                if ms in forb or ms in seen_modern:
                    continue
                labels = align_historical_sentence(ms, g, kind="imperial_diet_v9")
                if not labels:
                    continue
                if all(lb["source"] in MEGA_HUBS and hub_cnt[lb["source"]] >= 1200 for lb in labels):
                    continue
                for lb in labels:
                    hub_cnt[lb["source"]] += 1
                seen_modern.add(ms)
                speakers_used.add(speaker)
                rows.append(
                    {
                        "modern": ms,
                        "profile": PROF_STD,
                        "labels": labels,
                        "pairs": [],
                        "stream": "imperial_diet_v9",
                    }
                )

    console.print(
        f"[green]Mined {len(rows):,} Imperial Diet 1946 train rows[/green] "
        f"across {len(speakers_used)} speakers (0 heldout speaker overlap)!"
    )
    return rows


def mine_wikisource_v9(
    forb: set[str],
    ho_ws_groups: set[str],
    aoz_names: set[str],
    seen_modern: set[str],
    target_rows: int = 16000,
) -> list[dict]:
    """Mine clean non-Aozora Ja-Wikisource sentences strictly work-disjoint from HELDOUT."""
    pq_path = CACHE_DIR / "wikisource_ja.parquet"
    if not pq_path.exists():
        console.print("[yellow]wikisource_ja.parquet not cached, skipping.[/yellow]")
        return []

    tbl = pq.read_table(pq_path, columns=["title", "text"])
    titles_col = tbl["title"].to_pylist()
    texts_col = tbl["text"].to_pylist()

    PRE_MEIJI_EXCLUDE = (
        "万葉集", "枕草子", "徒然草", "今鏡", "更級日記", "金槐和歌集", "春秋左氏傳",
        "蓮如上人", "法然上人", "フトマニ", "秘傳千羽鶴折形", "葵上", "井筒",
        "さんふらんしすこ", "さんゑうすたきよ", "さんぺいとろ", "七箇條の起請文",
        "類聚證", "明治天皇御集", "公園唱歌", "新撰髄脳",
    )

    MEGA_HUBS = {"いる", "いた", "いて", "いない", "います", "よう", "そう", "こう", "おる", "おり"}
    hub_cnt: Counter[str] = Counter()
    rows: list[dict] = []
    works_used: set[str] = set()

    pages = list(zip(titles_col, texts_col))
    random.seed(2026099)
    random.shuffle(pages)

    for title, tx in pages:
        if len(rows) >= target_rows:
            break
        if not title or ":" in title or len(tx or "") < 600:
            continue
        if "青空文庫" in tx or "aozora" in tx.lower():
            continue
        base = re.split(r"[/ 　（(]", title)[0].strip()
        if base in aoz_names or title in aoz_names:
            continue
        if any(ex in title for ex in PRE_MEIJI_EXCLUDE):
            continue
        # STRICT HELDOUT WORK EXCLUSION
        if base in ho_ws_groups or title in ho_ws_groups:
            continue
        if title.startswith("初等科國語"):
            m_vol = re.match(r"(初等科國語\s*[一二三四五六七八])", title)
            vol_key = m_vol.group(1) if m_vol else title.split("/")[0]
            if vol_key in ho_ws_groups or f"textbook:{vol_key}" in ho_ws_groups:
                continue

        sample = tx[:6000]
        n_h = len(HIRA_RE.findall(sample))
        n_k = len(KATA_RE.findall(sample))
        if n_h < 200 or n_h < n_k * 2.0 or len(MOD_KANA_POLLUTE_RE.findall(sample)) >= 3:
            continue
        if len(HIST_MARKER_RE.findall(sample)) / max(1, len(sample)) * 1000 < 3.0:
            continue
        if not re.search(r"[國學會對實當萬經廣變體來處聲寫圖發氣]", sample):
            continue

        raw_sents: list[str] = []
        for p in tx.splitlines():
            p = p.strip()
            if len(p) < 20 or p.startswith(("==", "[[", "{{", "*", "#", "|", "底本", "出典", "注", "↑")):
                continue
            p = re.sub(r"^[0-9０-９]{1,3}[\s　]*", "", p)
            raw_sents.extend(SENT_SPLIT_RE.split(WHITESPACE_RE.sub("", p)))
        random.shuffle(raw_sents)

        w_added = 0
        for raw_s in raw_sents:
            if w_added >= 250 or len(rows) >= target_rows:
                break
            g = expand_odori(raw_s.strip())
            if not is_clean_hist_sentence(g):
                continue
            m = clean_modern(g)
            if not m or m == g or "ゐ" in m or "ゑ" in m:
                continue
            ms = m.strip()
            if ms in forb or ms in seen_modern:
                continue
            labels = align_historical_sentence(ms, g, kind="wikisource_non_aozora_v9")
            if not labels:
                continue
            if all(lb["source"] in MEGA_HUBS and hub_cnt[lb["source"]] >= 1200 for lb in labels):
                continue
            for lb in labels:
                hub_cnt[lb["source"]] += 1
            seen_modern.add(ms)
            works_used.add(base)
            rows.append(
                {
                    "modern": ms,
                    "profile": PROF_STD,
                    "labels": labels,
                    "pairs": [],
                    "stream": "wikisource_non_aozora_v9",
                }
            )
            w_added += 1

    console.print(
        f"[green]Mined {len(rows):,} Non-Aozora Wikisource train rows[/green] "
        f"across {len(works_used)} works (0 heldout work overlap)!"
    )
    return rows


def build_v9_contrast_rows(forb: set[str]) -> list[dict]:
    """Targeted natural contrast rows for v9 weak spots (ZERO overlap with gold_v1..v6/heldout)."""
    examples: list[tuple[str, list[tuple[str, str]]]] = [
        # --- そう: 艘 (さう) vs 層 (そう) vs 総 (そう) vs 然う (さう) ---
        ("遠い沖合に木造の漁船が二そう浮かんでいるのが見えた。", [("そう", "さう")]),
        ("長崎の港にオランダ商船が一そう入港して荷を降ろした。", [("一そう", "一さう")]),
        ("嵐を逃れた大型帆船三そうが湾内に錨を下ろした。", [("そう", "さう")]),
        ("川辺に繋いだ小舟五そうを船頭が丁寧に点検していた。", [("そう", "さう")]),
        ("遣唐使の船四そうが博多の津から大海原へ漕ぎ出した。", [("そう", "さう")]),
        ("霧の中から貨物船が一そうゆっくりと姿を現した。", [("一そう", "一さう")]),
        ("今回の改革によって地域の産業は一そう発展するだろう。", [("一そう", "一そう")]),
        ("夜が更けるにつれて海の風は一そう冷たくなった。", [("一そう", "一そう")]),
        ("古い和船二そうを修復して資料館に展示することになった。", [("そう", "さう")]),
        ("この防寒着は断熱材を挟んだ三そう構造になっている。", [("そう", "そう")]),
        ("新しい橋梁の床版は二そうの鋼板を重ねて強度を高めた。", [("そう", "そう")]),
        ("地質調査の結果、地下深くに厚い粘土の二そうが確認された。", [("そう", "そう")]),
        ("港に停泊する二そうの漁船と、岸壁の二そう構造の倉庫を見比べた。", [("そう", "さう"), ("そう", "そう")]),
        ("一そうの調査船に乗り込み、海底の三そう構造の地層を音波で探った。", [("一そう", "一さう"), ("そう", "そう")]),
        ("沖に浮かぶ一そうの帆船を見つめ、海への思いが一そう深まった。", [("一そう", "一さう"), ("一そう", "一そう")]),
        ("そう説明した船長は、三そうの船団を率いて全艦のそう点検を命じた。", [("そう", "さう"), ("そう", "さう"), ("そう", "そう")]),
        # --- たいしょう: 大正・大将・対象 (たいしゃう) vs 対照・対称 (たいせう) vs 大勝 (たいしょう) ---
        ("たいしょう時代に入ると都市部で新しい市民文化が花開いた。", [("たいしょう", "たいしゃう")]),
        ("たいしょうデモクラシーの思潮が言論界に広く浸透した。", [("たいしょう", "たいしゃう")]),
        ("たいしょう十二年の大震災は東京の街並みを一変させた。", [("たいしょう", "たいしゃう")]),
        ("軍を率いるたいしょうは前線に立って兵士たちを鼓舞した。", [("たいしょう", "たいしゃう")]),
        ("アンケートの調査たいしょうを全国の大学生に広げた。", [("たいしょう", "たいしゃう")]),
        ("補助金の支給たいしょうとなる世帯の条件を確認する。", [("たいしょう", "たいしゃう")]),
        ("二つの古写本を丹念にたいしょうして異同を洗い出した。", [("たいしょう", "たいせう")]),
        ("静かな日本庭園と賑やかな繁華街は鮮やかなたいしょうをなす。", [("たいしょう", "たいせう")]),
        ("雪の結晶は美しい左右たいしょうの幾何学模様を描く。", [("たいしょう", "たいせう")]),
        ("決勝戦で地元チームが圧倒的な点差でたいしょうを収めた。", [("たいしょう", "たいしょう")]),
        ("たいしょう時代の洋館は、左右たいしょうの美しい外観を誇っている。", [("たいしょう", "たいしゃう"), ("たいしょう", "たいせう")]),
        ("研究のたいしょうとした二冊の史料のたいしょうを行い、たいしょう期の世相を論じた。", [("たいしょう", "たいしゃう"), ("たいしょう", "たいせう"), ("たいしょう", "たいしゃう")]),
        ("たいしょう時代の野球大会で母校が劇的なたいしょうを飾った。", [("たいしょう", "たいしゃう"), ("たいしょう", "たいしょう")]),
        # --- 余 (一人称 余は/余の/余が/余を/余に) vs 餘 (餘裕/餘韻/餘地/餘生) ---
        ("余は長年この問題を研究してきたが、未だ確信を得ない。", [("余", "余")]),
        ("余の記憶する限り、あの冬の寒さは格別であった。", [("余", "余")]),
        ("余が若き日に学んだ恩師の教えは今も胸に生きている。", [("余", "余")]),
        ("諸君の熱意は余を大いに感動せしめた。", [("余", "余")]),
        ("余にとって最も大切なのは、学問への誠実な姿勢である。", [("余", "余")]),
        ("余は決して諦めず、残された時間を有効に活用する。", [("余", "余")]),
        ("この計画にはまだ検討の余地が十分に残されている。", [("余", "餘")]),
        ("音楽会の深い余韻に浸りながら夜の道を歩いて帰った。", [("余", "餘")]),
        ("余はすでに老いたが、まだ余力を振り絞って筆を執る。", [("余", "余"), ("余", "餘")]),
        ("余の考えでは、これ以上妥協する余地はない。", [("余", "余"), ("余", "餘")]),
        # --- 予 (一人称 予は/予の/予が) vs 豫 (豫定/豫算/豫測) ---
        ("予は明日より京都へ赴き、古文書の調査を行う。", [("予", "予")]),
        ("予の所見を率直に述べれば、時期尚早と言わざるを得ない。", [("予", "予")]),
        ("予は来週の予定表を開き、予算の配分を見直した。", [("予", "予")]),
        # --- はひる (入る) vs はゐる (は居る) SAME-SENTENCE DUAL CONTRASTS ---
        ("森にはいると涼しい風が吹き、小屋にはいる番犬が尾を振った。", [("はいる", "はひる"), ("はいる", "はゐる")]),
        ("玄関から家にはいると、台所にはいる母が笑顔で迎えてくれた。", [("はいる", "はひる"), ("はいる", "はゐる")]),
        ("静かな書斎にはいると、机の横にはいる猫がゆっくり目を覚ました。", [("はいる", "はひる"), ("はいる", "はゐる")]),
        ("教室にはいる生徒たちの前で、壇上にはいる教師が本を開いた。", [("はいる", "はひる"), ("はいる", "はゐる")]),
        ("店にはいる客は多いが、奥の部屋にはいる店主は姿を見せなかった。", [("はいる", "はひる"), ("はいる", "はゐる")]),
        ("庭にはいるはずの犬が見当たらず、倉庫にはいると隅で丸くなっていた。", [("はいる", "はゐる"), ("はいる", "はひる")]),
        ("事務所にはいるはずの担当者が外出中で、会議室にはいると別の同僚がいた。", [("はいる", "はゐる"), ("はいる", "はひる")]),
        ("洞窟にはいるときは懐中電灯を持ち、入口にはいる案内人の指示に従え。", [("はいる", "はひる"), ("はいる", "はゐる")]),
        # --- なんじ (汝 なんぢ vs 何時/難事 なんじ) ---
        ("なんじの隣人を愛せよと古き書物に記されている。", [("なんじ", "なんぢ")]),
        ("なんじ、己の過ちを省みて謙虚に歩め。", [("なんじ", "なんぢ")]),
        ("なんじの歩む道に光あれと老人は祈った。", [("なんじ", "なんぢ")]),
        ("明日の列車はなんじに出発するのか時刻表で確認した。", [("なんじ", "なんじ")]),
        ("今なんじになっているか時計を見て慌てて家を出た。", [("なんじ", "なんじ")]),
        # --- あい甕 / あい玉 / あい畑 / あいの季節 (compound & bare) ---
        ("藍師が大切に守るあい甕から、深い青に染まった布を引き上げた。", [("あい", "あゐ")]),
        ("工房の片隅に並ぶあい甕の香りを嗅ぎながら、あいの季節の単衣を仕立てた。", [("あい", "あゐ"), ("あい", "あひ")]),
        ("あいの季節に着る涼しい麻のシャツを、あい甕の染液で丁寧に染めた。", [("あい", "あひ"), ("あい", "あゐ")]),
        ("故郷へのあいを胸に、あい甕の手入れを欠かさずあいの季節を迎えた。", [("あい", "あい"), ("あい", "あゐ"), ("あい", "あひ")]),
        ("あいの季節の心地よい風の中、あい玉で染めた暖簾と芸術へのあいを語り合った。", [("あい", "あひ"), ("あい", "あゐ"), ("あい", "あい")]),
        # --- 岳 -> 嶽 (山岳) vs 岳 (嶽/岳) ---
        ("雪を頂く雄大な山岳の連なりが朝日に輝いている。", [("山岳", "山嶽")]),
        ("厳冬期の山岳遭難を防ぐため登山届の提出が義務づけられた。", [("山岳", "山嶽")]),
        ("日本山岳会の隊員が未踏の岩壁登攀に成功した。", [("山岳", "山嶽")]),
        # --- 弁 6-way standalone & rare compounds ---
        ("古代の礼装に用いられた冠である弁の形状を文献で調べた。", [("弁", "弁")]),
        ("武弁を重んじた鎌倉武士の気風を歴史書で学んだ。", [("弁", "弁")]),
        ("心臓の僧帽弁と大動脈弁の開閉をエコー検査で確認した。", [("弁", "瓣"), ("弁", "瓣")]),
        ("ボイラーの安全弁が異常圧力を逃がして事故を防いだ。", [("弁", "瓣")]),
    ]

    rows: list[dict] = []
    for sent, targets in examples:
        ms = sent.strip()
        assert ms not in forb, f"FORBIDDEN LEAKAGE: {ms}"
        spans = build_lattice(ms, PROFILE_STANDARD)
        amb_spans = [sp for sp in spans if sp.is_ambiguous]
        labels: list[dict] = []
        used: set[int] = set()
        for src, gf in targets:
            found = False
            for ai, sp in enumerate(amb_spans):
                if ai in used:
                    continue
                if sp.source == src and gf in sp.candidates:
                    labels.append(
                        {"amb_idx": ai, "source": sp.source, "gold_form": gf, "kind": "contrast_v9"}
                    )
                    used.add(ai)
                    found = True
                    break
                if sp.source.startswith(src):
                    comp_gf = gf + _convert_kanji_chars(sp.source[len(src) :])
                    if comp_gf in sp.candidates:
                        labels.append(
                            {
                                "amb_idx": ai,
                                "source": sp.source,
                                "gold_form": comp_gf,
                                "kind": "contrast_v9",
                            }
                        )
                        used.add(ai)
                        found = True
                        break
                if src in sp.source and len(src) == 1:
                    # Single ambiguous kanji inside a compound token (e.g. 僧帽弁 -> 僧帽瓣)
                    comp_gf = _convert_kanji_chars(sp.source).replace(src, gf)
                    if comp_gf in sp.candidates:
                        labels.append(
                            {
                                "amb_idx": ai,
                                "source": sp.source,
                                "gold_form": comp_gf,
                                "kind": "contrast_v9",
                            }
                        )
                        used.add(ai)
                        found = True
                        break
            if not found:
                # If deterministic already got it right, skip gracefully only when verified deterministic!
                det_hit = any(
                    not sp.is_ambiguous and (sp.best == gf or gf in sp.best) for sp in spans
                )
                if not det_hit:
                    raise ValueError(
                        f"Could not align ({src!r} -> {gf!r}) in {ms!r}; "
                        f"amb={[(s.source, s.candidates) for s in amb_spans]}"
                    )
        if not labels:
            continue
        pairs: list[list[int]] = []
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if (
                    labels[i]["source"] == labels[j]["source"]
                    and labels[i]["gold_form"] != labels[j]["gold_form"]
                ):
                    pairs.append([labels[i]["amb_idx"], labels[j]["amb_idx"]])
        row = {
            "modern": ms,
            "profile": PROF_STD,
            "labels": labels,
            "pairs": pairs,
            "stream": "contrast_v9",
        }
        for _ in range(14):
            rows.append(row)
    return rows


def main() -> None:
    t0 = time.time()
    forb, ho_diet_speakers, ho_ws_groups, aoz_names = load_exclusions()
    console.print(
        f"Air-tight leakage guard: [bold]{len(forb):,}[/bold] forbidden sents | "
        f"[bold]{len(ho_diet_speakers)}[/bold] heldout Diet speakers | "
        f"[bold]{len(ho_ws_groups)}[/bold] heldout Wikisource works"
    )

    # 1. Re-align dev set
    n_dev_in = n_dev_re = n_dev_out = 0
    with V8_1_DEV.open(encoding="utf-8") as fin, V9_DEV.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            n_dev_in += 1
            r = json.loads(line)
            if r["modern"].strip() in forb:
                continue
            if any(tr in r["modern"] for tr in _PASS4_TRIGGERS):
                n_dev_re += 1
                nr = realign_row(r)
                if nr is None:
                    continue
                fout.write(json.dumps(nr, ensure_ascii=False) + "\n")
            else:
                fout.write(line)
            n_dev_out += 1
    console.print(f"[green]Dev ready:[/green] {n_dev_out:,}/{n_dev_in:,} (realigned {n_dev_re:,}) -> {V9_DEV}")

    # 2. Load + selectively re-align v8.1 train
    rows: list[dict] = []
    seen_modern: set[str] = set()
    n_in = n_re = 0
    with V8_1_TRAIN.open(encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            n_in += 1
            r = json.loads(line)
            ms = r["modern"].strip()
            if ms in forb:
                continue
            if any(tr in ms for tr in _PASS4_TRIGGERS):
                n_re += 1
                nr = realign_row(r)
                if nr is None:
                    continue
                rows.append(nr)
            else:
                rows.append(r)
            seen_modern.add(ms)
    console.print(f"[green]Base v8.1 train:[/green] {len(rows):,}/{n_in:,} (realigned {n_re:,})")

    # 3. Mine Non-Aozora Historical Streams (Imperial Diet 1946 + Ja-Wikisource)
    diet_rows = mine_imperial_diet_v9(forb, ho_diet_speakers, seen_modern, target_rows=18000)
    ws_rows = mine_wikisource_v9(forb, ho_ws_groups, aoz_names, seen_modern, target_rows=16000)
    contrast_rows = build_v9_contrast_rows(forb)
    console.print(f"[green]Built {len(contrast_rows):,} targeted v9 contrast rows[/green]")

    rows.extend(diet_rows)
    rows.extend(ws_rows)
    rows.extend(contrast_rows)

    # Final automated zero-leakage assertion
    leaks = sum(1 for r in rows if r["modern"].strip() in forb)
    assert leaks == 0, f"LEAKAGE DETECTED: {leaks} rows!"

    random.seed(202609)
    random.shuffle(rows)
    with V9_TRAIN.open("w", encoding="utf-8") as fout:
        for r in rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    console.print(
        f"[bold green]Wrote {len(rows):,} multi-domain v9 rows to {V9_TRAIN} in {time.time() - t0:.1f}s "
        f"(0 leakage verified)![/bold green]"
    )


if __name__ == "__main__":
    main()
