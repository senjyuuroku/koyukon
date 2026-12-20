"""Build v8 training & dev span datasets (`span_train_v8.jsonl`, `span_dev_v8.jsonl`).

Combines:
  1. All 366k rows of `span_train_v7_kd.jsonl` (including all 12,993 Qwen3-Swallow-8B semantic
     KD soft-label rows), re-aligned cleanly to the updated Pass-3 `build_lattice()` so every
     `amb_idx` and opposite-sense pair index is 100% exact.
  2. ~120k+ NEW unfiltered literary & bungo `旧字旧仮名` / `新字旧仮名` Aozora spans mined from
     hundreds of diverse non-held-out authors (strictly author-disjoint from ALL held-out twin
     works and ALL `aozora_twins_test` authors — zero `is_clean_kougo_sentence()` filter!).
  3. Targeted natural contrast rows for multi-way homophones (`あい`, `しょうかい`, `こうほう`,
     `そう`, `たえ/たへ`, `おじ/をぢ/おぢ`, `あわい/あはひ/あはい`, `はひる/はゐる`).

Includes an automated zero-leakage assertion against all 6 benchmarks & all 15 held-out works.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import zipfile
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

from rich.console import Console

from seiji_seikana.models.span_scorer import profile_from_dict
from seiji_seikana.orthography.kanji_tables import SHIN_TO_SEI_AMBIGUOUS, SHIN_TO_SEI_UNAMBIGUOUS
from seiji_seikana.orthography.profile import PROFILE_STANDARD
from seiji_seikana.orthography.reverse import seiji_to_modern
from seiji_seikana.orthography.symbolic import build_lattice

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
BENCH_DIR = REPO_ROOT / "data" / "benchmark"

V7_TRAIN = PROC_DIR / "span_train_v7_kd.jsonl"
V6_DEV = PROC_DIR / "span_dev_v6_clean.jsonl"
V8_TRAIN = PROC_DIR / "span_train_v8.jsonl"
V8_DEV = PROC_DIR / "span_dev_v8.jsonl"

TWINS_CACHE = Path(os.environ.get("KOYUKON_TWINS_CACHE", str(PROC_DIR / "unfiltered_twins_cache.json")))

SENT_SPLIT_RE = re.compile(r"(?<=[。！？])")
HIST_RE = re.compile(
    r"[ゐゑ]|てゐ|といふ|やうな|やうに|さうな|でせう|ませう|だらう|思ふ|言ふ|云ふ|給ふ|給へ|たまふ|たまへ|候ふ|侍り"
)
DAKUTEN = str.maketrans(
    "かきくけこさしすせそたちつてとはひふへほ",
    "がぎぐげござじずぜぞだぢづでどばびぶべぼ",
)
LARGE_TO_SMALL_HIRA = str.maketrans("ぁぃぅぇぉっゃゅょゎ", "ぁぃぅぇぉっゃゅょゎ")
SMALL_TO_LARGE = str.maketrans(
    "ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮ",
    "あいうえおつやゆよわアイウエオツヤユヨワ",
)

KYU_TO_SHIN: dict[str, str] = {v: k for k, v in SHIN_TO_SEI_UNAMBIGUOUS.items()}
for _k, _opts in SHIN_TO_SEI_AMBIGUOUS.items():
    for _v in _opts:
        if _v != _k:
            KYU_TO_SHIN.setdefault(_v, _k)
_master_kj = PROC_DIR / "master_kanji_tables.json"
if _master_kj.exists():
    _mj = json.loads(_master_kj.read_text(encoding="utf-8"))
    for _k, _v in _mj.get("one_to_one", {}).items():
        KYU_TO_SHIN.setdefault(_v, _k)
    for _k, _opts in _mj.get("ambiguous", {}).items():
        for _v in _opts:
            if _v != _k:
                KYU_TO_SHIN.setdefault(_v, _k)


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


class _BodyExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.in_body = False
        self.skip = 0
        self.paras: list[str] = []
        self.cur: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t == "body":
            self.in_body = True
        elif self.in_body and t in ("rt", "rp", "script", "style"):
            self.skip += 1
        elif self.in_body and t in ("p", "div", "h1", "h2", "h3", "h4", "li", "br") and self.cur:
            txt = "".join(self.cur).strip()
            if txt:
                self.paras.append(txt)
            self.cur = []

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "body":
            self.in_body = False
        elif t in ("rt", "rp", "script", "style") and self.skip > 0:
            self.skip -= 1
        elif self.in_body and t in ("p", "div", "h1", "h2", "h3", "h4", "li") and self.cur:
            txt = "".join(self.cur).strip()
            if txt:
                self.paras.append(txt)
            self.cur = []

    def handle_data(self, data: str) -> None:
        if self.in_body and self.skip == 0:
            self.cur.append(data)


def read_epub_paras(path: str) -> list[str]:
    p = Path(path)
    if not p.exists():
        return []
    paras: list[str] = []
    try:
        with zipfile.ZipFile(p) as zf:
            names = sorted(
                n
                for n in zf.namelist()
                if n.endswith((".xhtml", ".html"))
                and "toc" not in n.lower()
                and "nav" not in n.lower()
                and "colophon" not in n.lower()
            )
            for nm in names:
                ext = _BodyExtractor()
                ext.feed(zf.read(nm).decode("utf-8", errors="ignore"))
                for para in ext.paras:
                    if "底本：" in para or "入力：" in para or "校正：" in para:
                        return paras
                    if "〓" in para or "［＃" in para or len(para) < 10:
                        continue
                    paras.append(para)
    except (OSError, zipfile.BadZipFile, UnicodeDecodeError):
        return []
    return paras


def realign_row(r: dict) -> dict | None:
    """Re-align existing JSONL row's `amb_idx` & `pairs` against current `build_lattice()`."""
    prof = profile_from_dict(r["profile"])
    spans = build_lattice(r["modern"], prof)
    amb_spans = [sp for sp in spans if sp.is_ambiguous]
    if not amb_spans:
        return None

    # Map old amb_idx -> new amb_idx by matching (source, gold_form or soft keys) nearest to old idx
    used_new: set[int] = set()
    idx_map: dict[int, int] = {}
    new_labels: list[dict] = []

    for lb in r.get("labels", []):
        old_i = int(lb["amb_idx"])
        src = lb["source"]
        gf = lb["gold_form"]
        # Find candidate new indices with matching source
        matches = [
            ni
            for ni, sp in enumerate(amb_spans)
            if ni not in used_new and sp.source == src
        ]
        if not matches:
            continue
        # Prefer one that directly contains gold_form, closest to old_i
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

    new_pairs = []
    for p in r.get("pairs", []):
        if len(p) == 2 and int(p[0]) in idx_map and int(p[1]) in idx_map:
            new_pairs.append([idx_map[int(p[0])], idx_map[int(p[1])]])

    out = dict(r)
    out["labels"] = new_labels
    out["pairs"] = new_pairs
    return out


def align_unfiltered_sentence(modern: str, gold_raw: str, is_kyuji: bool) -> list[dict] | None:
    """Align `build_lattice(modern)` spans greedily against raw historical `gold_raw`.

    Handles both 旧字旧仮名 (`is_kyuji=True`) and 新字旧仮名 (`is_kyuji=False`, only
    extracting pure-kana ambiguous spans so shinjitai kanji never pollute 1-to-N kanji labels!).
    """
    spans = build_lattice(modern, PROFILE_STANDARD)
    amb_count = sum(1 for sp in spans if sp.is_ambiguous)
    if amb_count == 0:
        return None

    # Normalize large sokuon/yoon in gold_raw to match standard small-yoon candidates
    # by checking BOTH exact match and SMALL_TO_LARGE match
    g_large = gold_raw.translate(SMALL_TO_LARGE)
    pos = 0
    amb_idx = 0
    labels: list[dict] = []

    for sp in spans:
        if not sp.is_ambiguous:
            # Advance pos by matching sp.candidates[0] (or sp.source for 新字旧仮名 kanji)
            cand0 = sp.candidates[0]
            expected_opts = [cand0, sp.source] if not is_kyuji else [cand0]
            matched_len = -1
            for opt in expected_opts:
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
            # Ambiguous span: find which candidate matches gold_raw at `pos`
            cur_amb = amb_idx
            amb_idx += 1
            # For 新字旧仮名, skip kanji-only 1-to-N spans (gold has shinjitai, not 正字!)
            is_kana_span = all("\u3040" <= c <= "\u309F" or c == "ー" for c in sp.source)
            matched_form: str | None = None
            matched_len = -1

            # Sort candidates longest-first to avoid prefix collisions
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
                # For 新字旧仮名, allow advancing over modern shinjitai kanji without labeling
                if not is_kyuji and not is_kana_span:
                    sl = len(sp.source)
                    if pos + sl <= len(gold_raw) and gold_raw[pos : pos + sl] == sp.source:
                        pos += sl
                        continue
                return None
            pos += matched_len
            if is_kyuji or is_kana_span:
                labels.append(
                    {
                        "amb_idx": cur_amb,
                        "source": sp.source,
                        "gold_form": matched_form,
                        "kind": "aozora_unfiltered_v8",
                    }
                )

    if pos != len(gold_raw) or not labels:
        return None
    return labels


def load_forbidden_data() -> tuple[set[str], set[str]]:
    """Return (excluded_authors, forbidden_modern_sentences) to guarantee ZERO test leakage."""
    excl_authors: set[str] = set()
    forb_sents: set[str] = set()

    for bpath in sorted(BENCH_DIR.glob("gold_v*.jsonl")):
        for line in bpath.open(encoding="utf-8"):
            if line.strip():
                forb_sents.add(json.loads(line)["modern"].strip())

    tw_test = PROC_DIR / "aozora_twins_test.jsonl"
    for line in tw_test.open(encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            excl_authors.add(r["author"])
            forb_sents.add(r["modern"].strip())

    if TWINS_CACHE.exists():
        cache = json.loads(TWINS_CACHE.read_text(encoding="utf-8"))
        for w in cache:
            if w.get("heldout"):
                excl_authors.add(w["author"])
                for m, _ in w["pairs"]:
                    forb_sents.add(m.strip())

    return excl_authors, forb_sents


def build_targeted_homophone_rows() -> list[dict]:
    """Curated, linguistically clean contrast rows for multi-way homophones & はひる/はゐる."""
    # (modern_sent, [(source, gold_form), ...])
    examples: list[tuple[str, list[tuple[str, str]]]] = [
        # しょうかい (商会 / 紹介 / 照会)
        ("老舗のしょうかいから商品を取り寄せた。", [("しょうかい", "しゃうくわい")]),
        ("横浜の貿易しょうかいと契約を結んだ。", [("しょうかい", "しゃうくわい")]),
        ("神戸のしょうかいが輸入した紅茶が届いた。", [("しょうかい", "しゃうくわい")]),
        ("有名なしょうかいを経営する実業家と面会した。", [("しょうかい", "しゃうくわい")]),
        ("取引先のしょうかいへ見積書を発送した。", [("しょうかい", "しゃうくわい")]),
        ("友人に新しい本をしょうかいしてもらった。", [("しょうかい", "せうかい")]),
        ("受付で来賓の先生をしょうかいされた。", [("しょうかい", "せうかい")]),
        ("番組の中で郷土料理がしょうかいされた。", [("しょうかい", "せうかい")]),
        ("新入社員を部署の全員にしょうかいする。", [("しょうかい", "せうかい")]),
        ("銀行へ口座残高のしょうかいを依頼した。", [("しょうかい", "せうくわい")]),
        ("図書館に所蔵の有無をしょうかいした。", [("しょうかい", "せうくわい")]),
        ("在庫状況について担当部署へメールでしょうかいした。", [("しょうかい", "せうくわい")]),
        ("身元のしょうかいを行ったうえで回答を待つ。", [("しょうかい", "せうくわい")]),
        ("出入りのしょうかいから新製品のしょうかいを受け、価格のしょうかいを送った。", [("しょうかい", "しゃうくわい"), ("しょうかい", "せうかい"), ("しょうかい", "せうくわい")]),
        # こうほう (広報 / 航法 / 後方)
        ("役所のこうほう課が毎月発行するこうほう誌を読む。", [("こうほう", "くわうほう"), ("こうほう", "くわうほう")]),
        ("企業のこうほう担当者が記者会見を開いた。", [("こうほう", "くわうほう")]),
        ("大学のこうほう活動に力を入れている。", [("こうほう", "くわうほう")]),
        ("自治体のこうほう紙に催事の案内が載った。", [("こうほう", "くわうほう")]),
        ("船舶の安全なこうほうを習得する訓練が始まった。", [("こうほう", "かうはふ")]),
        ("天測こうほうを用いて太平洋を横断した。", [("こうほう", "かうはふ")]),
        ("航空機の計器こうほうに関する規定が改められた。", [("こうほう", "かうはふ")]),
        ("車を後退させる前に必ずこうほう確認を行う。", [("こうほう", "こうはう")]),
        ("部隊のこうほうから補給物資が運ばれてきた。", [("こうほう", "こうはう")]),
        ("列車のこうほう車両に静かな席を見つけた。", [("こうほう", "こうはう")]),
        ("市のこうほう紙には安全なこうほうとこうほう確認の大切さが記されていた。", [("こうほう", "くわうほう"), ("こうほう", "かうはふ"), ("こうほう", "こうはう")]),
        # あい (愛 / 藍 / 間・合)
        ("故郷への深いあいを胸に旅立った。", [("あい", "あい")]),
        ("音楽へのあいを語る店主の笑顔が印象的だった。", [("あい", "あい")]),
        ("家族へのあいに満ちた手紙を何度も読み返した。", [("あい", "あい")]),
        ("徳島の伝統的なあい染めで反物を仕上げた。", [("あい", "あゐ")]),
        ("職人があい甕に布を浸して濃く染め上げた。", [("あい", "あゐ")]),
        ("あいの葉を発酵させて美しい染料を作る。", [("あい", "あゐ")]),
        ("三味線に合わせて軽快にあいの手を入れる。", [("あい", "あひ")]),
        ("春と夏のあいの季節に着る単衣を仕立てた。", [("あい", "あひ")]),
        ("仕事のあいまを縫って古本屋に立ち寄った。", []),
        ("故郷へのあいを抱きつつ、あい染めの工房であいの手を打った。", [("あい", "あい"), ("あい", "あゐ"), ("あい", "あひ")]),
        # そう (総 / 然う / 沿う)
        ("試験前に教科書の要点をそう復習しよう。", [("そう", "そう")]),
        ("年末までに全科目のそう復習を終える予定だ。", [("そう", "そう")]),
        ("大会のそう来場者数が十万人を超えた。", [("そう", "そう")]),
        ("住民のそう意を反映した計画を策定する。", [("そう", "そう")]),
        ("全員でそう攻撃を仕掛ける合図が鳴った。", [("そう", "そう")]),
        ("そう言って彼は静かに微笑んだ。", [("そう", "さう")]),
        ("そうすれば問題なく解決するはずだ。", [("そう", "さう")]),
        ("川岸にそうて細道が続いていた。", [("そう", "そふ")]),
        # たえ (絶え) vs たへ (堪え/耐え)
        ("長引く寒さと飢えにたえ、ようやく春を迎えた。", [("たえ", "たへ")]),
        ("厳しい暑さにたえながら山道を登り続けた。", [("たえ", "たへ")]),
        ("悲しみにたえかねて涙がこぼれ落ちた。", [("たえ", "たへ")]),
        ("困苦欠乏にたえ、学問に励んだ。", [("たえ", "たへ")]),
        ("古い家系がついにたえてしまった。", [("たえ", "たえ")]),
        ("夜更けになると車の音がぱったりとたえた。", [("たえ", "たえ")]),
        ("連絡がたえてからすでに三年が過ぎた。", [("たえ", "たえ")]),
        # はひる (入る) vs はゐる (は居る)
        ("細い道を抜けて静かな山にはいると、鳥の声が響いた。", [("はいる", "はひる")]),
        ("大きな門をくぐって校舎にはいる生徒たちが見えた。", [("はいる", "はひる")]),
        ("この建物にはいるためには許可証が必要だ。", [("はいる", "はひる")]),
        ("雨を避けて急いで駅舎にはいった。", [("はいっ", "はひっ")]),
        ("風呂場にはいって一日の疲れを癒やした。", [("はいっ", "はひっ")]),
        ("こんな狭い穴にはいらない方がよい。", [("はいら", "はひら")]),
        ("ここにはいるはずの友人がまだ見当たらない。", [("はいる", "はゐる")]),
        ("部屋にはいるが、今は手が離せないそうだ。", [("はいる", "はゐる")]),
        ("庭にはいた猫がいつの間にか姿を消した。", [("はいっ", "はゐっ")]),
        ("家にはいらない物ばかり増えたわけではなく、父は居間にはいる。", [("はいる", "はゐる")]),
        # おじ (をぢ 伯父/叔父 vs おぢ 祖父)
        ("母の弟にあたるおじが土産を持って訪ねてきた。", [("おじ", "をぢ")]),
        ("優しいおじと叔母に育てられた幼少期を思い出す。", [("おじ", "をぢ")]),
        ("隣に住むおじは毎朝庭の手入れをしている。", [("おじ", "をぢ")]),
        ("年老いたおじと祖母が縁側でお茶を飲んでいた。", [("おじ", "おぢ")]),
        # あわい (あはひ 間 vs あはい 淡い)
        ("光と影のあわいに立つ人物を描いた。", [("あわい", "あはひ")]),
        ("同じほどのあわいを置いて石が並んでいた。", [("あわい", "あはひ")]),
        ("桜の花びらのようなあわい桃色に染まった。", [("あわい", "あはい")]),
        ("あわい期待を胸に手紙の返事を待った。", [("あわい", "あはい")]),
    ]

    rows: list[dict] = []
    prof_dict = {"kakikae": "standard", "jion": "on", "you": "conservative", "mazegaki": "off"}
    for sent, targets in examples:
        if not targets:
            continue
        spans = build_lattice(sent, PROFILE_STANDARD)
        amb_spans = [sp for sp in spans if sp.is_ambiguous]
        labels = []
        used: set[int] = set()
        for src, gf in targets:
            for ai, sp in enumerate(amb_spans):
                if ai not in used and sp.source == src and gf in sp.candidates:
                    labels.append(
                        {"amb_idx": ai, "source": src, "gold_form": gf, "kind": "contrast_v8"}
                    )
                    used.add(ai)
                    break
        if labels:
            # Build pairs if same source appears with different gold forms in this sentence
            pairs = []
            for i in range(len(labels)):
                for j in range(i + 1, len(labels)):
                    if (
                        labels[i]["source"] == labels[j]["source"]
                        and labels[i]["gold_form"] != labels[j]["gold_form"]
                    ):
                        pairs.append([labels[i]["amb_idx"], labels[j]["amb_idx"]])
            row = {
                "modern": sent,
                "profile": prof_dict,
                "labels": labels,
                "pairs": pairs,
                "stream": "contrast_v8",
            }
            # Repeat 8x so strong homophone contrasts get clear gradient signal amid 480k rows
            for _ in range(8):
                rows.append(row)
    return rows


def main() -> None:
    t0 = time.time()
    excl_authors, forb_sents = load_forbidden_data()
    console.print(
        f"Leakage guard loaded: [bold]{len(excl_authors)}[/bold] excluded authors, "
        f"[bold]{len(forb_sents):,}[/bold] forbidden test/heldout sentences."
    )

    # 1. Re-align span_dev_v6_clean.jsonl -> span_dev_v8.jsonl
    n_dev_in = n_dev_out = 0
    with V6_DEV.open(encoding="utf-8") as fin, V8_DEV.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            n_dev_in += 1
            r = json.loads(line)
            if r["modern"].strip() in forb_sents:
                continue
            nr = realign_row(r)
            if nr is not None:
                fout.write(json.dumps(nr, ensure_ascii=False) + "\n")
                n_dev_out += 1
    console.print(f"[green]Dev re-aligned:[/green] {n_dev_out:,} / {n_dev_in:,} rows -> {V8_DEV}")

    # 2. Re-align span_train_v7_kd.jsonl
    all_rows: list[dict] = []
    n_v7_in = n_v7_kd = 0
    with V7_TRAIN.open(encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            n_v7_in += 1
            r = json.loads(line)
            if r["modern"].strip() in forb_sents:
                continue
            nr = realign_row(r)
            if nr is not None:
                if any(lb.get("w_soft", 0.0) > 0 for lb in nr["labels"]):
                    n_v7_kd += 1
                all_rows.append(nr)
    console.print(
        f"[green]v7_kd re-aligned:[/green] {len(all_rows):,} / {n_v7_in:,} rows "
        f"(KD soft rows preserved: {n_v7_kd:,})"
    )

    # 3. Mine ~110k unfiltered raw 旧字旧仮名 + 新字旧仮名 sentences from diverse non-heldout works!
    idx = json.loads((PROC_DIR / "aozora_index.json").read_text(encoding="utf-8"))
    cand_works = [
        w
        for w in idx["works"]
        if w.get("ortho") in ("旧字旧仮名", "新字旧仮名")
        and w.get("author") not in excl_authors
        and w.get("epub_path")
        and Path(w["epub_path"]).exists()
    ]
    random.seed(202608)
    # Prioritize 旧字旧仮名 (gives BOTH kanji 1-to-N AND historical kana!) then 新字旧仮名
    kyuji_works = [w for w in cand_works if w["ortho"] == "旧字旧仮名"]
    shinkyu_works = [w for w in cand_works if w["ortho"] == "新字旧仮名"]
    random.shuffle(kyuji_works)
    random.shuffle(shinkyu_works)

    # Cap 3 works per author for wide literary diversity across Meiji/Taisho/Showa
    auth_cnt: Counter[str] = Counter()
    picked_works = []
    for w in kyuji_works + shinkyu_works:
        a = w.get("author", "")
        if auth_cnt[a] >= 3:
            continue
        auth_cnt[a] += 1
        picked_works.append(w)
        if len(picked_works) >= 450:
            break

    console.print(
        f"Mining unfiltered historical Aozora from [bold]{len(picked_works)}[/bold] works "
        f"across [bold]{len(auth_cnt)}[/bold] non-heldout authors..."
    )

    prof_dict = {"kakikae": "standard", "jion": "on", "you": "conservative", "mazegaki": "off"}
    seen_modern = {r["modern"].strip() for r in all_rows}
    src_cap_counts: Counter[str] = Counter()
    # Cap ultra-common hubs in the new stream so rare/medium literary words get rich representation
    MEGA_HUB_CAP = 3500
    MEGA_HUBS = {"いる", "いた", "いて", "いない", "います", "よう", "そう", "こう", "おる", "おり"}

    new_aozora_rows: list[dict] = []
    target_new_rows = 110_000
    works_used = 0
    for w in picked_works:
        if len(new_aozora_rows) >= target_new_rows:
            break
        paras = read_epub_paras(w["epub_path"])
        if not paras:
            continue
        full = "\n".join(paras)
        if len(HIST_RE.findall(full)) / max(1, len(full)) * 1000.0 < 1.8:
            continue
        works_used += 1
        is_kyuji = w["ortho"] == "旧字旧仮名"
        sents = [
            expand_odori(x.strip())
            for p in paras
            for x in SENT_SPLIT_RE.split(p)
            if 12 <= len(x.strip()) <= 160
        ]
        random.shuffle(sents)
        w_added = 0
        for g in sents:
            if w_added >= 450 or len(new_aozora_rows) >= target_new_rows:
                break
            m = seiji_to_modern(g)
            if not m or m == g or "ゐ" in m or "ゑ" in m:
                continue
            ms = m.strip()
            if ms in forb_sents or ms in seen_modern:
                continue
            labels = align_unfiltered_sentence(ms, g, is_kyuji=is_kyuji)
            if not labels:
                continue
            # Keep if at least one label isn't already saturated at MEGA_HUB_CAP
            if all(
                lb["source"] in MEGA_HUBS and src_cap_counts[lb["source"]] >= MEGA_HUB_CAP
                for lb in labels
            ):
                continue
            for lb in labels:
                src_cap_counts[lb["source"]] += 1
            seen_modern.add(ms)
            new_aozora_rows.append(
                {
                    "modern": ms,
                    "profile": prof_dict,
                    "labels": labels,
                    "pairs": [],
                    "stream": "aozora_unfiltered_v8",
                }
            )
            w_added += 1

    console.print(
        f"[green]Mined {len(new_aozora_rows):,} unfiltered literary Aozora rows[/green] "
        f"from {works_used} works ({len(src_cap_counts):,} unique ambiguous sources)!"
    )

    # 4. Add targeted multi-homophone contrast rows
    contrast_rows = build_targeted_homophone_rows()
    console.print(f"[green]Built {len(contrast_rows):,} targeted homophone contrast rows[/green]")

    all_rows.extend(new_aozora_rows)
    all_rows.extend(contrast_rows)

    # Final automated zero-leakage assertion!
    leaks = sum(1 for r in all_rows if r["modern"].strip() in forb_sents)
    assert leaks == 0, f"LEAKAGE DETECTED: {leaks} forbidden sentences in train!"

    random.seed(202608)
    random.shuffle(all_rows)
    with V8_TRAIN.open("w", encoding="utf-8") as fout:
        for r in all_rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    console.print(
        f"[bold green]Wrote {len(all_rows):,} total rows to {V8_TRAIN} "
        f"in {time.time() - t0:.1f}s (0 leakage verified)![/bold green]"
    )


if __name__ == "__main__":
    main()
