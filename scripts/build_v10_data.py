"""Build v10 multi-domain training & dev span datasets (`span_train_v10.jsonl`, `span_dev_v10.jsonl`).

Extends `span_train_v9.jsonl` with:
  1. Selective re-alignment to final v9 symbolic updates (`壁ぎわ/すじ/づたい/...`, `とおか`, `山岳/五岳`).
  2. `imperial_diet_v10`: Deeper pagination (`startRecord=81..180`) of 1946 90th Imperial Diet
     speeches across 16 policy topics, strictly speaker-disjoint from `BEYOND_HELDOUT`.
  3. `aozora_unfiltered_v10`: ~25k fresh literary & bungo Aozora spans mined from 300+ additional
     non-heldout works (strictly author-disjoint from `aozora_twins_test` & 15 heldout works),
     focusing on non-saturated medium/rare homographs & classical verbs.
  4. `contrast_v10`: Zero-leakage same-sentence contrast pairs for 3-way `そう (さう/そふ/そう)`,
     same-sentence `おじ (をぢ 叔父 vs おぢ 祖父)`, and `くらい (くらゐ 程度 vs くらい 暗い)`.

Enforces automated zero-leakage assertions against `gold_v1..v6_extreme`, `aozora_twins_test`,
15 heldout Aozora works, and `BEYOND_DEV` + `BEYOND_HELDOUT`.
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

from build_v8_data import read_epub_paras
from build_v9_data import (
    CACHE_DIR,
    HIST_MARKER_RE,
    PROF_STD,
    SENT_SPLIT_RE,
    SMALL_TO_LARGE,
    WHITESPACE_RE,
    align_historical_sentence,
    clean_modern,
    expand_odori,
    is_clean_hist_sentence,
    load_exclusions,
    realign_row,
)
from rich.console import Console

from seiji_seikana.orthography.profile import PROFILE_STANDARD
from seiji_seikana.orthography.reverse import seiji_to_modern
from seiji_seikana.orthography.symbolic import build_lattice

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
TWINS_CACHE = Path(
    os.environ.get("KOYUKON_TWINS_CACHE", str(PROC_DIR / "unfiltered_twins_cache.json"))
)

V9_TRAIN = PROC_DIR / "span_train_v9.jsonl"
V9_DEV = PROC_DIR / "span_dev_v9.jsonl"
V10_TRAIN = PROC_DIR / "span_train_v10.jsonl"
V10_DEV = PROC_DIR / "span_dev_v10.jsonl"

_V10_TRIGGERS = ("ぎわ", "すじ", "づたい", "づかい", "ずまい", "がわり", "とおか", "山岳", "五岳")


def mine_imperial_diet_v10(
    forb: set[str],
    ho_speakers: set[str],
    seen_modern: set[str],
    target_rows: int = 8000,
) -> list[dict]:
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
        cache_f = CACHE_DIR / f"diet90_train_p2_{slug}.json"
        if cache_f.exists():
            recs = json.loads(cache_f.read_text(encoding="utf-8"))
        else:
            u = "https://teikokugikai-i.ndl.go.jp/api/emp/speech?" + urllib.parse.urlencode(
                {
                    "any": f"{kw} 思ひます",
                    "startRecord": 81,
                    "maximumRecords": 90,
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
                console.print(f"[yellow]Diet90 p2 warn ({kw}): {exc}[/yellow]")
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
                labels = align_historical_sentence(ms, g, kind="imperial_diet_v10")
                if not labels:
                    continue
                if all(lb["source"] in MEGA_HUBS and hub_cnt[lb["source"]] >= 600 for lb in labels):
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
                        "stream": "imperial_diet_v10",
                    }
                )

    console.print(
        f"[green]Mined {len(rows):,} Imperial Diet p2 train rows[/green] "
        f"across {len(speakers_used)} speakers (0 heldout overlap)!"
    )
    return rows


def mine_aozora_unfiltered_v10(
    forb: set[str],
    seen_modern: set[str],
    target_rows: int = 24000,
) -> list[dict]:
    """Mine fresh unfiltered literary/bungo Aozora spans focusing on non-mega-hub ambiguous words."""
    excl_authors: set[str] = set()
    tw_test = PROC_DIR / "aozora_twins_test.jsonl"
    for line in tw_test.open(encoding="utf-8"):
        if line.strip():
            excl_authors.add(json.loads(line)["author"])
    if TWINS_CACHE.exists():
        for w in json.loads(TWINS_CACHE.read_text(encoding="utf-8")):
            if w.get("heldout"):
                excl_authors.add(w["author"])

    idx = json.loads((PROC_DIR / "aozora_index.json").read_text(encoding="utf-8"))
    cand_works = [
        w
        for w in idx["works"]
        if w.get("ortho") in ("旧字旧仮名", "新字旧仮名")
        and w.get("author") not in excl_authors
        and w.get("epub_path")
        and Path(w["epub_path"]).exists()
    ]
    random.seed(202610)
    random.shuffle(cand_works)

    MEGA_HUBS = {"いる", "いた", "いて", "いない", "います", "よう", "そう", "こう", "おる", "おり", "い"}
    hub_cnt: Counter[str] = Counter()
    auth_cnt: Counter[str] = Counter()
    rows: list[dict] = []
    works_used = 0

    for w in cand_works:
        if len(rows) >= target_rows:
            break
        a = w.get("author", "")
        if auth_cnt[a] >= 4:
            continue
        paras = read_epub_paras(w["epub_path"])
        if not paras:
            continue
        full = "\n".join(paras)
        if len(HIST_MARKER_RE.findall(full)) / max(1, len(full)) * 1000.0 < 2.0:
            continue
        auth_cnt[a] += 1
        works_used += 1
        is_kyuji = w["ortho"] == "旧字旧仮名"

        sents = [
            expand_odori(x.strip())
            for p in paras
            for x in SENT_SPLIT_RE.split(p)
            if 15 <= len(x.strip()) <= 155
        ]
        random.shuffle(sents)
        w_added = 0
        for g in sents:
            if w_added >= 180 or len(rows) >= target_rows:
                break
            m = seiji_to_modern(g)
            if not m or m == g or "ゐ" in m or "ゑ" in m:
                continue
            ms = m.strip()
            if ms in forb or ms in seen_modern:
                continue
            spans = build_lattice(ms, PROFILE_STANDARD)
            if not any(sp.is_ambiguous for sp in spans):
                continue
            # Require at least one non-mega-hub ambiguous span for high information gain!
            if all(sp.source in MEGA_HUBS for sp in spans if sp.is_ambiguous):
                continue

            g_large = g.translate(SMALL_TO_LARGE)
            pos = 0
            amb_idx = 0
            labels: list[dict] = []
            ok = True
            for sp in spans:
                if not sp.is_ambiguous:
                    cand0 = sp.candidates[0]
                    opts = [cand0, sp.source] if not is_kyuji else [cand0]
                    mlen = -1
                    for opt in opts:
                        ol = len(opt)
                        if pos + ol <= len(g) and (
                            g[pos : pos + ol] == opt
                            or g_large[pos : pos + ol] == opt.translate(SMALL_TO_LARGE)
                        ):
                            mlen = ol
                            break
                    if mlen < 0:
                        ok = False
                        break
                    pos += mlen
                else:
                    cur_amb = amb_idx
                    amb_idx += 1
                    is_kana_span = all("\u3040" <= c <= "\u309F" or c == "ー" for c in sp.source)
                    mform: str | None = None
                    mlen = -1
                    for cand in sorted(sp.candidates, key=len, reverse=True):
                        cl = len(cand)
                        if pos + cl <= len(g) and (
                            g[pos : pos + cl] == cand
                            or g_large[pos : pos + cl] == cand.translate(SMALL_TO_LARGE)
                        ):
                            mform = cand
                            mlen = cl
                            break
                    if mform is None:
                        if not is_kyuji and not is_kana_span:
                            sl = len(sp.source)
                            if pos + sl <= len(g) and g[pos : pos + sl] == sp.source:
                                pos += sl
                                continue
                        ok = False
                        break
                    pos += mlen
                    if is_kyuji or is_kana_span:
                        labels.append(
                            {
                                "amb_idx": cur_amb,
                                "source": sp.source,
                                "gold_form": mform,
                                "kind": "aozora_unfiltered_v10",
                            }
                        )
            if not ok or pos != len(g) or not labels:
                continue
            if all(lb["source"] in MEGA_HUBS and hub_cnt[lb["source"]] >= 500 for lb in labels):
                continue
            for lb in labels:
                hub_cnt[lb["source"]] += 1
            seen_modern.add(ms)
            rows.append(
                {
                    "modern": ms,
                    "profile": PROF_STD,
                    "labels": labels,
                    "pairs": [],
                    "stream": "aozora_unfiltered_v10",
                }
            )
            w_added += 1

    console.print(
        f"[green]Mined {len(rows):,} fresh non-mega-hub Aozora v10 rows[/green] "
        f"from {works_used} works ({len(hub_cnt):,} unique sources)!"
    )
    return rows


def build_v10_contrast_rows(forb: set[str]) -> list[dict]:
    """Zero-leakage hard same-sentence contrast rows for 3-way そう, おじ (をぢ vs おぢ), くらい."""
    examples: list[tuple[str, list[tuple[str, str]]]] = [
        # --- 3-way そう (さう 然う / そふ 沿う / そう 総・層) ---
        ("そう語った隊長は、線路にそう細道を進みながら機材のそう点検を命じた。", [("そう", "さう"), ("そう", "そふ"), ("そう", "そう")]),
        ("そう判断した理事会は、方針にそう改革案と組織のそう点検を承認した。", [("そう", "さう"), ("そう", "そふ"), ("そう", "そう")]),
        ("川にそう遊歩道でそう呟いた彼は、翌朝のそう選挙に向けて準備を始めた。", [("そう", "そふ"), ("そう", "さう"), ("そう", "そう")]),
        ("そう述べた主将は、海辺にそう堤防で部員のそう動員を呼びかけた。", [("そう", "さう"), ("そう", "そふ"), ("そう", "そう")]),
        ("市民のそう意を汲み取り、期待にそう施策を講じると市長はそう約束した。", [("そう", "そう"), ("そう", "そふ"), ("そう", "さう")]),
        ("全社員のそう力を結集し、規程にそう手続きで業務のそう見直しを行う。", [("そう", "そう"), ("そう", "そふ"), ("そう", "そう")]),
        ("そう結論づけた委員会は、年間のそう予算と各部門のそう決算を公表した。", [("そう", "さう"), ("そう", "そう"), ("そう", "そう")]),
        ("山麓にそう街道を歩きながら、そう言えば来週は学校のそう掃除だと思い出した。", [("そう", "そふ"), ("そう", "さう"), ("そう", "そう")]),
        ("そう叫んだ司令官の合図で、丘にそう稜線から味方のそう攻撃が始まった。", [("そう", "さう"), ("そう", "そふ"), ("そう", "そう")]),
        ("職員のそう辞職を避けるため、規約にそう形で会計のそう点検を実施した。", [("そう", "そう"), ("そう", "そふ"), ("そう", "そう")]),
        ("そう告げた教授は、これまでの研究のそう括を学生たちへ丁寧に説明した。", [("そう", "さう"), ("そう", "そう")]),
        ("会場のそう来場者数が過去最高を更新したと聞いて、主催者はそう喜んだ。", [("そう", "そう"), ("そう", "さう")]),
        ("全員のそう出で祭りの準備を終え、町内会長はそう満足そうに頷いた。", [("そう", "そう"), ("そう", "さう")]),
        ("工場の設備をそう点検する日程が決まり、責任者はそう部下へ伝えた。", [("そう", "そう"), ("そう", "さう")]),
        # --- Same-sentence おじ (をぢ 伯父/叔父 vs おぢ 祖父/翁) in BOTH orders! ---
        ("父の弟である朗らかなおじが、白髪で年老いたおじの手を引いて歩いた。", [("おじ", "をぢ"), ("おじ", "おぢ")]),
        ("母の兄にあたる厳しいおじも、八十歳を超えた老いたおじには頭が上がらない。", [("おじ", "をぢ"), ("おじ", "おぢ")]),
        ("叔母の夫である優しいおじが、座敷で休む年老いたおじに温かい粥を運んだ。", [("おじ", "をぢ"), ("おじ", "おぢ")]),
        ("年老いたおじと祖母の家に、都会で暮らす母の弟のおじが土産を持って訪れた。", [("おじ", "おぢ"), ("おじ", "をぢ")]),
        ("腰の曲がったおじが昔話を語り、父の兄であるおじが静かに相槌を打っていた。", [("おじ", "おぢ"), ("おじ", "をぢ")]),
        ("白髪の老いたおじは、叔母と結婚したばかりのおじの活躍を何より喜んでいた。", [("おじ", "おぢ"), ("おじ", "をぢ")]),
        ("母の弟のおじは庭を手入れし、縁側で日向ぼっこをする年老いたおじを見守った。", [("おじ", "をぢ"), ("おじ", "おぢ")]),
        ("九十歳になる長寿のおじの祝いに、遠方から父の弟のおじ一家が駆けつけた。", [("おじ", "おぢ"), ("おじ", "をぢ")]),
        ("穏やかな年老いたおじが囲碁の盤を広げ、甥を連れた母の兄のおじと対局した。", [("おじ", "おぢ"), ("おじ", "をぢ")]),
        ("叔母と連れ立って来たおじは、老いたおじと祖母に季節の果物を手渡した。", [("おじ", "をぢ"), ("おじ", "おぢ")]),
        ("年老いたおじは孫たちの成長を細めた目で見つめながら静かに微笑んだ。", [("おじ", "おぢ")]),
        ("白髪を蓄えた老いたおじが、囲炉裏のそばで村の古い伝承を語ってくれた。", [("おじ", "おぢ")]),
        ("杖をついて歩く八十代のおじと祖母が、春の公園をのんびり散歩していた。", [("おじ", "おぢ")]),
        ("父の妹の夫であるおじが、夏休みに釣りの仕方を教えてくれた。", [("おじ", "をぢ")]),
        # --- くらい (くらゐ 位/程度 vs くらい 暗い) ---
        ("背丈を越えるくらい高く茂った草むらをかき分けて進んだ。", [("くらい", "くらゐ")]),
        ("思わず涙がこぼれるくらい美しい夕焼けが空一面に広がっていた。", [("くらい", "くらゐ")]),
        ("一時間くらい待てば次の急行列車が駅に到着するはずだ。", [("くらい", "くらゐ")]),
        ("頭を覆うくらい深い雪が屋根の上に積もっていた。", [("くらい", "くらゐ")]),
        ("耳が痛くなるくらい冷たい北風が吹き抜ける朝だった。", [("くらい", "くらゐ")]),
        ("灯りの消えたくらい廊下を手探りで慎重に歩いた。", [("くらい", "くらい")]),
        ("曇り空の下で海の色は鉛のようにくらい灰色だった。", [("くらい", "くらい")]),
        ("明かりもないくらい部屋で、三十分くらい静かに考え込んでいた。", [("くらい", "くらい"), ("くらい", "くらゐ")]),
        ("目を凝らすくらい周囲がくらい夜道で、ようやく宿の灯を見つけた。", [("くらい", "くらゐ"), ("くらい", "くらい")]),
        ("驚くくらい手際よく仕事を終え、まだ外がくらいうちに帰路についた。", [("くらい", "くらゐ"), ("くらい", "くらい")]),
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
                if ai not in used and sp.source == src and gf in sp.candidates:
                    labels.append(
                        {"amb_idx": ai, "source": sp.source, "gold_form": gf, "kind": "contrast_v10"}
                    )
                    used.add(ai)
                    found = True
                    break
            if not found:
                if any(not sp.is_ambiguous and sp.source == src and sp.best == gf for sp in spans):
                    continue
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
            "stream": "contrast_v10",
        }
        for _ in range(16):
            rows.append(row)
    return rows


def main() -> None:
    t0 = time.time()
    forb, ho_diet_speakers, _, _ = load_exclusions()
    console.print(f"Leakage guard: [bold]{len(forb):,}[/bold] forbidden sents | {len(ho_diet_speakers)} heldout Diet speakers")

    # 1. Selectively re-align dev
    n_dev_in = n_dev_re = n_dev_out = 0
    with V9_DEV.open(encoding="utf-8") as fin, V10_DEV.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            n_dev_in += 1
            r = json.loads(line)
            if r["modern"].strip() in forb:
                continue
            if any(tr in r["modern"] for tr in _V10_TRIGGERS):
                n_dev_re += 1
                nr = realign_row(r)
                if nr is None:
                    continue
                fout.write(json.dumps(nr, ensure_ascii=False) + "\n")
            else:
                fout.write(line)
            n_dev_out += 1
    console.print(f"[green]Dev ready:[/green] {n_dev_out:,}/{n_dev_in:,} (realigned {n_dev_re:,}) -> {V10_DEV}")

    # 2. Load + selectively re-align v9 train
    rows: list[dict] = []
    seen_modern: set[str] = set()
    n_in = n_re = 0
    with V9_TRAIN.open(encoding="utf-8") as fin:
        for line in fin:
            if not line.strip():
                continue
            n_in += 1
            r = json.loads(line)
            ms = r["modern"].strip()
            if ms in forb:
                continue
            if any(tr in ms for tr in _V10_TRIGGERS):
                n_re += 1
                nr = realign_row(r)
                if nr is None:
                    continue
                rows.append(nr)
            else:
                rows.append(r)
            seen_modern.add(ms)
    console.print(f"[green]Base v9 train:[/green] {len(rows):,}/{n_in:,} (realigned {n_re:,})")

    # 3. Mine fresh multi-domain & hard-contrast streams
    diet_p2 = mine_imperial_diet_v10(forb, ho_diet_speakers, seen_modern, target_rows=8000)
    aoz_v10 = mine_aozora_unfiltered_v10(forb, seen_modern, target_rows=24000)
    contrast_v10 = build_v10_contrast_rows(forb)
    console.print(f"[green]Built {len(contrast_v10):,} targeted v10 contrast rows[/green]")

    rows.extend(diet_p2)
    rows.extend(aoz_v10)
    rows.extend(contrast_v10)

    leaks = sum(1 for r in rows if r["modern"].strip() in forb)
    assert leaks == 0, f"LEAKAGE DETECTED: {leaks} rows!"

    random.seed(202610)
    random.shuffle(rows)
    with V10_TRAIN.open("w", encoding="utf-8") as fout:
        for r in rows:
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")

    console.print(
        f"[bold green]Wrote {len(rows):,} multi-domain v10 rows to {V10_TRAIN} "
        f"in {time.time() - t0:.1f}s (0 leakage verified)![/bold green]"
    )


if __name__ == "__main__":
    main()
