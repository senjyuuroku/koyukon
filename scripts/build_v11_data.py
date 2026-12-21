"""Build v11 hard-mined & sibling-contrast datasets (`span_train_v11.jsonl`, `span_dev_v11.jsonl`).

Extends `span_train_v10.jsonl` / `span_dev_v10.jsonl` with:
  1. Selective re-alignment to v11 symbolic lattice (`よう` aux -> やう, `思うさま`, `きわまる`,
     `たえがたい`, `用うる`, `じや`, `いいし`, `かおばせ`, `うしない`).
  2. `hard_mined_v11`: Active disagreement & hard-example mining across natural multi-domain
     training rows (strictly train-only, zero dev/test/heldout contact) scored by BOTH
     `modernbert-310m-span-v10` and `ruri-v3-310m-span-v10` on GPU BF16.
  3. `contrast_v11`: Zero-leakage multi-occurrence sibling-homophone & rare-sense contrasts
     (3-way `かじ` 火事/舵/家事 in all 6 permutations, `たえる` 耐へる vs 絶える, `じっと`,
     `もやい`, `引きずる`, `すえる` 据ゑる vs 饐える, `さわやか`, 3-way `あい`, `せいちょう`,
     `しょうかい`).

Enforces automated zero-leakage assertions against `gold_v1..v6_extreme`, `aozora_twins_test`,
15 heldout Aozora works, and `BEYOND_DEV` + `BEYOND_HELDOUT`.
"""

from __future__ import annotations

import gc
import json
import random
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from build_v9_data import PROF_STD, load_exclusions, realign_row
from rich.console import Console
from safetensors.torch import load_file
from transformers import AutoTokenizer

from seiji_seikana.models.candidates import CandidateStore
from seiji_seikana.models.span_scorer import (
    LatticeSpanScorer,
    collate_encoded,
    encode,
    profile_from_dict,
)
from seiji_seikana.orthography.profile import PROFILE_STANDARD
from seiji_seikana.orthography.symbolic import build_lattice

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
V10_TRAIN = PROC_DIR / "span_train_v10.jsonl"
V10_DEV = PROC_DIR / "span_dev_v10.jsonl"
V11_TRAIN = PROC_DIR / "span_train_v11.jsonl"
V11_DEV = PROC_DIR / "span_dev_v11.jsonl"
STORE_V10 = PROC_DIR / "candidate_store_v10.sqlite"

_V11_TRIGGERS = (
    "よう",
    "思うさま",
    "きわま",
    "たえがた",
    "かおばせ",
    "うしない",
    "用うる",
    "じや",
    "いいし",
)


def _make_contrast_row(modern: str, targets: list[tuple[str, str]]) -> dict | None:
    spans = build_lattice(modern, PROFILE_STANDARD)
    amb_spans = [(i, sp) for i, sp in enumerate(spans) if sp.is_ambiguous]
    used: set[int] = set()
    labels: list[dict] = []
    for want_src, want_form in targets:
        matched = False
        for a_idx, (_, sp) in enumerate(amb_spans):
            if a_idx in used:
                continue
            if sp.source == want_src and want_form in sp.candidates:
                labels.append({"amb_idx": a_idx, "source": want_src, "gold_form": want_form})
                used.add(a_idx)
                matched = True
                break
        if not matched:
            return None
    if not labels:
        return None
    return {
        "stream": "contrast_v11",
        "modern": modern,
        "profile": PROF_STD,
        "labels": labels,
    }


def build_contrast_v11(forb: set[str]) -> list[dict]:
    items: list[tuple[str, list[tuple[str, str]]]] = [
        # --- 3-way same-sentence かじ (火事=くわじ, 舵=かぢ, 家事=かじ) across all 6 permutations ---
        (
            "近所でかじが発生した日も、荒波の中でかじを握る船長のように落ち着いてかじを片づけた。",
            [("かじ", "くわじ"), ("かじ", "かぢ"), ("かじ", "かじ")],
        ),
        (
            "隣町のかじの煙を見ながら、かじを取って港を出た漁師は帰宅後にかじを手伝った。",
            [("かじ", "くわじ"), ("かじ", "かぢ"), ("かじ", "かじ")],
        ),
        (
            "工場のかじを消し止めた消防士は、翌朝かじをこなしてからヨットのかじを握った。",
            [("かじ", "くわじ"), ("かじ", "かじ"), ("かじ", "かぢ")],
        ),
        (
            "山のかじが報じられた朝、母とかじを分け合ってから船のかじを点検した。",
            [("かじ", "くわじ"), ("かじ", "かじ"), ("かじ", "かぢ")],
        ),
        (
            "小舟のかじを巧みに操る父は、台所でのかじを済ませた直後に遠くのかじに気づいた。",
            [("かじ", "かぢ"), ("かじ", "かじ"), ("かじ", "くわじ")],
        ),
        (
            "嵐の海でかじを切っていた頃を思い出しつつ、毎日のかじをこなし、かじの予防も怠らない。",
            [("かじ", "かぢ"), ("かじ", "かじ"), ("かじ", "くわじ")],
        ),
        (
            "帆船のかじを直す職人は、昨夜のかじで焼け残った道具を拭いてかじに戻った。",
            [("かじ", "かぢ"), ("かじ", "くわじ"), ("かじ", "かじ")],
        ),
        (
            "真っ赤な鉄を打つかじの工房では、かじを出さぬよう火元を見張り、家族でかじを回している。",
            [("かじ", "かぢ"), ("かじ", "くわじ"), ("かじ", "かじ")],
        ),
        (
            "休日にかじを一通り終えたあと、港でかじを取る練習をしていたら対岸でかじが起きた。",
            [("かじ", "かじ"), ("かじ", "かぢ"), ("かじ", "くわじ")],
        ),
        (
            "夫婦でかじを分担する暮らしの中で、彼は週末にボートのかじを握り、かじへの備えも万全だ。",
            [("かじ", "かじ"), ("かじ", "かぢ"), ("かじ", "くわじ")],
        ),
        (
            "毎日の掃除や洗濯などのかじをしながら、かじの警報音を聞き、組織のかじを任された日を思った。",
            [("かじ", "かじ"), ("かじ", "くわじ"), ("かじ", "かぢ")],
        ),
        (
            "忙しい朝のかじを終える前に鍋からかじになりかけたが、冷静にかじを切って危機を乗り越えた。",
            [("かじ", "かじ"), ("かじ", "くわじ"), ("かじ", "かぢ")],
        ),
        # Standalone & 2-way かじ (家事 / 舵・鍛冶 / 火事)
        ("共働きの夫婦が料理や洗濯のかじを公平に分担している。", [("かじ", "かじ")]),
        ("母が留守の間、兄妹でかじを引き受けて台所に立った。", [("かじ", "かじ")]),
        ("仕事と育児とかじを両立させるのは容易ではない。", [("かじ", "かじ")]),
        ("掃除や炊事など身の回りのかじを丁寧にこなす。", [("かじ", "かじ")]),
        ("船首が岩に近づいたので、急いで右へかじを切った。", [("かじ", "かぢ")]),
        ("刀匠がかじの炉に炭をくべて鋼を鍛え上げた。", [("かじ", "かぢ")]),
        ("新しい社長が会社のかじを取って業績を立て直した。", [("かじ", "かぢ")]),
        ("冬の乾燥した夜に商店街で大きなかじが起きた。", [("かじ", "くわじ")]),
        ("たばこの不始末がかじの原因だと消防署が発表した。", [("かじ", "くわじ")]),
        # --- たえる / たえ (耐へる・堪へる vs 絶える) ---
        ("冬の厳しい寒さにたえて春を待ち続けた。", [("たえ", "たへ")]),
        ("どれほど辛い孤独にもたえて研究をやり遂げた。", [("たえ", "たへ")]),
        ("悲しみにたえねばならぬと心に言い聞かせた。", [("たえ", "たへ")]),
        ("激しい痛みにたえる患者の手をそっと握った。", [("たえる", "たへる")]),
        ("長年の風雪にたえる堅牢な石橋が完成した。", [("たえる", "たへる")]),
        ("批判の嵐にたえながら計画を最後まで貫いた。", [("たえ", "たへ")]),
        ("重圧にたえて大舞台で堂々と演奏し終えた。", [("たえ", "たへ")]),
        ("この騒音と暑さにはとてもたえられない。", [("たえ", "たへ")]),
        ("夜更けになると大通りの人通りがぴたりとたえた。", [("たえ", "たえ")]),
        ("連絡が十年以上もたえている旧友から手紙が届いた。", [("たえ", "たえ")]),
        ("山奥の村から伝統の技がたえるのを惜しむ声が多い。", [("たえる", "たえる")]),
        ("老人は静かに息がたえるまで家族の名を呼んだ。", [("たえる", "たえる")]),
        ("激しい飢えにたえて歩いた末、ついに泉の水がたえた村へ着いた。", [("たえ", "たへ"), ("たえ", "たえ")]),
        ("客足がたえた寂しさにたえながら店を守り続けた。", [("たえ", "たえ"), ("たえ", "たへ")]),
        # --- じっと (ぢっと 凝っと) ---
        ("老人は腕を組んでじっと空を見上げていた。", [("じっと", "ぢっと")]),
        ("痛みが引くまで動かないでじっとしていなさい。", [("じっと", "ぢっと")]),
        ("少年は虫眼鏡を覗き込んでじっと蟻を観察した。", [("じっと", "ぢっと")]),
        ("返事を待ってじっと相手の瞳を見つめた。", [("じっと", "ぢっと")]),
        ("寒風の中でじっと耐えて夜明けを待った。", [("じっと", "ぢっと")]),
        ("猫が縁側でじっと雀の動きを窺っている。", [("じっと", "ぢっと")]),
        # --- すえる (据ゑる vs 饐える) & さわやか (さはやか) & 引きずる (引きづる) ---
        ("腰をすえて難解な古典の翻訳に取り組んだ。", [("すえ", "すゑ")]),
        ("茶碗を盆にすえて客の前に差し出した。", [("すえ", "すゑ")]),
        ("新しい社長を会社のトップにすえる人事が決まった。", [("すえる", "すゑる")]),
        ("目をすえて暗闇の奥を睨みつけた。", [("すえ", "すゑ")]),
        ("真夏に飯櫃を放置したためご飯がすえてしまった。", [("すえ", "すえ")]),
        ("梅雨時の湿気で煮物がすえる前に冷蔵庫へしまった。", [("すえる", "すえる")]),
        ("朝露の降りた高原をさわやかな風が吹き抜けた。", [("さわやか", "さはやか")]),
        ("彼のさわやかな笑顔に会場の空気が和んだ。", [("さわやか", "さはやか")]),
        ("重い荷物を引きずりながら坂道を登り切った。", [("ずり", "づり")]),
        ("長い裾を引きずって廊下を歩く音が聞こえた。", [("ずっ", "づっ")]),
        # --- 3-way あい (愛 / 藍 / 合ひ) & せいちょう (成長 / 成鳥) & しょうかい (商會 / 紹介 / 照會) ---
        (
            "家族へのあいを語りながら、あいの葉で布を染め、唄にあいの手を入れた。",
            [("あい", "あい"), ("あい", "あゐ"), ("あい", "あひ")],
        ),
        (
            "美しいあいの色に魅せられ、音楽にあいの手を挟みつつ深いあいを歌った。",
            [("あい", "あゐ"), ("あい", "あひ"), ("あい", "あい")],
        ),
        (
            "三味線にあいの手を入れる芸人は、あいの着物をまとい、故郷へのあいを忘れなかった。",
            [("あい", "あひ"), ("あい", "あゐ"), ("あい", "あい")],
        ),
        (
            "国内市場のせいちょうを予測した記事を読み、雛からせいちょうへ育った鷲の写真を見た。",
            [("せいちょう", "せいちゃう"), ("せいちょう", "せいてう")],
        ),
        (
            "保護施設でせいちょうになるまで育てた鶴を放鳥し、地域の観光産業のせいちょうを祝った。",
            [("せいちょう", "せいてう"), ("せいちょう", "せいちゃう")],
        ),
        (
            "老舗のしょうかいを訪ね、取引先に在庫をしょうかいしてから新人をしょうかいした。",
            [("しょうかい", "しゃうくわい"), ("しょうかい", "せうくわい"), ("しょうかい", "せうかい")],
        ),
        (
            "銀行へ残高をしょうかいしたあと、友人をしょうかいし、海外のしょうかいと契約した。",
            [("しょうかい", "せうくわい"), ("しょうかい", "せうかい"), ("しょうかい", "しゃうくわい")],
        ),
    ]

    rows: list[dict] = []
    skipped = 0
    for modern, targets in items:
        if modern in forb:
            skipped += 1
            continue
        row = _make_contrast_row(modern, targets)
        if row is not None:
            # 6x replication for sharp, balanced gradient weight (zero leakage)
            for _ in range(6):
                rows.append(row)
        else:
            skipped += 1
            console.print(f"[yellow]contrast_v11 skip (lattice mismatch):[/yellow] {modern[:55]}")
    console.print(
        f"[green]Built contrast_v11:[/green] {len(rows):,} rows ({len(rows)//6} unique templates, {skipped} skipped)"
    )
    return rows


@torch.no_grad()
def mine_hard_natural_v11(
    train_rows: list[dict],
    forb: set[str],
    max_scan: int = 45000,
    max_keep: int = 6000,
) -> list[dict]:
    """Score natural multi-domain training rows with BOTH ModernBERT-310M v10 and ruri-v3-310m v10
    and mine rows where either model misses gold, models disagree, or gold_prob < 0.65.
    """
    t0 = time.time()
    priority_streams = {
        "imperial_diet_v9",
        "imperial_diet_v10",
        "wikisource_non_aozora_v9",
        "aozora_unfiltered_v8",
        "aozora_unfiltered_v10",
        "masked_dual_nat",
    }
    pool_prio: list[dict] = []
    pool_base: list[dict] = []
    for r in train_rows:
        m = r.get("modern", "")
        if not m or m in forb or not r.get("labels"):
            continue
        st = r.get("stream", "")
        if st in priority_streams:
            pool_prio.append(r)
        elif st in ("aozora_corpus", "shinji_kyukana", "nipponica_2022", "britannica"):
            pool_base.append(r)

    rng = random.Random(1107)
    rng.shuffle(pool_prio)
    rng.shuffle(pool_base)
    scan_rows = pool_prio[:32000] + pool_base[: max(0, max_scan - min(32000, len(pool_prio)))]
    console.print(
        f"[bold cyan]Mining hard natural spans across {len(scan_rows):,} train rows "
        f"(prio={min(32000, len(pool_prio)):,}, base={len(scan_rows)-min(32000, len(pool_prio)):,})...[/bold cyan]"
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("sbintuitions/modernbert-ja-310m")
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    store = CandidateStore(STORE_V10)

    # Encode scan rows once
    encoded_items: list[tuple[dict, list[tuple[int, int, int]], object]] = []
    for r in scan_rows:
        prof = profile_from_dict(r["profile"])
        spans = build_lattice(r["modern"], prof)
        force = {int(lb["amb_idx"]): lb["gold_form"] for lb in r["labels"]}
        enc = encode(
            r["modern"],
            spans,
            prof,
            store,
            tok,
            max_cands=6,
            max_len=510,
            force_forms=force,
            only_spans=set(force),
        )
        if not enc.cands:
            continue
        n_amb = sum(1 for sp in spans if sp.is_ambiguous)
        kept = [a for a in sorted(force) if a < n_amb][: len(enc.cands)]
        local_of = {a: j for j, a in enumerate(kept)}
        # Map each labeled span to (offset, k, gold_idx)
        span_meta: list[tuple[int, int, int]] = []
        off = 0
        offsets: list[tuple[int, int]] = []
        for cs in enc.cands:
            offsets.append((off, len(cs)))
            off += len(cs)
        for lb in r["labels"]:
            a_idx = int(lb["amb_idx"])
            if a_idx not in local_of:
                continue
            li = local_of[a_idx]
            cs = enc.cands[li]
            forms = [c.form for c in cs]
            if lb["gold_form"] in forms:
                o0, k = offsets[li]
                span_meta.append((o0, k, forms.index(lb["gold_form"])))
        if span_meta:
            encoded_items.append((r, span_meta, enc))

    console.print(f"Encoded {len(encoded_items):,} scorable rows in {time.time() - t0:.1f}s")

    def _score_ckpt(bb: str, ckpt_path: Path) -> list[list[tuple[int, float]]]:
        m = LatticeSpanScorer(
            bb, k=384, attn="sdpa", from_config_only=True, context_window=True, isolate_cands=True, mask_id=tok.mask_token_id
        )
        m.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=True)
        m.to(device=device, dtype=torch.bfloat16).eval()
        order = sorted(range(len(encoded_items)), key=lambda i: len(encoded_items[i][2].input_ids))
        out_scores: list[list[tuple[int, float]]] = [[] for _ in range(len(encoded_items))]
        bs = 64
        for s0 in range(0, len(order), bs):
            idxs = order[s0 : s0 + bs]
            batch = collate_encoded([encoded_items[i][2] for i in idxs], pad_id=pad_id)
            bg = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = m(
                    bg["input_ids"], bg["attention_mask"], bg["seg_ids"], bg["profile_ids"],
                    bg["span_start"], bg["span_end"], bg["cand_pos"], bg["cand_prior"],
                    bg["cand_ok"], bg["pos_ids"], bg["cand_ids"],
                )
            lg_cpu = logits.detach().float().cpu()
            for bi, orig_i in enumerate(idxs):
                row_res: list[tuple[int, float]] = []
                for o0, k, g_idx in encoded_items[orig_i][1]:
                    sl = lg_cpu[bi, o0 : o0 + k]
                    probs = F.softmax(sl, dim=0)
                    pred = int(torch.argmax(sl).item())
                    row_res.append((pred, float(probs[g_idx].item())))
                out_scores[orig_i] = row_res
        del m
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return out_scores

    sc_mb = _score_ckpt(
        "sbintuitions/modernbert-ja-310m",
        REPO_ROOT / "checkpoints/modernbert-310m-span-v10/best.safetensors",
    )
    sc_ru = _score_ckpt(
        "cl-nagoya/ruri-v3-310m",
        REPO_ROOT / "checkpoints/ruri-v3-310m-span-v10/best.safetensors",
    )

    scored_hard: list[tuple[float, dict]] = []
    reasons: Counter[str] = Counter()
    for i, (r, span_meta, _) in enumerate(encoded_items):
        mb_r, ru_r = sc_mb[i], sc_ru[i]
        is_hard = False
        worst_p = 1.0
        tag = ""
        for (_, _, g_idx), (pm, pmg), (pr, prg) in zip(span_meta, mb_r, ru_r, strict=True):
            worst_p = min(worst_p, pmg, prg)
            if pm != pr:
                is_hard = True
                tag = "disagree"
            elif pm != g_idx or pr != g_idx:
                # Filter out likely corpus noise where BOTH models are >97% confident against gold!
                if max(pmg, prg) >= 0.03:
                    is_hard = True
                    tag = tag or "both_wrong_clean"
                else:
                    reasons["skipped_likely_gold_noise"] += 1
            elif min(pmg, prg) < 0.65:
                is_hard = True
                tag = tag or "low_conf"
        if is_hard:
            reasons[tag] += 1
            # Priority score: disagreement & medium-confidence errors first (avoid 0.001 noise)
            prio = (1.5 if tag == "disagree" else 1.0) + (1.0 - worst_p)
            scored_hard.append((prio, r))

    scored_hard.sort(key=lambda x: -x[0])
    chosen = scored_hard[:max_keep]
    out_rows = [{**r, "stream": "hard_mined_v11"} for _, r in chosen]
    console.print(
        f"[green]Mined {len(out_rows):,} hard_mined_v11 rows in {time.time() - t0:.1f}s[/green] | {dict(reasons)}"
    )
    return out_rows


def main() -> None:
    t0 = time.time()
    forb = load_exclusions()[0]
    console.print(f"[bold]Loaded {len(forb):,} forbidden zero-leakage test/heldout sentences[/bold]")

    # 1. Re-align v10 dev -> v11 dev
    dev_rows: list[dict] = []
    dev_realigned = dev_dropped = 0
    with V10_DEV.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if any(t in r.get("modern", "") for t in _V11_TRIGGERS):
                nr = realign_row(r)
                if nr is None:
                    dev_dropped += 1
                    continue
                r = nr
                dev_realigned += 1
            dev_rows.append(r)
    with V11_DEV.open("w", encoding="utf-8") as f:
        for r in dev_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    console.print(
        f"[green]Wrote {V11_DEV.name}:[/green] {len(dev_rows):,} rows "
        f"(realigned={dev_realigned:,}, dropped={dev_dropped:,})"
    )

    # 2. Re-align v10 train -> base v11 train
    train_rows: list[dict] = []
    tr_realigned = tr_dropped = 0
    with V10_TRAIN.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if any(t in r.get("modern", "") for t in _V11_TRIGGERS):
                nr = realign_row(r)
                if nr is None:
                    tr_dropped += 1
                    continue
                r = nr
                tr_realigned += 1
            train_rows.append(r)
    console.print(
        f"Base v10->v11 train: {len(train_rows):,} rows (realigned={tr_realigned:,}, dropped={tr_dropped:,})"
    )

    # 3. Mine hard natural rows + build contrast_v11
    hard_rows = mine_hard_natural_v11(train_rows, forb, max_scan=45000, max_keep=6000)
    contrast_rows = build_contrast_v11(forb)

    all_train = train_rows + hard_rows + contrast_rows
    # Strict zero-leakage verification
    leaks = sum(1 for r in all_train if r.get("modern", "") in forb)
    assert leaks == 0, f"LEAKAGE DETECTED: {leaks} rows!"

    rng = random.Random(202611)
    rng.shuffle(all_train)
    with V11_TRAIN.open("w", encoding="utf-8") as f:
        for r in all_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sc = Counter(r.get("stream", "") for r in all_train)
    console.print(
        f"[bold green]Wrote {V11_TRAIN.name}:[/bold green] {len(all_train):,} rows "
        f"(0 leaks verified) in {time.time() - t0:.1f}s"
    )
    console.print(f"Streams: {dict(sc.most_common())}")


if __name__ == "__main__":
    main()
