"""Generate 3-family v11 ensemble soft-target distillation dataset (`span_train_v11_kd.jsonl`).

Scores a balanced ~165k-row subset of `span_train_v11.jsonl` (100% of all OOD/focus/contrast/
hard-mined/dual streams + balanced sample of core corpus streams) with all three v11 specialists:
  - ModernBERT-ja-310M v11 (0.60, T=0.78)
  - cl-nagoya/ruri-v3-310m v11 (0.20, T=0.8387)
  - nlp-waseda/roberta-large-japanese-seq512 v11 (0.20, T=0.8847)

Writes calibrated T=2.0 teacher soft probability targets (`soft`, `w_soft`, `w_hard`) directly
compatible with `scripts/train_span_scorer.py` so compact students (`v11-lite` 130M & `v11-mini`
30M) inherit the full 3-family teacher ensemble's dark knowledge.
"""

from __future__ import annotations

import gc
import json
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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
from seiji_seikana.orthography.symbolic import build_lattice

console = Console()

REPO = Path(__file__).resolve().parents[1]
PROC = REPO / "data" / "processed"
SRC_TRAIN = PROC / "span_train_v11.jsonl"
DST_KD = PROC / "span_train_v11_kd.jsonl"
STORE = PROC / "candidate_store_v11.sqlite"

KEEP_ALL_STREAMS = {
    "aozora_unfiltered_v8",
    "aozora_unfiltered_v10",
    "imperial_diet_v9",
    "imperial_diet_v10",
    "wikisource_non_aozora_v9",
    "hard_mined_v11",
    "contrast_v8",
    "contrast_v9",
    "contrast_v10",
    "contrast_v11",
    "synth_dual_pair",
    "synth_dual_same",
    "masked_dual_nat",
    "profile_jion_off",
    "profile_kakikae_off",
    "lattice_miss",
    "kyuji_shinkana",
    "aozora_masked",
}
HARD_ONLY_STREAMS = {"profile_jion_off", "profile_kakikae_off", "contrast_v8", "contrast_v9", "contrast_v10", "contrast_v11"}
SAMPLE_CAPS = {
    "aozora_corpus": 22000,
    "shinji_kyukana": 22000,
    "nipponica_2022": 20000,
    "modern_epub_masked": 18000,
    "britannica": 16000,
}

TEACHERS = [
    (
        "sbintuitions/modernbert-ja-310m",
        REPO / "checkpoints/modernbert-310m-span-v11/best.safetensors",
        0.78,
        0.60,
    ),
    (
        "cl-nagoya/ruri-v3-310m",
        REPO / "checkpoints/ruri-v3-310m-span-v11/best.safetensors",
        0.8387,
        0.20,
    ),
    (
        "nlp-waseda/roberta-large-japanese-seq512",
        REPO / "checkpoints/roberta-large-span-v11/best.safetensors",
        0.8847,
        0.20,
    ),
]


def _encode_rows(
    rows: list[dict],
    backbone: str,
    store: CandidateStore,
) -> tuple[list[tuple[int, object, list[tuple[int, int, int, list[str]]]]], int]:
    tok = AutoTokenizer.from_pretrained(backbone)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    items: list[tuple[int, object, list[tuple[int, int, int, list[str]]]]] = []
    for r_idx, r in enumerate(rows):
        if r.get("stream", "") in HARD_ONLY_STREAMS:
            continue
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
        offsets: list[tuple[int, int]] = []
        off = 0
        for cs in enc.cands:
            offsets.append((off, len(cs)))
            off += len(cs)
        lb_meta: list[tuple[int, int, int, list[str]]] = []
        for lb_i, lb in enumerate(r["labels"]):
            li = local_of.get(int(lb["amb_idx"]))
            if li is None:
                continue
            o0, k = offsets[li]
            forms = [c.form for c in enc.cands[li]]
            lb_meta.append((lb_i, o0, k, forms))
        if lb_meta:
            items.append((r_idx, enc, lb_meta))
    return items, pad_id


@torch.no_grad()
def _score_teacher(
    backbone: str,
    ckpt_path: Path,
    temp: float,
    weight: float,
    items: list[tuple[int, object, list[tuple[int, int, int, list[str]]]]],
    pad_id: int,
    acc_logits: dict[tuple[int, int], dict[str, float]],
    device: torch.device,
) -> None:
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(backbone)
    model = LatticeSpanScorer(
        backbone,
        k=384,
        attn="sdpa",
        from_config_only=True,
        context_window=True,
        isolate_cands=True,
        mask_id=tok.mask_token_id,
    )
    model.load_state_dict(load_file(str(ckpt_path), device="cpu"), strict=True)
    model.to(device=device, dtype=torch.bfloat16).eval()

    order = sorted(range(len(items)), key=lambda i: len(items[i][1].input_ids))
    bs = 96
    scale = weight / temp
    for s0 in range(0, len(order), bs):
        idxs = order[s0 : s0 + bs]
        batch = collate_encoded([items[i][1] for i in idxs], pad_id=pad_id)
        bg = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(
                bg["input_ids"],
                bg["attention_mask"],
                bg["seg_ids"],
                bg["profile_ids"],
                bg["span_start"],
                bg["span_end"],
                bg["cand_pos"],
                bg["cand_prior"],
                bg["cand_ok"],
                bg["pos_ids"],
                bg["cand_ids"],
            )
        lg_np = logits.detach().float().cpu().numpy()
        for bi, it_i in enumerate(idxs):
            r_idx, _, lb_meta = items[it_i]
            for lb_i, o0, k, forms in lb_meta:
                sl = lg_np[bi, o0 : o0 + k]
                # Center logits per span before weighted accumulation so scale differences never drift
                sl = sl - float(np.max(sl))
                d = acc_logits.setdefault((r_idx, lb_i), {})
                for form, val in zip(forms, sl.tolist(), strict=True):
                    d[form] = d.get(form, 0.0) + scale * val
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    console.print(f"  Scored {backbone} ({len(items):,} rows) in {time.time() - t0:.1f}s")


def main() -> None:
    t0 = time.time()
    rng = random.Random(20261102)
    by_stream: dict[str, list[dict]] = {}
    with SRC_TRAIN.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            by_stream.setdefault(r.get("stream", ""), []).append(r)

    rows: list[dict] = []
    for st, lst in by_stream.items():
        if st in KEEP_ALL_STREAMS:
            rows.extend(lst)
        elif st in SAMPLE_CAPS:
            rng.shuffle(lst)
            rows.extend(lst[: SAMPLE_CAPS[st]])
    rng.shuffle(rows)
    console.print(
        f"[bold]Selected {len(rows):,} KD rows[/bold] across {len(by_stream)} streams | "
        f"{dict(Counter(r.get('stream', '') for r in rows).most_common(10))}"
    )

    store = CandidateStore(STORE)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    acc_logits: dict[tuple[int, int], dict[str, float]] = {}

    # Teachers 0 & 1 share the identical 102,400-vocab ModernBERT tokenizer -> encode once!
    console.print("Encoding rows for ModernBERT + ruri-v3 teachers...")
    mb_items, mb_pad = _encode_rows(rows, TEACHERS[0][0], store)
    _score_teacher(*TEACHERS[0], mb_items, mb_pad, acc_logits, device)
    _score_teacher(*TEACHERS[1], mb_items, mb_pad, acc_logits, device)
    del mb_items
    gc.collect()

    # Teacher 2: Waseda RoBERTa-Large 355M (32k SentencePiece tokenizer)
    console.print("Encoding rows for Waseda RoBERTa-Large teacher...")
    rob_items, rob_pad = _encode_rows(rows, TEACHERS[2][0], store)
    _score_teacher(*TEACHERS[2], rob_items, rob_pad, acc_logits, device)
    del rob_items
    gc.collect()

    kd_temp = 2.0
    n_soft = 0
    with DST_KD.open("w", encoding="utf-8") as f:
        for r_idx, r in enumerate(rows):
            if r.get("stream", "") not in HARD_ONLY_STREAMS:
                new_labels = []
                for lb_i, lb in enumerate(r["labels"]):
                    d = acc_logits.get((r_idx, lb_i))
                    if d and len(d) >= 2:
                        forms = list(d.keys())
                        vals = torch.tensor([d[fm] / kd_temp for fm in forms], dtype=torch.float32)
                        probs = F.softmax(vals, dim=0).tolist()
                        soft = {fm: round(p, 5) for fm, p in zip(forms, probs, strict=True)}
                        new_labels.append({**lb, "soft": soft, "w_soft": 0.60, "w_hard": 0.40})
                        n_soft += 1
                    else:
                        new_labels.append(lb)
                r = {**r, "labels": new_labels}
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    console.print(
        f"[bold green]Wrote {DST_KD.name}[/bold green] ({len(rows):,} rows, {n_soft:,} soft-distilled spans) "
        f"in {(time.time() - t0)/60:.1f} min!"
    )


if __name__ == "__main__":
    main()
