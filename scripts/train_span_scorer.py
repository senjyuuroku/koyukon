"""Train the Bidirectional Gloss-Aware Lattice-Span Scorer (ModernBERT-ja-130m/310m).

Features:
  - Zero-initialized residual head so step 0 == exact corpus count prior.
  - Optional v6 candidate isolation + span-anchored position_ids (`--isolate-cands`).
  - Grouped focal cross-entropy + opposite-sense pair margin loss + optional KD soft targets.
  - 0.3 per-span prior dropout so the encoder learns deep contextual disambiguation.
  - Differential learning rates + optional LLRD (`--llrd`), exact cosine warmup, BF16, FP32 EMA.
  - Parallel CPU pre-encoding with content-hashed on-disk cache.
  - Live WebUI telemetry + full evaluation across all 4 benchmarks & 17 profile cases.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import random
import re
import shutil
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rich.console import Console
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoTokenizer

from seiji_seikana.eval.metrics import BenchmarkExample, evaluate_predictions, load_benchmark
from seiji_seikana.eval.telemetry import append_metric, record_benchmark, reset_metrics, set_status
from seiji_seikana.models.candidates import CandidateStore
from seiji_seikana.models.span_scorer import (
    DEFAULT_BACKBONE,
    MAX_SPANS,
    LatticeSpanScorer,
    encode,
    predict_batch,
    profile_from_dict,
)
from seiji_seikana.orthography.profile import PROFILE_STANDARD
from seiji_seikana.orthography.symbolic import build_lattice

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
BENCH_DIR = REPO_ROOT / "data" / "benchmark"


# ---- Parallel CPU pre-encoding ----
_E_TOK = None
_E_STORE = None
_E_MAX_CANDS = 6
_E_LABELED_ONLY = False


def _init_enc_worker(backbone: str, store_path: str, max_cands: int, labeled_only: bool) -> None:
    global _E_TOK, _E_STORE, _E_MAX_CANDS, _E_LABELED_ONLY
    _E_TOK = AutoTokenizer.from_pretrained(backbone)
    _E_STORE = CandidateStore(Path(store_path))
    _E_MAX_CANDS = max_cands
    _E_LABELED_ONLY = labeled_only


def _pack_records(records: list[dict]) -> dict[str, np.ndarray]:
    """Pack a worker chunk of encoded dicts into compact flat typed NumPy arrays."""
    def _cat(xs, dt):
        return np.fromiter((v for x in xs for v in x), dtype=dt)

    d: dict[str, np.ndarray] = {
        "tok_n": np.array([len(r["input_ids"]) for r in records], dtype=np.int32),
        "cand_n": np.array([r["n_cands"] for r in records], dtype=np.int32),
        "span_n": np.array([len(r["span_lens"]) for r in records], dtype=np.int32),
        "lab_n": np.array([len(r["labels"]) for r in records], dtype=np.int32),
        "pair_n": np.array([len(r["pairs"]) for r in records], dtype=np.int32),
    }
    for k, dt in (
        ("input_ids", np.int32),
        ("seg_ids", np.uint8),
        ("pos_ids", np.int16),
        ("cand_ids", np.uint8),
        ("span_start", np.int16),
        ("span_end", np.int16),
        ("cand_pos", np.int16),
        ("cand_prior", np.float32),
        ("cand_ok", np.bool_),
    ):
        d[k] = _cat((r[k] for r in records), dt)
    d["span_len"] = _cat((r["span_lens"] for r in records), np.uint8)
    d["span_first"] = _cat((r["span_offsets"] for r in records), np.int16)
    labs = [lb for r in records for lb in r["labels"]]
    d["lab_span"] = np.array([lb[0] for lb in labs], dtype=np.uint8)
    d["lab_gold"] = np.array([lb[1] for lb in labs], dtype=np.int8)
    d["lab_wh"] = np.array([lb[3] for lb in labs], dtype=np.float32)
    d["lab_ws"] = np.array([lb[4] for lb in labs], dtype=np.float32)
    so: list[int] = []
    soft: list[float] = []
    for lb in labs:
        if lb[2] is None:
            so.append(-1)
        else:
            so.append(len(soft))
            soft.extend(lb[2])
    d["lab_soft_off"] = np.array(so, dtype=np.int64)
    d["soft"] = np.array(soft, dtype=np.float32)
    d["pairs"] = np.array([p for r in records for p in r["pairs"]], dtype=np.int16).reshape(-1, 4)
    d["profile"] = np.array([r["profile"] for r in records], dtype=np.uint8).reshape(-1, 4)
    d["stream"] = np.array([r["stream"] for r in records], dtype="U32")
    return d


def _encode_chunk(rows: list[dict]) -> dict[str, np.ndarray]:
    """Encode raw span JSONL rows into compact columnar NumPy arrays."""
    out: list[dict] = []
    for r in rows:
        prof = profile_from_dict(r["profile"])
        spans = build_lattice(r["modern"], prof)
        force_forms = {int(lb["amb_idx"]): lb["gold_form"] for lb in r["labels"]}
        only_spans = set(force_forms) if _E_LABELED_ONLY else None
        enc = encode(
            r["modern"],
            spans,
            prof,
            _E_STORE,
            _E_TOK,
            max_cands=_E_MAX_CANDS,
            max_len=510,
            force_forms=force_forms,
            only_spans=only_spans,
        )
        if not enc.cands:
            continue

        if _E_LABELED_ONLY:
            n_amb = min(sum(1 for s in spans if s.is_ambiguous), MAX_SPANS - 1)
            kept = [a for a in sorted(force_forms) if a < n_amb][: len(enc.cands)]
            local_of = {a: j for j, a in enumerate(kept)}
        else:
            local_of = {j: j for j in range(len(enc.cands))}

        # Map each encoded span to exact candidate offset inside enc.cand_pos
        n_cands = len(enc.cand_pos)
        span_offsets: list[int] = []
        off = 0
        for cs in enc.cands:
            span_offsets.append(off)
            off += len(cs)

        # Build hard targets & optional soft targets per scored span
        label_entries: list[tuple[int, int, list[float] | None, float, float]] = []
        span_gold_form: dict[int, str] = {}
        for lb in r["labels"]:
            a_idx = int(lb["amb_idx"])
            j_loc = local_of.get(a_idx)
            if j_loc is None:
                continue
            cs = enc.cands[j_loc]
            gold_form = lb["gold_form"]
            g_local = -1
            for ci, c in enumerate(cs):
                if c.form == gold_form:
                    g_local = ci
                    break
            soft_dict = lb.get("soft")
            soft_vec: list[float] | None = None
            w_soft = float(lb.get("w_soft", 0.0))
            if soft_dict and w_soft > 0.0:
                soft_vec = [float(soft_dict.get(c.form, 0.0)) for c in cs]
                s_sum = sum(soft_vec)
                if s_sum > 1e-8:
                    soft_vec = [v / s_sum for v in soft_vec]
                else:
                    soft_vec = None
                    w_soft = 0.0

            w_hard = float(lb.get("w_hard", 1.0 if g_local >= 0 else 0.0))
            if g_local < 0 and soft_vec is None:
                continue
            if g_local >= 0:
                span_gold_form[a_idx] = gold_form
            label_entries.append((j_loc, g_local, soft_vec, w_hard, w_soft))

        if not label_entries:
            continue

        # Resolve opposite-sense pair candidate local indices
        pair_quads: list[tuple[int, int, int, int]] = []
        for p in r.get("pairs", []):
            if len(p) != 2:
                continue
            i0, i1 = int(p[0]), int(p[1])
            if i0 not in span_gold_form or i1 not in span_gold_form:
                continue
            f0, f1 = span_gold_form[i0], span_gold_form[i1]
            if f0 == f1:
                continue
            j0, j1 = local_of[i0], local_of[i1]
            cs0, cs1 = enc.cands[j0], enc.cands[j1]
            g0 = next((k for k, c in enumerate(cs0) if c.form == f0), -1)
            r0 = next((k for k, c in enumerate(cs0) if c.form == f1), -1)
            g1 = next((k for k, c in enumerate(cs1) if c.form == f1), -1)
            r1 = next((k for k, c in enumerate(cs1) if c.form == f0), -1)
            if min(g0, r0, g1, r1) >= 0:
                pair_quads.append(
                    (
                        span_offsets[j0] + g0,
                        span_offsets[j0] + r0,
                        span_offsets[j1] + g1,
                        span_offsets[j1] + r1,
                    )
                )

        out.append(
            {
                "input_ids": enc.input_ids,
                "seg_ids": enc.seg_ids,
                "pos_ids": enc.pos_ids,
                "cand_ids": enc.cand_ids,
                "profile": enc.profile,
                "span_start": enc.span_start,
                "span_end": enc.span_end,
                "cand_pos": enc.cand_pos,
                "cand_span": enc.cand_span,
                "cand_prior": enc.cand_prior,
                "cand_ok": enc.cand_ok,
                "span_lens": [len(cs) for cs in enc.cands],
                "span_offsets": span_offsets,
                "n_cands": n_cands,
                "labels": label_entries,
                "pairs": pair_quads,
                "stream": r.get("stream", ""),
            }
        )
    return _pack_records(out)


def _encode_cache_key(
    jsonl_path: Path, store_path: Path, backbone: str, max_cands: int, labeled_only: bool
) -> str:
    st_store = store_path.stat()
    st_jsonl = jsonl_path.stat()
    tok_key = (
        "sbintuitions/modernbert-ja-102k"
        if backbone.startswith("sbintuitions/modernbert-ja-")
        else backbone
    )
    payload = json.dumps(
        [
            st_store.st_size,
            st_store.st_mtime_ns,
            st_jsonl.st_size,
            st_jsonl.st_mtime_ns,
            tok_key,
            max_cands,
            "v8_col_iso" if labeled_only else "v8_col_full",
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def _n_enc_workers() -> int:
    try:
        with open("/proc/meminfo", encoding="utf-8") as f:
            avail_gb = next(int(l.split()[1]) for l in f if l.startswith("MemAvailable")) / (1024 * 1024)
        return max(2, min(6, (os.cpu_count() or 2) - 2, int((avail_gb - 2.5) / 0.45)))
    except (OSError, StopIteration, ValueError):
        return min(2, mp.cpu_count())


def _iter_jsonl_chunks(jsonl_path: Path, chunk_size: int = 1000):
    buf: list[dict] = []
    with jsonl_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            buf.append(json.loads(line))
            if len(buf) >= chunk_size:
                yield buf
                buf = []
    if buf:
        yield buf


def load_or_encode(
    jsonl_path: Path,
    backbone: str,
    store_path: Path,
    max_cands: int,
    labeled_only: bool = False,
    rebuild: bool = False,
) -> dict[str, np.ndarray]:
    """Load or build a compact memory-mapped `.npy` columnar cache (~0.35 GB vs 3.7 GB heap!)."""
    cache_key = _encode_cache_key(jsonl_path, store_path, backbone, max_cands, labeled_only)
    cache_dir = jsonl_path.with_name(f"{jsonl_path.stem}.{cache_key}.enc_col")
    marker = cache_dir / "_READY"
    if marker.exists() and not rebuild:
        console.print(f"Memory-mapping compact columnar cache from {cache_dir}...")
        return {p.stem: np.load(p, mmap_mode="r") for p in sorted(cache_dir.glob("*.npy"))}

    t0 = time.time()
    n_workers = _n_enc_workers()
    console.print(
        f"Streaming & pre-encoding {jsonl_path.name} across {n_workers} spawned workers "
        f"(labeled_only={labeled_only}, compact columnar mode)..."
    )
    parts: list[dict[str, np.ndarray]] = []
    total_rows = 0
    ctx = mp.get_context("spawn")
    with ctx.Pool(
        n_workers,
        initializer=_init_enc_worker,
        initargs=(backbone, str(store_path), max_cands, labeled_only),
    ) as pool:
        def _gen():
            nonlocal total_rows
            for ch in _iter_jsonl_chunks(jsonl_path, chunk_size=1000):
                total_rows += len(ch)
                yield ch

        for res in pool.imap_unordered(_encode_chunk, _gen(), chunksize=1):
            if len(res["tok_n"]) > 0:
                parts.append(res)

    tmp_dir = cache_dir.with_name(cache_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    base = np.cumsum([0] + [len(p["soft"]) for p in parts[:-1]], dtype=np.int64)
    merged: dict[str, np.ndarray] = {
        k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "lab_soft_off"
    }
    merged["lab_soft_off"] = np.concatenate(
        [np.where(p["lab_soft_off"] >= 0, p["lab_soft_off"] + b, -1) for p, b in zip(parts, base)]
    )
    for k in ("tok", "cand", "span", "lab", "pair"):
        counts_arr = merged.pop(f"{k}_n")
        merged[f"{k}_off"] = np.concatenate([[0], np.cumsum(counts_arr, dtype=np.int64)])

    n_enc = len(merged["tok_off"]) - 1
    for k, v in merged.items():
        np.save(tmp_dir / f"{k}.npy", v)
    (tmp_dir / "_READY").write_text(cache_key, encoding="utf-8")
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    tmp_dir.rename(cache_dir)
    del parts, merged
    console.print(
        f"[green]Encoded {n_enc:,}/{total_rows:,} rows in {time.time() - t0:.1f}s -> {cache_dir}[/green]"
    )
    return {p.stem: np.load(p, mmap_mode="r") for p in sorted(cache_dir.glob("*.npy"))}


def grouped_log_softmax(x: torch.Tensor, g: torch.Tensor, n: int) -> torch.Tensor:
    """Numerically stable log-softmax over flattened candidate logits grouped by span id `g`."""
    x = x.float()
    m = torch.full((n,), -torch.inf, device=x.device).scatter_reduce(0, g, x, "amax", include_self=False)
    z = torch.zeros(n, device=x.device).scatter_add(0, g, (x - m[g]).exp())
    return x - m[g] - z.clamp_min(1e-30).log()[g]


def span_loss(
    x: torch.Tensor,
    ok: torch.Tensor,
    g: torch.Tensor,
    n: int,
    hard: torch.Tensor,
    soft: torch.Tensor,
    w_hard: torch.Tensor,
    w_soft: torch.Tensor,
    pairs: torch.Tensor,
    *,
    gamma: float = 1.5,
    eps: float = 0.05,
    lam_kd: float = 0.5,
    lam_pair: float = 0.1,
    margin: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    def per(v: torch.Tensor) -> torch.Tensor:
        return torch.zeros(n, device=x.device, dtype=torch.float32).scatter_add(0, g, v)

    logp = grouped_log_softmax(x, g, n)
    ok_f = ok.float()
    n_ok = per(ok_f).clamp_min(1.0)
    target = (1.0 - eps) * hard + eps * ok_f / n_ok[g]
    p_gold = per(hard * logp.exp()).clamp(0.0, 1.0)
    focal = (1.0 - p_gold) ** gamma

    l_hard = (w_hard * focal * per(-target * logp)).sum() / w_hard.sum().clamp_min(1.0)
    # Branchless KD loss (zero CPU-GPU sync when w_soft is all zeros!)
    l_kd = (
        w_soft * per(soft * (soft.clamp_min(1e-8).log() - logp))
    ).sum() / w_soft.sum().clamp_min(1.0)

    l_pair = x.new_zeros(())
    if pairs.numel() > 0:
        a, b, c, d = pairs.unbind(1)
        l_pair = F.softplus(margin - (x[a] - x[b]) - (x[c] - x[d])).mean()

    total = l_hard + lam_kd * l_kd + lam_pair * l_pair
    return total, l_hard.detach(), l_pair.detach()


def build_batch(
    records: list[dict],
    pad_id: int,
    prior_dropout: float,
    rng: random.Random,
) -> dict[str, torch.Tensor]:
    bsz = len(records)
    max_t = max(len(r["input_ids"]) for r in records)
    max_c = max(r["n_cands"] for r in records)

    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_t), dtype=torch.long)
    seg_ids = torch.zeros((bsz, max_t), dtype=torch.long)
    pos_ids = torch.zeros((bsz, max_t), dtype=torch.long)
    cand_ids = torch.zeros((bsz, max_t), dtype=torch.long)
    prof_ids = torch.zeros((bsz, 4), dtype=torch.long)

    span_start = torch.zeros((bsz, max_c), dtype=torch.long)
    span_end = torch.zeros((bsz, max_c), dtype=torch.long)
    cand_pos = torch.zeros((bsz, max_c), dtype=torch.long)
    cand_prior = torch.zeros((bsz, max_c), dtype=torch.float32)
    cand_ok = torch.zeros((bsz, max_c), dtype=torch.bool)

    # Flattened labeled-span targets across the batch
    flat_b: list[int] = []
    flat_c: list[int] = []
    flat_g: list[int] = []
    flat_ok: list[bool] = []
    flat_hard: list[float] = []
    flat_soft: list[float] = []
    span_w_hard: list[float] = []
    span_w_soft: list[float] = []
    pair_rows: list[tuple[int, int, int, int]] = []

    g_idx = 0
    for b, r in enumerate(records):
        t = len(r["input_ids"])
        c = r["n_cands"]
        input_ids[b, :t] = torch.tensor(r["input_ids"], dtype=torch.long)
        attention_mask[b, :t] = 1
        seg_ids[b, :t] = torch.tensor(r["seg_ids"], dtype=torch.long)
        pos_ids[b, :t] = torch.tensor(r["pos_ids"], dtype=torch.long)
        cand_ids[b, :t] = torch.tensor(r["cand_ids"], dtype=torch.long)
        prof_ids[b] = torch.tensor(r["profile"], dtype=torch.long)

        span_start[b, :c] = torch.tensor(r["span_start"], dtype=torch.long)
        span_end[b, :c] = torch.tensor(r["span_end"], dtype=torch.long)
        cand_pos[b, :c] = torch.tensor(r["cand_pos"], dtype=torch.long)
        priors = list(r["cand_prior"])
        oks = r["cand_ok"]

        # Apply per-span prior dropout during training (replace non-null priors with uniform!)
        if prior_dropout > 0.0:
            for sp_off, sp_len in zip(r["span_offsets"], r["span_lens"], strict=True):
                if rng.random() < prior_dropout and sp_len > 1:
                    n_allowed = max(sum(1 for k in range(sp_len - 1) if oks[sp_off + k]), 1)
                    unif = -math.log(n_allowed)
                    for k in range(sp_len - 1):
                        priors[sp_off + k] = unif

        cand_prior[b, :c] = torch.tensor(priors, dtype=torch.float32)
        cand_ok[b, :c] = torch.tensor(oks, dtype=torch.bool)

        # Map (b, local_flat_c) -> flat_idx in labeled candidate array for pair loss
        local_to_flat: dict[int, int] = {}
        for local_sp, g_local, soft_vec, wh, ws in r["labels"]:
            sp_off = r["span_offsets"][local_sp]
            sp_len = r["span_lens"][local_sp]
            span_w_hard.append(wh)
            span_w_soft.append(ws)
            for k in range(sp_len):
                flat_idx = len(flat_b)
                local_to_flat[sp_off + k] = flat_idx
                flat_b.append(b)
                flat_c.append(sp_off + k)
                flat_g.append(g_idx)
                flat_ok.append(oks[sp_off + k])
                flat_hard.append(1.0 if k == g_local else 0.0)
                flat_soft.append(soft_vec[k] if soft_vec is not None else 0.0)
            g_idx += 1

        for a, b_, c_, d in r["pairs"]:
            if a in local_to_flat and b_ in local_to_flat and c_ in local_to_flat and d in local_to_flat:
                pair_rows.append(
                    (local_to_flat[a], local_to_flat[b_], local_to_flat[c_], local_to_flat[d])
                )

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "seg_ids": seg_ids,
        "pos_ids": pos_ids,
        "cand_ids": cand_ids,
        "profile_ids": prof_ids,
        "span_start": span_start,
        "span_end": span_end,
        "cand_pos": cand_pos,
        "cand_prior": cand_prior,
        "cand_ok": cand_ok,
        "flat_b": torch.tensor(flat_b, dtype=torch.long),
        "flat_c": torch.tensor(flat_c, dtype=torch.long),
        "flat_g": torch.tensor(flat_g, dtype=torch.long),
        "flat_ok": torch.tensor(flat_ok, dtype=torch.bool),
        "flat_hard": torch.tensor(flat_hard, dtype=torch.float32),
        "flat_soft": torch.tensor(flat_soft, dtype=torch.float32),
        "w_hard": torch.tensor(span_w_hard, dtype=torch.float32),
        "w_soft": torch.tensor(span_w_soft, dtype=torch.float32),
        "n_spans": torch.tensor(g_idx, dtype=torch.long),
        "pairs": (
            torch.tensor(pair_rows, dtype=torch.long)
            if pair_rows
            else torch.zeros((0, 4), dtype=torch.long)
        ),
    }


def _ragged(off: np.ndarray, idx: np.ndarray):
    s = off[idx]
    n = off[idx + 1] - s
    cum = np.cumsum(n) - n
    tot = int(n.sum())
    if tot == 0:
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, cum
    row = np.repeat(np.arange(len(idx), dtype=np.int64), n)
    col = np.arange(tot, dtype=np.int64) - np.repeat(cum, n)
    return row, col, np.repeat(s, n) + col, cum


def collate_col(
    D: dict[str, np.ndarray],
    idx: np.ndarray,
    pad_id: int,
    prior_dropout: float = 0.0,
    rng: np.random.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """Vectorized bit-exact columnar collate (~165k docs/s, zero Python list overhead)."""
    B = len(idx)
    tr, tc, ts, _ = _ragged(D["tok_off"], idx)
    cr, cc, cs, _ = _ragged(D["cand_off"], idx)
    max_t = int(tc.max()) + 1 if len(tc) else 1
    max_c = int(cc.max()) + 1 if len(cc) else 1

    def tokpad(key: str, fill: int = 0) -> np.ndarray:
        a = np.full((B, max_t), fill, dtype=np.int64)
        a[tr, tc] = D[key][ts]
        return a

    def candpad(vals: np.ndarray, dt) -> np.ndarray:
        a = np.zeros((B, max_c), dtype=dt)
        if len(cr):
            a[cr, cc] = vals
        return a

    att = np.zeros((B, max_t), dtype=np.int64)
    att[tr, tc] = 1
    ok_flat = D["cand_ok"][cs]
    prior = D["cand_prior"][cs].astype(np.float32, copy=True)
    _, _, ss, scum = _ragged(D["span_off"], idx)
    slen = D["span_len"][ss].astype(np.int64)
    sfirst = D["span_first"][ss].astype(np.int64)
    if prior_dropout > 0.0 and len(slen) > 0:
        if rng is None:
            rng = np.random.default_rng(0)
        nS = len(slen)
        gsp = np.repeat(np.arange(nS, dtype=np.int64), slen)
        kpos = np.arange(len(gsp), dtype=np.int64) - np.repeat(np.cumsum(slen) - slen, slen)
        nonlast = kpos < (np.repeat(slen, slen) - 1)
        drop = (rng.random(nS) < prior_dropout) & (slen > 1)
        n_all = np.maximum(np.bincount(gsp, weights=(ok_flat & nonlast), minlength=nS), 1.0)
        prior = np.where(drop[gsp] & nonlast, (-np.log(n_all))[gsp].astype(np.float32), prior)

    cand_ok = candpad(ok_flat, np.bool_)
    lr, _, ls, _ = _ragged(D["lab_off"], idx)
    nL = len(ls)
    if nL > 0:
        gs = scum[lr] + D["lab_span"][ls].astype(np.int64)
        k = slen[gs]
        first = sfirst[gs]
        tot = int(k.sum())
        kp = np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(k) - k, k)
        flat_b = np.repeat(lr, k)
        flat_c = np.repeat(first, k) + kp
        flat_g = np.repeat(np.arange(nL, dtype=np.int64), k)
        flat_ok = cand_ok[flat_b, flat_c]
        flat_hard = (kp == np.repeat(D["lab_gold"][ls].astype(np.int64), k)).astype(np.float32)
        so = np.repeat(D["lab_soft_off"][ls], k)
        flat_soft = np.zeros(tot, dtype=np.float32)
        m = so >= 0
        if m.any():
            flat_soft[m] = D["soft"][so[m] + kp[m]]
        w_hard = D["lab_wh"][ls].astype(np.float32, copy=False)
        w_soft = D["lab_ws"][ls].astype(np.float32, copy=False)
    else:
        flat_b = np.empty(0, dtype=np.int64)
        flat_c = np.empty(0, dtype=np.int64)
        flat_g = np.empty(0, dtype=np.int64)
        flat_ok = np.empty(0, dtype=np.bool_)
        flat_hard = np.empty(0, dtype=np.float32)
        flat_soft = np.empty(0, dtype=np.float32)
        w_hard = np.empty(0, dtype=np.float32)
        w_soft = np.empty(0, dtype=np.float32)

    pr, _, ps, _ = _ragged(D["pair_off"], idx)
    pairs = np.zeros((0, 4), dtype=np.int64)
    if len(ps) > 0 and nL > 0:
        lut = np.full((B, max_c), -1, dtype=np.int64)
        lut[flat_b, flat_c] = np.arange(len(flat_b), dtype=np.int64)
        q = lut[pr[:, None], D["pairs"][ps].astype(np.int64)]
        pairs = q[(q >= 0).all(axis=1)]

    out_np = {
        "input_ids": tokpad("input_ids", pad_id),
        "attention_mask": att,
        "seg_ids": tokpad("seg_ids"),
        "pos_ids": tokpad("pos_ids"),
        "cand_ids": tokpad("cand_ids"),
        "profile_ids": D["profile"][idx].astype(np.int64),
        "span_start": candpad(D["span_start"][cs], np.int64),
        "span_end": candpad(D["span_end"][cs], np.int64),
        "cand_pos": candpad(D["cand_pos"][cs], np.int64),
        "cand_prior": candpad(prior, np.float32),
        "cand_ok": cand_ok,
        "flat_b": flat_b,
        "flat_c": flat_c,
        "flat_g": flat_g,
        "flat_ok": flat_ok,
        "flat_hard": flat_hard,
        "flat_soft": flat_soft,
        "w_hard": w_hard,
        "w_soft": w_soft,
        "pairs": pairs,
    }
    out = {k_: torch.from_numpy(np.ascontiguousarray(v)) for k_, v in out_np.items()}
    out["n_spans"] = torch.tensor(nL, dtype=torch.long)
    return out


@torch.no_grad()
def evaluate_dev(
    model: LatticeSpanScorer,
    dev_data: dict[str, np.ndarray],
    dev_order: np.ndarray,
    pad_id: int,
    device: torch.device,
    batch_size: int = 64,
    gamma: float = 1.5,
) -> tuple[float, float, dict[str, float]]:
    """Compute dev loss and exact span accuracy overall + per stream (columnar)."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_spans = 0
    hard_spans = 0
    correct_spans = 0
    stream_ok: dict[str, int] = defaultdict(int)
    stream_tot: dict[str, int] = defaultdict(int)

    lab_off = dev_data["lab_off"]
    span_off = dev_data["span_off"]
    span_first = dev_data["span_first"]
    span_len = dev_data["span_len"]
    lab_span = dev_data["lab_span"]
    lab_gold = dev_data["lab_gold"]
    lab_wh = dev_data["lab_wh"]
    streams = dev_data["stream"]

    for start in range(0, len(dev_order), batch_size):
        idx = dev_order[start : start + batch_size]
        batch = collate_col(dev_data, idx, pad_id=pad_id, prior_dropout=0.0)
        n_sp = int(batch["n_spans"].item())
        if n_sp == 0:
            continue
        tb = {k: v.to(device) for k, v in batch.items() if k != "n_spans"}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(
                tb["input_ids"],
                tb["attention_mask"],
                tb["seg_ids"],
                tb["profile_ids"],
                tb["span_start"],
                tb["span_end"],
                tb["cand_pos"],
                tb["cand_prior"],
                tb["cand_ok"],
                tb["pos_ids"],
                tb["cand_ids"],
            )
        x = logits[tb["flat_b"], tb["flat_c"]]
        loss, _, _ = span_loss(
            x,
            tb["flat_ok"],
            tb["flat_g"],
            n_sp,
            tb["flat_hard"],
            tb["flat_soft"],
            tb["w_hard"],
            tb["w_soft"],
            tb["pairs"],
            gamma=gamma,
        )
        total_loss += loss.item() * n_sp
        total_spans += n_sp

        logits_cpu = logits.float().cpu()
        for b, r_idx in enumerate(idx):
            st = str(streams[r_idx])
            l0, l1 = int(lab_off[r_idx]), int(lab_off[r_idx + 1])
            s0 = int(span_off[r_idx])
            for li in range(l0, l1):
                g_local = int(lab_gold[li])
                if g_local < 0 or float(lab_wh[li]) <= 0.0:
                    continue
                sp_i = s0 + int(lab_span[li])
                off = int(span_first[sp_i])
                ln = int(span_len[sp_i])
                pred_local = int(torch.argmax(logits_cpu[b, off : off + ln]).item())
                hit = int(pred_local == g_local)
                correct_spans += hit
                hard_spans += 1
                stream_ok[st] += hit
                stream_tot[st] += 1

    model.train(was_training)
    by_stream = {k: stream_ok[k] / max(stream_tot[k], 1) for k in sorted(stream_tot)}
    return total_loss / max(total_spans, 1), correct_spans / max(hard_spans, 1), by_stream


def run_full_benchmarks(
    model: LatticeSpanScorer,
    tok,
    store: CandidateStore,
    device: torch.device,
    label: str,
    record: bool = True,
) -> None:
    model.eval()
    eval_sets = [
        ("gold_v1", BENCH_DIR / "gold_v1.jsonl"),
        ("gold_v2_hard", BENCH_DIR / "gold_v2_hard.jsonl"),
        ("gold_v3_ultimate", BENCH_DIR / "gold_v3_ultimate.jsonl"),
        ("gold_v4_web", BENCH_DIR / "gold_v4_web.jsonl"),
        ("gold_v5_wild", BENCH_DIR / "gold_v5_wild.jsonl"),
        ("aozora_twins_test", PROC_DIR / "aozora_twins_test.jsonl"),
    ]
    console.print(f"\n[bold cyan]=== Full Benchmark Evaluation: {label} ===[/bold cyan]")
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
        t0 = time.time()
        outs = predict_batch(
            model,
            [ex.modern for ex in examples],
            PROFILE_STANDARD,
            store,
            tok,
            device=device,
            batch_size=64,
        )
        elapsed = time.time() - t0
        preds = [o.output for o in outs]
        rep = evaluate_predictions(examples, preds)
        om = rep.overall
        console.print(
            f"  {name:18s}: exact={om.exact_acc:.2%} ({om.exact_matches}/{om.total}) "
            f"| char={om.char_acc:.2%} | CER={om.cer:.2%} | RT={om.roundtrip_rate:.2%} "
            f"| {1000 * elapsed / len(examples):.2f} ms/sent"
        )
        if record:
            record_benchmark(model=label, dataset=name, report=rep)
        if name == "gold_v3_ultimate":
            console.print("    gold_v3_ultimate breakdown:")
            for cat, cm in sorted(rep.by_category.items()):
                console.print(f"      {cat:22s}: {cm.exact_matches:2d}/{cm.total:2d} ({cm.exact_acc:.1%})")

    # Multi-profile 17/17 test!
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from eval_profiles import PROFILE_TEST_CASES

    prof_ok = 0
    for tc in PROFILE_TEST_CASES:
        pred = predict_batch(model, [tc.modern], tc.profile, store, tok, device=device, batch_size=1)[0].output
        if pred == tc.expected:
            prof_ok += 1
        else:
            console.print(f"  [red]PROFILE MISS {tc.id} ({tc.mode})[/red]: GOLD={tc.expected} | PRED={pred}")
    console.print(f"  [bold]Profile obedience ({label}): {prof_ok}/{len(PROFILE_TEST_CASES)}[/bold]")


class _FP8DynamicLinearFn(torch.autograd.Function):
    """Blackwell sm_120 rowwise-FP8 (e4m3fn) forward & dX backward with exact BF16 dW."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
        orig_shape = x.shape
        x2 = x.reshape(-1, orig_shape[-1])
        x_scale = (x2.abs().amax(dim=-1, keepdim=True).float() / 448.0).clamp_min(1e-12)
        w_scale = (w.abs().amax(dim=-1, keepdim=True).float() / 448.0).clamp_min(1e-12)
        x_q = (x2.float() / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_q = (w.float() / w_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        y = torch._scaled_mm(
            x_q, w_q.t(), scale_a=x_scale, scale_b=w_scale.t(), out_dtype=torch.bfloat16
        )
        if bias is not None:
            y = y + bias.to(torch.bfloat16)
        ctx.save_for_backward(x2, w)
        ctx.has_bias = bias is not None
        return y.reshape(*orig_shape[:-1], w.shape[0])

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x2, w = ctx.saved_tensors
        g2 = grad_out.reshape(-1, w.shape[0])
        g_scale = (g2.abs().amax(dim=-1, keepdim=True).float() / 448.0).clamp_min(1e-12)
        wt = w.t().contiguous()
        wt_scale = (wt.abs().amax(dim=-1, keepdim=True).float() / 448.0).clamp_min(1e-12)
        g_q = (g2.float() / g_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        wt_q = (wt.float() / wt_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        dx = torch._scaled_mm(
            g_q, wt_q.t(), scale_a=g_scale, scale_b=wt_scale.t(), out_dtype=torch.bfloat16
        )
        dw = g2.to(torch.bfloat16).t() @ x2.to(torch.bfloat16)
        db = g2.sum(dim=0) if ctx.has_bias else None
        return dx.reshape(*grad_out.shape[:-1], w.shape[1]), dw.to(w.dtype), db


class _FP8Linear(nn.Module):
    def __init__(self, lin: nn.Linear) -> None:
        super().__init__()
        self.weight = lin.weight
        self.bias = lin.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _FP8DynamicLinearFn.apply(x, self.weight, self.bias)


def _enable_encoder_fp8(mod: nn.Module) -> int:
    n = 0
    for name, child in list(mod.named_children()):
        if (
            isinstance(child, nn.Linear)
            and child.in_features >= 512
            and child.out_features >= 512
            and child.in_features % 16 == 0
            and child.out_features % 16 == 0
        ):
            setattr(mod, name, _FP8Linear(child))
            n += 1
        else:
            n += _enable_encoder_fp8(child)
    return n


def _build_param_groups(
    raw_model: LatticeSpanScorer,
    lr_encoder: float,
    lr_head: float,
    llrd: float,
) -> list[dict]:
    """Build optimizer param groups with optional layer-wise learning rate decay (LLRD)."""
    num_layers = int(raw_model.encoder.config.num_hidden_layers)
    layer_re = re.compile(r"^encoder\.(?:encoder\.layer|layers)\.(\d+)\.")
    buckets: dict[float, list[nn.Parameter]] = defaultdict(list)

    for name, param in raw_model.named_parameters():
        if not param.requires_grad:
            continue
        if not name.startswith("encoder."):
            base_lr = lr_head
        elif llrd == 1.0:
            base_lr = lr_encoder
        else:
            m = layer_re.match(name)
            if m is not None:
                layer_idx = int(m.group(1))
                base_lr = lr_encoder * (llrd ** (num_layers - 1 - layer_idx))
            elif name.startswith("encoder.embeddings."):
                base_lr = lr_encoder * (llrd**num_layers)
            else:
                base_lr = lr_encoder
        buckets[base_lr].append(param)

    return [
        {"params": params, "lr": base_lr, "base_lr": base_lr, "weight_decay": 0.01}
        for base_lr, params in buckets.items()
        if params
    ]


_FOCUS_STREAMS = {
    "aozora_unfiltered_v8",
    "aozora_unfiltered_v10",
    "imperial_diet_v9",
    "imperial_diet_v10",
    "wikisource_non_aozora_v9",
    "synth_dual_pair",
    "contrast_v8",
    "contrast_v9",
    "contrast_v10",
    "hard_mined_v11",
    "contrast_v11",
    "lattice_miss",
    "masked_dual_nat",
    "kyuji_shinkana",
}
_HALF_STREAMS = {"aozora_corpus"}


def _epoch_indices(
    D: dict[str, np.ndarray],
    seed: int,
    replay_frac: float,
) -> np.ndarray:
    n = len(D["tok_off"]) - 1
    all_idx = np.arange(n, dtype=np.int64)
    if replay_frac >= 1.0:
        return all_idx
    rng = np.random.default_rng(seed)
    streams = np.asarray(D["stream"])
    lab_off = np.asarray(D["lab_off"])
    soft_off = np.asarray(D["lab_soft_off"])
    # Check which docs carry any KD soft-label span
    has_soft = np.zeros(n, dtype=np.bool_)
    soft_pos = np.flatnonzero(soft_off >= 0)
    if len(soft_pos) > 0:
        doc_ids = np.searchsorted(lab_off[1:], soft_pos, side="right")
        has_soft[doc_ids] = True
    is_focus = np.isin(streams, list(_FOCUS_STREAMS)) | has_soft
    is_half = np.isin(streams, list(_HALF_STREAMS))
    probs = np.where(is_focus, 1.0, np.where(is_half, 0.5, replay_frac))
    return all_idx[rng.random(n) < probs]


def _make_token_batches_col(
    tok_lens: np.ndarray,
    indices: np.ndarray,
    max_tokens: int,
    max_micro_bs: int,
    seed: int,
) -> list[np.ndarray]:
    """Exact length-sorted token-budget batching with random tiebreak (<0.3% padding waste)."""
    rng = np.random.default_rng(seed)
    sub_lens = tok_lens[indices]
    tie = rng.random(len(indices))
    order = indices[np.lexsort((tie, sub_lens))]
    ord_lens = tok_lens[order]

    batches: list[np.ndarray] = []
    cur_start = 0
    cur_max = 0
    n = len(order)
    for pos in range(n):
        t = int(ord_lens[pos])
        cur_len = pos - cur_start
        nxt_max = max(cur_max, t)
        if cur_len > 0 and (nxt_max * (cur_len + 1) > max_tokens or cur_len >= max_micro_bs):
            batches.append(order[cur_start:pos])
            cur_start = pos
            cur_max = t
        else:
            cur_max = nxt_max
    if cur_start < n:
        batches.append(order[cur_start:n])
    perm = rng.permutation(len(batches))
    return [batches[i] for i in perm]


def _count_opt_steps_col(
    micro_batches: list[np.ndarray], lab_counts: np.ndarray, eff_bs: int
) -> int:
    steps = 0
    docs_in_step = 0
    for mb in micro_batches:
        if int(lab_counts[mb].sum()) == 0:
            continue
        docs_in_step += len(mb)
        if docs_in_step >= eff_bs:
            steps += 1
            docs_in_step = 0
    if docs_in_step > 0:
        steps += 1
    return steps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--train-file", type=Path, default=PROC_DIR / "span_train.jsonl")
    parser.add_argument("--dev-file", type=Path, default=PROC_DIR / "span_dev.jsonl")
    parser.add_argument("--store", type=Path, default=PROC_DIR / "candidate_store.sqlite")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "checkpoints" / "modernbert-span-v1")
    parser.add_argument("--label", default="ModernBERT-ja-130m Span Scorer v1")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eff-batch-size", type=int, default=128)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-micro-bs", type=int, default=64)
    parser.add_argument("--compile", action="store_true", default=True)
    parser.add_argument("--no-compile", dest="compile", action="store_false")
    parser.add_argument("--fp8", action="store_true", help="Use Blackwell rowwise FP8 Tensor Cores for encoder linears")
    parser.add_argument("--no-context-window", dest="context_window", action="store_false", default=True)
    parser.add_argument(
        "--isolate-cands",
        action="store_true",
        help="Enable v6 candidate isolation attention masks and span-anchored position_ids",
    )
    parser.add_argument("--lr-encoder", type=float, default=3e-5)
    parser.add_argument("--lr-head", type=float, default=2e-4)
    parser.add_argument("--llrd", type=float, default=1.0, help="Layer-wise LR decay across encoder layers (e.g. 0.90)")
    parser.add_argument("--focal-gamma", type=float, default=1.5, help="Focal loss gamma (0.0 disables focal weighting)")
    parser.add_argument("--prior-dropout", type=float, default=0.3)
    parser.add_argument("--lam-pair", type=float, default=0.1)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--max-cands", type=int, default=6)
    parser.add_argument(
        "--replay-frac",
        type=float,
        default=1.0,
        help="Subsample fraction per epoch for saturated streams (e.g. 0.25 for warm-start v8)",
    )
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument("--init-ckpt", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    tok = AutoTokenizer.from_pretrained(args.backbone)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    store = CandidateStore(args.store)

    train_data = load_or_encode(
        args.train_file,
        args.backbone,
        args.store,
        args.max_cands,
        labeled_only=args.isolate_cands,
        rebuild=args.rebuild_cache,
    )
    dev_data = load_or_encode(
        args.dev_file,
        args.backbone,
        args.store,
        args.max_cands,
        labeled_only=args.isolate_cands,
        rebuild=args.rebuild_cache,
    )

    n_train = len(train_data["tok_off"]) - 1
    n_dev = len(dev_data["tok_off"]) - 1
    train_tok_lens = np.diff(np.asarray(train_data["tok_off"]))
    train_lab_counts = np.diff(np.asarray(train_data["lab_off"]))
    dev_tok_lens = np.diff(np.asarray(dev_data["tok_off"]))
    dev_order = np.argsort(dev_tok_lens, kind="stable").astype(np.int64)

    model = LatticeSpanScorer(
        args.backbone,
        k=args.proj_dim,
        attn="sdpa",
        context_window=args.context_window,
        isolate_cands=args.isolate_cands,
        mask_id=tok.mask_token_id,
    ).to(device)
    if args.init_ckpt is not None and args.init_ckpt.exists():
        console.print(f"Initializing weights from {args.init_ckpt}")
        model.load_state_dict(load_file(str(args.init_ckpt)))

    # Verify step-0 dev baseline == exact count prior (or init checkpoint)!
    dev_loss0, dev_acc0, dev_streams0 = evaluate_dev(
        model, dev_data, dev_order, pad_id, device, gamma=args.focal_gamma
    )
    console.print(
        f"[bold]Step 0 Baseline:[/bold] dev_loss={dev_loss0:.4f} | "
        f"dev_span_acc={dev_acc0:.2%} | { {k: f'{v:.2%}' for k, v in dev_streams0.items()} }"
    )

    # Keep EMA weights in FP32 so small (1 - d_ema) updates never round away in BF16!
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Disable HF hub custom CUDA ops on the compiled training model ONLY (+23% speedup, -0.9 GB VRAM!)
    # so TorchInductor fuses GELU/RoPE; the eager EMA model keeps hub kernels enabled.
    if args.compile and device.type == "cuda" and hasattr(model.encoder, "set_use_kernels"):
        model.encoder.set_use_kernels(False)
        console.print("[bold cyan]Disabled HF hub kernels on compiled encoder (+23% Inductor fusion)[/bold cyan]")

    if args.fp8 and device.type == "cuda":
        n_fp8 = _enable_encoder_fp8(model.encoder)
        console.print(f"[bold cyan]Enabled Blackwell Rowwise FP8 on {n_fp8} encoder Linear layers[/bold cyan]")

    raw_model = model
    train_model = torch.compile(model, dynamic=True) if (args.compile and device.type == "cuda") else model

    param_groups = _build_param_groups(raw_model, args.lr_encoder, args.lr_head, args.llrd)
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.98),
        fused=device.type == "cuda",
    )

    eff_bs = args.eff_batch_size
    epoch_batches = [
        _make_token_batches_col(
            train_tok_lens,
            _epoch_indices(train_data, 7 + ep, args.replay_frac),
            args.max_tokens,
            args.max_micro_bs,
            seed=42 + ep * 1009,
        )
        for ep in range(1, args.epochs + 1)
    ]
    total_steps = max(
        sum(_count_opt_steps_col(mbs, train_lab_counts, eff_bs) for mbs in epoch_batches), 1
    )
    warmup_steps = max(20, int(0.05 * total_steps))
    ep_docs = [sum(len(mb) for mb in mbs) for mbs in epoch_batches]
    console.print(
        f"[bold green]Training {args.label}[/bold green]: {n_train:,} train ({ep_docs} docs/ep, "
        f"replay_frac={args.replay_frac}) / {n_dev:,} dev | epochs={args.epochs} | eff_bs={eff_bs} | "
        f"max_tokens={args.max_tokens} | isolate_cands={args.isolate_cands} | llrd={args.llrd} | "
        f"gamma={args.focal_gamma} | compile={args.compile} | total_steps={total_steps}"
    )

    reset_metrics()
    set_status("training", f"Training {args.label} ({total_steps} steps)", active=True)

    global_step = 0
    best_acc = dev_acc0
    best_path = args.out_dir / "best.safetensors"
    save_file({k: v.float().cpu() for k, v in ema_model.state_dict().items()}, str(best_path))

    ema_params = list(ema_model.parameters())
    raw_params = list(raw_model.parameters())
    steps_per_epoch = max(1, total_steps // max(args.epochs, 1))
    mid_eval_every = max(200, steps_per_epoch // 2)

    def _apply_step() -> float:
        nonlocal global_step
        global_step += 1
        if global_step <= warmup_steps:
            scale = global_step / warmup_steps
        else:
            prog = min(1.0, (global_step - warmup_steps) / max(total_steps - warmup_steps, 1))
            scale = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in optimizer.param_groups:
            pg["lr"] = pg["base_lr"] * scale

        torch.nn.utils.clip_grad_norm_(raw_params, 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        # Fused FP32 _foreach_lerp_ EMA update (exact FP32 precision, no BF16 rounding freeze)
        with torch.no_grad():
            d_ema = min(args.ema_decay, (1.0 + global_step) / (10.0 + global_step))
            torch._foreach_lerp_(ema_params, raw_params, 1.0 - d_ema)
        return args.lr_encoder * scale

    t_start = time.time()
    for epoch, micro_batches in enumerate(epoch_batches, start=1):
        # Prefetch vectorized columnar batches on a background thread (skip slow pin_memory on tiny batches)
        q: queue.Queue[tuple[int, dict[str, torch.Tensor]] | None] = queue.Queue(maxsize=16)

        def _producer(
            mbs: list[np.ndarray],
            ep_seed: int,
            out_q: queue.Queue[tuple[int, dict[str, torch.Tensor]] | None],
        ) -> None:
            rng_p = np.random.default_rng(ep_seed)
            for mb in mbs:
                b = collate_col(
                    train_data, mb, pad_id=pad_id, prior_dropout=args.prior_dropout, rng=rng_p
                )
                out_q.put((len(mb), b))
            out_q.put(None)

        prod = threading.Thread(target=_producer, args=(micro_batches, 1000 + epoch, q), daemon=True)
        prod.start()

        train_model.train()
        optimizer.zero_grad(set_to_none=True)
        acc_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        acc_pair_t = torch.zeros((), device=device, dtype=torch.float32)
        acc_cnt = 0
        docs_in_step = 0
        docs_win = 0
        t_win = time.time()

        while True:
            item = q.get()
            if item is None:
                if docs_in_step > 0:
                    cur_lr = _apply_step()
                    docs_in_step = 0
                    if global_step % 50 == 0 or global_step == total_steps:
                        dt = max(time.time() - t_win, 1e-3)
                        avg_l = (acc_loss_t / max(acc_cnt, 1)).item()
                        avg_p = (acc_pair_t / max(acc_cnt, 1)).item()
                        dps = docs_win / dt
                        console.print(
                            f"  ep {epoch}/{args.epochs} step {global_step:4d}/{total_steps} | "
                            f"loss={avg_l:.4f} (pair={avg_p:.4f}) | lr={cur_lr:.2e} | "
                            f"prior_s={raw_model.prior_scale.item():.3f} | {dps:.0f} docs/s"
                        )
                        append_metric(
                            {
                                "step": global_step,
                                "total_steps": total_steps,
                                "epoch": epoch,
                                "train_loss": round(avg_l, 5),
                                "pair_loss": round(avg_p, 5),
                                "lr": cur_lr,
                                "docs_per_sec": round(dps, 1),
                                "ts": time.time(),
                            }
                        )
                break
            mb_len, batch = item
            n_sp = int(batch["n_spans"].item())
            if n_sp == 0:
                continue
            tb = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "n_spans"}

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = train_model(
                    tb["input_ids"],
                    tb["attention_mask"],
                    tb["seg_ids"],
                    tb["profile_ids"],
                    tb["span_start"],
                    tb["span_end"],
                    tb["cand_pos"],
                    tb["cand_prior"],
                    tb["cand_ok"],
                    tb["pos_ids"],
                    tb["cand_ids"],
                )
                x = logits[tb["flat_b"], tb["flat_c"]]
                loss, _l_hard, l_pair = span_loss(
                    x,
                    tb["flat_ok"],
                    tb["flat_g"],
                    n_sp,
                    tb["flat_hard"],
                    tb["flat_soft"],
                    tb["w_hard"],
                    tb["w_soft"],
                    tb["pairs"],
                    gamma=args.focal_gamma,
                    lam_pair=args.lam_pair,
                )
            # Weight micro-batch gradient proportionally to its doc count
            (loss * (mb_len / eff_bs)).backward()
            acc_loss_t += loss.detach()
            acc_pair_t += l_pair.detach()
            acc_cnt += 1
            docs_in_step += mb_len
            docs_win += mb_len

            if docs_in_step >= eff_bs:
                cur_lr = _apply_step()
                docs_in_step = 0

                if global_step % 50 == 0 or global_step == total_steps:
                    dt = max(time.time() - t_win, 1e-3)
                    avg_l = (acc_loss_t / max(acc_cnt, 1)).item()
                    avg_p = (acc_pair_t / max(acc_cnt, 1)).item()
                    dps = docs_win / dt
                    console.print(
                        f"  ep {epoch}/{args.epochs} step {global_step:4d}/{total_steps} | "
                        f"loss={avg_l:.4f} (pair={avg_p:.4f}) | lr={cur_lr:.2e} | "
                        f"prior_s={raw_model.prior_scale.item():.3f} | {dps:.0f} docs/s"
                    )
                    append_metric(
                        {
                            "step": global_step,
                            "total_steps": total_steps,
                            "epoch": epoch,
                            "train_loss": round(avg_l, 5),
                            "pair_loss": round(avg_p, 5),
                            "lr": cur_lr,
                            "docs_per_sec": round(dps, 1),
                            "ts": time.time(),
                        }
                    )
                    acc_loss_t.zero_()
                    acc_pair_t.zero_()
                    acc_cnt = docs_win = 0
                    t_win = time.time()

                # Mid-epoch EMA checkpoint evaluation for sharper model selection
                if global_step % mid_eval_every == 0 and global_step < total_steps - 100:
                    d_loss, d_acc, _ = evaluate_dev(
                        ema_model, dev_data, dev_order, pad_id, device, gamma=args.focal_gamma
                    )
                    console.print(
                        f"  [cyan]Mid-epoch EMA Eval (step {global_step}):[/cyan] "
                        f"acc={d_acc:.2%} (loss={d_loss:.4f}, best={best_acc:.2%})"
                    )
                    if d_acc >= best_acc:
                        best_acc = d_acc
                        save_file(
                            {k: v.float().cpu() for k, v in ema_model.state_dict().items()},
                            str(best_path),
                        )
                        console.print(f"    [yellow]Saved new best (EMA) -> {best_path}[/yellow]")
                    t_win = time.time()

        prod.join()

        # End-of-epoch dev eval: EMA every epoch; also check Raw on the final epoch
        dev_loss_ema, dev_acc_ema, dev_streams_ema = evaluate_dev(
            ema_model, dev_data, dev_order, pad_id, device, gamma=args.focal_gamma
        )
        if epoch == args.epochs:
            dev_loss_raw, dev_acc_raw, dev_streams_raw = evaluate_dev(
                raw_model, dev_data, dev_order, pad_id, device, gamma=args.focal_gamma
            )
            use_ema = dev_acc_ema >= dev_acc_raw
        else:
            dev_loss_raw, dev_acc_raw, dev_streams_raw = dev_loss_ema, dev_acc_ema, dev_streams_ema
            use_ema = True
        winner_name = "EMA" if use_ema else "Raw"
        winner_model = ema_model if use_ema else raw_model
        winner_loss = dev_loss_ema if use_ema else dev_loss_raw
        winner_acc = dev_acc_ema if use_ema else dev_acc_raw
        winner_streams = dev_streams_ema if use_ema else dev_streams_raw
        console.print(
            f"[bold green]Epoch {epoch} Dev:[/bold green] "
            f"EMA acc={dev_acc_ema:.2%} (loss={dev_loss_ema:.4f}) | "
            f"Raw acc={dev_acc_raw:.2%} (loss={dev_loss_raw:.4f}) | "
            f"winner={winner_name} (best={best_acc:.2%}) | "
            f"{ {k: f'{v:.2%}' for k, v in winner_streams.items()} }"
        )
        append_metric(
            {
                "step": global_step,
                "total_steps": total_steps,
                "epoch": epoch,
                "eval_loss": round(winner_loss, 5),
                "eval_span_acc": round(winner_acc, 5),
                "eval_loss_ema": round(dev_loss_ema, 5),
                "eval_span_acc_ema": round(dev_acc_ema, 5),
                "eval_loss_raw": round(dev_loss_raw, 5),
                "eval_span_acc_raw": round(dev_acc_raw, 5),
                "eval_winner": winner_name,
                "ts": time.time(),
            }
        )
        last_path = args.out_dir / "last.safetensors"
        save_file({k: v.float().cpu() for k, v in winner_model.state_dict().items()}, str(last_path))
        if winner_acc >= best_acc:
            best_acc = winner_acc
            shutil.copyfile(last_path, best_path)
            console.print(
                f"  [yellow]Saved new best checkpoint ({winner_name}) -> {best_path} (acc={best_acc:.2%})[/yellow]"
            )

    console.print(f"\n[bold green]Training complete in {(time.time() - t_start) / 60:.1f} min![/bold green]")
    set_status("evaluating", f"Evaluating {args.label} across all benchmarks...", active=True)

    # Load best checkpoint and run ALL 4 benchmarks + 17 profile checks!
    eval_path = best_path if best_path.exists() else last_path
    ema_model.float().load_state_dict(load_file(str(eval_path)))
    run_full_benchmarks(ema_model, tok, store, device, args.label, record=not args.no_record)
    set_status("idle", f"Finished {args.label} (dev span acc {best_acc:.2%})", active=False)


if __name__ == "__main__":
    main()
