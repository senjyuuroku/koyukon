#!/usr/bin/env python3
"""Active Qwen3-Swallow-8B Kanji-Substitution Hard-KD Pipeline (v7).

Three-stage resumable pipeline producing `data/processed/span_train_v7_kd.jsonl`:
  0. Label-noise hygiene on `span_train_v6_clean.jsonl`:
     - Fixes `いらっしゃる` (`いら -> ゐら` => `いら`).
     - Fixes `まわり/まわし/まわっ/まわる/まわす` shinkana leakage (`まわ* -> まは*`).
     - Caps single-essay Kansai dialect `さかい`/`すかい` identity labels to <= 15.
  1. Fast Active Disagreement Mining:
     - Streams `130M v6.1` and `310M v6.1` sequentially on GPU (BF16, batch_size=64)
       to mine the hardest ~15k–25k uncertain/disagreement spans
       (`pred_130m != pred_310m` OR `max_risk_cal > 0.15`).
     - Saves mined span specs to a checkpoint JSONL so Stage 2 is resumable.
  2. Qwen3-Swallow-8B Kanji-Substitution Semantic Teacher Scoring:
     - Loads `tokyotech-llm/Qwen3-Swallow-8B-SFT-v0.2` in 4-bit NF4 (~6 GB VRAM, <2 GB RAM).
     - Extracts up to 2 distinct modern kanji/kana headwords per candidate from
       `candidate_store_v7.sqlite` glosses.
     - Substitutes each headword at the exact span position and computes exact
       conditional log-likelihood from the span start onward using a sliced `lm_head`
       (never materializing full `[B, T, V]` prefix logits), minus a cached
       unconditioned headword prior `beta * log P(w)`.
     - Applies a strict quality gate (distinct headwords, calibrated entropy,
       gold consistency) and blends `0.5 * hard + 0.5 * q_teacher` (`w_soft=0.5`).
  3. Writes cleaned + soft-KD-annotated dataset to `data/processed/span_train_v7_kd.jsonl`.

Examples:
  # 10-sentence hard semantic smoke test (verifies VRAM, RAM, speed, accuracy)
  python scripts/mine_v7_hard_kd.py --smoke-test

  # End-to-end 10-row pipeline smoke test to /tmp
  python scripts/mine_v7_hard_kd.py --limit 10 --out-file /tmp/v7_kd_smoke.jsonl --ckpt-dir /tmp/v7_kd_smoke_ckpt

  # Full production run
  python scripts/mine_v7_hard_kd.py --all
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from rich.console import Console
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from seiji_seikana.models.candidates import NULL_FORM, Candidate, CandidateStore
from seiji_seikana.models.span_scorer import (
    Encoded,
    LatticeSpanScorer,
    collate_encoded,
    encode,
    profile_from_dict,
)
from seiji_seikana.orthography.profile import PROFILE_STANDARD
from seiji_seikana.orthography.symbolic import LatticeSpan, build_lattice

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
DEFAULT_TRAIN = PROC_DIR / "span_train_v6_clean.jsonl"
DEFAULT_STORE = PROC_DIR / "candidate_store_v7.sqlite"
DEFAULT_OUT = PROC_DIR / "span_train_v7_kd.jsonl"
DEFAULT_CKPT_DIR = PROC_DIR / "v7_kd_checkpoints"
DEFAULT_CKPT_130M = REPO_ROOT / "checkpoints/modernbert-130m-span-v6-clean/best.safetensors"
DEFAULT_CKPT_310M = REPO_ROOT / "checkpoints/modernbert-310m-span-v6-clean/best.safetensors"
DEFAULT_TEACHER = "tokyotech-llm/Qwen3-Swallow-8B-SFT-v0.2"

_KANJI_RE = re.compile(r"[\u4E00-\u9FFF\u3400-\u4DBF]")
_PAREN_RE = re.compile(r"（[^）]*）|\([^)]*\)")
_IRASSHA_RIGHT_RE = re.compile(r"^(?:[っつ]し|しっ|[っつ]せ)")
_MAWA_MAP: dict[str, str] = {
    "まわり": "まはり",
    "まわし": "まはし",
    "まわっ": "まはっ",
    "まわる": "まはる",
    "まわす": "まはす",
}

# 10 tricky semantic smoke-test sentences (12 target spans)
SMOKE_TEST_SENTENCES: tuple[tuple[str, tuple[tuple[str, str, int], ...]], ...] = (
    ("日中戦争中は新四軍第4師せいじ委員", (("せいじ", "せいぢ", 0),)),
    ("まいノ海など小兵力士", (("まい", "まひ", 0),)),
    ("粘り強いこうしょうの末に合意に達した", (("こうしょう", "かうせふ", 0),)),
    (
        "取引先のしょうかいを友人からしょうかいしてもらった",
        (("しょうかい", "しゃうくわい", 0), ("しょうかい", "せうかい", 1)),
    ),
    ("あいの季節に勧めてくれた", (("あい", "あひ", 0),)),
    ("庭にいる猫は餌がいるので", (("いる", "ゐる", 0), ("いる", "いる", 1))),
    ("美術館で名画をかんしょうした", (("かんしょう", "かんしゃう", 0),)),
    ("古い塔が建つ丘からこうほうを眺めた", (("こうほう", "こうはう", 0),)),
    ("新しい店舗がかいてんした", (("かいてん", "かいてん", 0),)),
    ("機械のこしょうを修理した", (("こしょう", "こしゃう", 0),)),
)


def live_rss_gb() -> float:
    """Return current process resident memory (VmRSS) in GiB on Linux."""
    try:
        with Path("/proc/self/status").open(encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024.0**2)
    except OSError:
        pass
    return 0.0


def extract_headwords(gloss: str, source: str, max_hw: int = 2) -> list[str]:
    """Extract up to `max_hw` distinct modern headwords from a candidate gloss."""
    head = gloss.split("：", 1)[0].split(":", 1)[0]
    head = _PAREN_RE.sub("", head)
    parts = [p.strip().lstrip("〜～") for p in re.split(r"[・、,/／]", head)]
    out: list[str] = []
    for p in parts:
        if not p or len(p) > len(source) + 3:
            continue
        if p not in out:
            out.append(p)
        if len(out) >= max_hw:
            break
    return out or [source]


def is_eligible_kana_span(source: str, cands: list[Candidate]) -> bool:
    """Return True if kanji-substitution KD is meaningful for this span."""
    if not source or _KANJI_RE.search(source):
        return False
    allowed = [c for c in cands if c.allowed and c.form != NULL_FORM]
    if len(allowed) < 2:
        return False
    hw_sets = [tuple(extract_headwords(c.gloss, source, max_hw=2)) for c in allowed]
    if len(set(hw_sets)) < 2:
        return False
    # Require at least one headword differing from the bare kana source
    return any(any(w != source for w in hws) for hws in hw_sets)


def locate_amb_span_offsets(spans: list[LatticeSpan]) -> list[tuple[int, int, LatticeSpan]]:
    """Return `(char_start, char_end, span)` for every ambiguous span in `spans`."""
    out: list[tuple[int, int, LatticeSpan]] = []
    pos = 0
    for sp in spans:
        end = pos + len(sp.source)
        if sp.is_ambiguous:
            out.append((pos, end, sp))
        pos = end
    return out


# ---- Stage 0: Train Data Hygiene ----


def load_and_clean_train_rows(
    train_path: Path,
    limit: int | None = None,
    sakai_cap: int = 15,
) -> list[dict[str, Any]]:
    """Load `span_train_v6_clean.jsonl` and filter remaining shinji_kyukana label noise."""
    rows: list[dict[str, Any]] = []
    sakai_seen: Counter[str] = Counter()
    n_ira_fixed = 0
    n_mawa_fixed = 0
    n_sakai_dropped = 0
    n_rows_dropped = 0

    with train_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            modern = r.get("modern", "")
            labels = r.get("labels", [])
            cleaned_labels: list[dict[str, Any]] = []

            # Lazily compute ambiguous span offsets only when `いら -> ゐら` appears
            amb_offsets: list[tuple[int, int, LatticeSpan]] | None = None

            for lb in labels:
                src = lb["source"]
                gf = lb["gold_form"]

                if src == "いら" and gf == "ゐら":
                    if amb_offsets is None:
                        prof = profile_from_dict(r["profile"])
                        amb_offsets = locate_amb_span_offsets(build_lattice(modern, prof))
                    ai = int(lb["amb_idx"])
                    right_ctx = modern[amb_offsets[ai][1] :] if ai < len(amb_offsets) else ""
                    if _IRASSHA_RIGHT_RE.match(right_ctx):
                        lb = {**lb, "gold_form": "いら"}
                        gf = "いら"
                        n_ira_fixed += 1

                if src in _MAWA_MAP and gf == src:
                    lb = {**lb, "gold_form": _MAWA_MAP[src]}
                    gf = _MAWA_MAP[src]
                    n_mawa_fixed += 1

                if src in ("さかい", "すかい") and gf == src:
                    if sakai_seen[src] >= sakai_cap:
                        n_sakai_dropped += 1
                        continue
                    sakai_seen[src] += 1

                cleaned_labels.append(lb)

            if not cleaned_labels:
                n_rows_dropped += 1
                continue
            r["labels"] = cleaned_labels
            rows.append(r)
            if limit is not None and len(rows) >= limit:
                break

    console.print(
        f"Loaded & cleaned [bold]{len(rows):,}[/bold] train rows from {train_path.name} "
        f"(いら fixed={n_ira_fixed}, まわ* fixed={n_mawa_fixed}, "
        f"さかい/すかい capped={n_sakai_dropped}, empty rows dropped={n_rows_dropped})"
    )
    return rows


# ---- Stage 1: Fast Active Disagreement Mining (130M + 310M v6.1) ----


def _load_span_scorer_ckpt(
    ckpt_path: Path,
    backbone: str,
    device: str = "cuda",
) -> tuple[LatticeSpanScorer, Any]:
    """Load a v6-clean `LatticeSpanScorer` checkpoint, auto-inferring `k` and `context_window`."""
    sd = load_file(str(ckpt_path), device="cpu")
    proj_k = int(sd["cand_proj.weight"].shape[0])
    hidden_d = int(sd["cand_proj.weight"].shape[1])
    context_window = int(sd["span_proj.weight"].shape[1]) == 4 * hidden_d
    tok = AutoTokenizer.from_pretrained(backbone)
    mask_id = tok.mask_token_id if tok.mask_token_id is not None else 5
    model = LatticeSpanScorer(
        backbone=backbone,
        k=proj_k,
        attn="sdpa",
        from_config_only=True,
        context_window=context_window,
        isolate_cands=True,
        mask_id=mask_id,
    )
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    return model, tok


@torch.no_grad()
def _score_rows_with_scorer(
    rows: list[dict[str, Any]],
    candidate_row_indices: list[int],
    ckpt_path: Path,
    backbone: str,
    store: CandidateStore,
    temperature: float,
    batch_size: int = 64,
    max_cands: int = 6,
    chunk_rows: int = 2048,
    device: str = "cuda",
) -> dict[tuple[int, int], tuple[str, float]]:
    """Stream predictions `(best_form, calibrated_risk)` for labeled kana spans."""
    t0 = time.time()
    model, tok = _load_span_scorer_ckpt(ckpt_path, backbone, device=device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    use_bf16 = device.startswith("cuda") and torch.cuda.is_bf16_supported()

    preds: dict[tuple[int, int], tuple[str, float]] = {}

    for c_start in range(0, len(candidate_row_indices), chunk_rows):
        chunk_ids = candidate_row_indices[c_start : c_start + chunk_rows]
        enc_items: list[tuple[int, Encoded, set[int]]] = []

        for r_idx in chunk_ids:
            r = rows[r_idx]
            prof = profile_from_dict(r["profile"])
            spans = build_lattice(r["modern"], prof)
            want_amb = {
                int(lb["amb_idx"])
                for lb in r["labels"]
                if not _KANJI_RE.search(lb["source"])
            }
            if not want_amb:
                continue
            enc = encode(
                r["modern"],
                spans,
                prof,
                store,
                tok,
                max_cands=max_cands,
                max_len=512,
            )
            if enc.cands:
                enc_items.append((r_idx, enc, want_amb))

        for b_start in range(0, len(enc_items), batch_size):
            sub = enc_items[b_start : b_start + batch_size]
            batch = collate_encoded([x[1] for x in sub], pad_id=pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["seg_ids"],
                    batch["profile_ids"],
                    batch["span_start"],
                    batch["span_end"],
                    batch["cand_pos"],
                    batch["cand_prior"],
                    batch["cand_ok"],
                    batch["pos_ids"],
                    batch["cand_ids"],
                )
            logits_cpu = logits.detach().float().cpu()
            for b, (r_idx, enc, want_amb) in enumerate(sub):
                row_logits = logits_cpu[b, : len(enc.cand_pos)]
                off = 0
                for local_i, cs in enumerate(enc.cands):
                    k = len(cs)
                    if local_i in want_amb:
                        sl = row_logits[off : off + k] / max(temperature, 1e-4)
                        probs = F.softmax(sl, dim=0)
                        real_k = k - 1 if cs[-1].form == NULL_FORM and k > 1 else k
                        best_i = int(torch.argmax(sl[:real_k]).item())
                        best_form = cs[best_i].form
                        risk = float(1.0 - probs[best_i].item())
                        preds[(r_idx, local_i)] = (best_form, risk)
                    off += k

    elapsed = time.time() - t0
    console.print(
        f"  Scored {len(preds):,} spans with {ckpt_path.parent.name} in {elapsed:.1f}s "
        f"(RSS={live_rss_gb():.2f} GB)"
    )
    del model, tok
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return preds


def mine_stage1_hard_spans(
    rows: list[dict[str, Any]],
    store: CandidateStore,
    ckpt_130m: Path,
    ckpt_310m: Path,
    stage1_path: Path,
    *,
    temp_130m: float = 1.004,
    temp_310m: float = 1.313,
    risk_threshold: float = 0.15,
    max_hard_spans: int = 25000,
    batch_size: int = 64,
    max_cands: int = 6,
    device: str = "cuda",
) -> list[dict[str, Any]]:
    """Run 130M + 310M sequentially to mine the hardest disagreement/high-risk spans."""
    # Filter to standard-profile rows containing at least one kana span
    cand_row_indices: list[int] = []
    for idx, r in enumerate(rows):
        prof = r.get("profile", {})
        if prof.get("jion", "on") != "on" or prof.get("kakikae", "standard") != "standard":
            continue
        if any(not _KANJI_RE.search(lb["source"]) for lb in r.get("labels", [])):
            cand_row_indices.append(idx)

    console.print(
        f"[bold cyan]Stage 1:[/bold cyan] Active disagreement mining over "
        f"{len(cand_row_indices):,} standard-profile kana rows..."
    )

    p130 = _score_rows_with_scorer(
        rows,
        cand_row_indices,
        ckpt_130m,
        "sbintuitions/modernbert-ja-130m",
        store,
        temperature=temp_130m,
        batch_size=batch_size,
        max_cands=max_cands,
        device=device,
    )
    p310 = _score_rows_with_scorer(
        rows,
        cand_row_indices,
        ckpt_310m,
        "sbintuitions/modernbert-ja-310m",
        store,
        temperature=temp_310m,
        batch_size=batch_size,
        max_cands=max_cands,
        device=device,
    )

    mined: list[dict[str, Any]] = []
    n_disagree = 0
    n_high_risk = 0

    for (r_idx, amb_idx), (f130, r130) in p130.items():
        if (r_idx, amb_idx) not in p310:
            continue
        f310, r310 = p310[(r_idx, amb_idx)]
        disagree = f130 != f310
        max_risk = max(r130, r310)
        if not disagree and max_risk <= risk_threshold:
            continue
        if disagree:
            n_disagree += 1
        if max_risk > risk_threshold:
            n_high_risk += 1

        # Find corresponding label entry
        r = rows[r_idx]
        lb = next((x for x in r["labels"] if int(x["amb_idx"]) == amb_idx), None)
        if lb is None:
            continue
        mined.append(
            {
                "row_idx": r_idx,
                "amb_idx": amb_idx,
                "source": lb["source"],
                "gold_form": lb["gold_form"],
                "pred_130m": f130,
                "pred_310m": f310,
                "disagree": disagree,
                "max_risk": round(max_risk, 5),
                "stream": r.get("stream", ""),
            }
        )

    # Prioritize disagreements first, then highest calibrated risk
    mined.sort(key=lambda d: (not d["disagree"], -d["max_risk"]))
    if max_hard_spans > 0 and len(mined) > max_hard_spans:
        mined = mined[:max_hard_spans]

    stage1_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = stage1_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for item in mined:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    tmp.replace(stage1_path)

    console.print(
        f"[bold green]Stage 1 complete:[/bold green] mined {len(mined):,} hard spans "
        f"(disagree={n_disagree:,}, risk>{risk_threshold}={n_high_risk:,}) -> {stage1_path}"
    )
    return mined


# ---- Stage 2: Qwen3-Swallow-8B Kanji-Substitution Semantic Teacher ----


@dataclass
class SpanScoreResult:
    row_idx: int
    amb_idx: int
    source: str
    gold_form: str
    forms: list[str]
    headwords: dict[str, list[str]]
    raw_scores: dict[str, float]
    q_teacher: dict[str, float]
    top_form: str
    norm_entropy: float
    p_max: float
    p_gold: float
    gate_passed: bool
    gate_reason: str
    blended_soft: dict[str, float] | None


class KanjiSubstitutionTeacher:
    """Fast batched kanji-substitution conditional log-likelihood scorer with sliced lm_head."""

    def __init__(
        self,
        model_id: str = DEFAULT_TEACHER,
        *,
        load_in_4bit: bool = True,
        device: str = "cuda",
        max_batch: int = 32,
        lm_chunk: int = 512,
        prior_beta: float = 0.5,
        teacher_temp: float = 2.5,
        max_norm_entropy: float = 0.85,
        min_p_max: float = 0.40,
        min_p_gold: float = 0.15,
        blend_alpha: float = 0.5,
    ) -> None:
        self.model_id = model_id
        self.load_in_4bit = load_in_4bit
        self.device = device
        self.max_batch = max_batch
        self.lm_chunk = lm_chunk
        self.prior_beta = prior_beta
        self.teacher_temp = teacher_temp
        self.max_norm_entropy = max_norm_entropy
        self.min_p_max = min_p_max
        self.min_p_gold = min_p_gold
        self.blend_alpha = blend_alpha

        t0 = time.time()
        if device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()

        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.bos_id = (
            self.tok.bos_token_id
            if self.tok.bos_token_id is not None
            else self.tok.eos_token_id
        )
        self.pad_id = int(self.tok.pad_token_id)

        if load_in_4bit:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                quantization_config=bnb,
                device_map=device,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=torch.bfloat16,
                device_map=device,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
            )
        self.model.eval()
        gc.collect()

        self._prior_cache: dict[str, float] = {}
        vram = (
            torch.cuda.max_memory_allocated() / (1024.0**3)
            if device.startswith("cuda")
            else 0.0
        )
        console.print(
            f"[bold green]Loaded teacher[/bold green] {model_id} (4bit={load_in_4bit}) "
            f"in {time.time() - t0:.1f}s | VRAM={vram:.2f} GB | Live RSS={live_rss_gb():.2f} GB"
        )

    def close(self) -> None:
        del self.model
        del self.tok
        gc.collect()
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

    @torch.no_grad()
    def _score_token_sequences(self, items: list[tuple[list[int], int]]) -> list[float]:
        """Compute exact sum log P(ids[start:]) using a sliced lm_head over scored positions."""
        if not items:
            return []
        out = [0.0] * len(items)
        # Sort by sequence length to minimize padding waste
        order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
        for bi in range(0, len(order), self.max_batch):
            chunk_idx = order[bi : bi + self.max_batch]
            seqs = [items[i][0] for i in chunk_idx]
            starts = [items[i][1] for i in chunk_idx]
            max_l = max(len(s) for s in seqs)

            inp = torch.full((len(seqs), max_l), self.pad_id, dtype=torch.long, device=self.device)
            mask = torch.zeros((len(seqs), max_l), dtype=torch.long, device=self.device)
            for r, s in enumerate(seqs):
                inp[r, : len(s)] = torch.tensor(s, dtype=torch.long)
                mask[r, : len(s)] = 1

            h = self.model.model(input_ids=inp, attention_mask=mask).last_hidden_state

            flat_h: list[torch.Tensor] = []
            flat_t: list[torch.Tensor] = []
            row_lens: list[int] = []
            for r, (s, st) in enumerate(zip(seqs, starts, strict=True)):
                seq_len = len(s)
                if st >= seq_len:
                    row_lens.append(0)
                else:
                    flat_h.append(h[r, st - 1 : seq_len - 1])
                    flat_t.append(inp[r, st:seq_len])
                    row_lens.append(seq_len - st)

            if not flat_h:
                for orig_i in chunk_idx:
                    out[orig_i] = -100.0
                continue

            all_h = torch.cat(flat_h, dim=0)
            all_t = torch.cat(flat_t, dim=0)
            all_lp = torch.empty(all_t.size(0), dtype=torch.float32, device=self.device)
            for ci in range(0, all_h.size(0), self.lm_chunk):
                logits = self.model.lm_head(all_h[ci : ci + self.lm_chunk]).float()
                lp = (
                    F.log_softmax(logits, dim=-1)
                    .gather(-1, all_t[ci : ci + self.lm_chunk].unsqueeze(-1))
                    .squeeze(-1)
                )
                all_lp[ci : ci + self.lm_chunk] = lp

            all_lp_cpu = all_lp.cpu().tolist()
            off = 0
            for orig_i, rlen in zip(chunk_idx, row_lens, strict=True):
                if rlen == 0:
                    out[orig_i] = -100.0
                else:
                    out[orig_i] = float(sum(all_lp_cpu[off : off + rlen]))
                    off += rlen
        return out

    def _ensure_priors(self, words: set[str]) -> None:
        missing = sorted(w for w in words if w not in self._prior_cache)
        if not missing:
            return
        prior_items: list[tuple[list[int], int]] = []
        for w in missing:
            w_ids = self.tok(w, add_special_tokens=False)["input_ids"]
            prior_items.append(([self.bos_id, *w_ids], 1))
        vals = self._score_token_sequences(prior_items)
        for w, v in zip(missing, vals, strict=True):
            self._prior_cache[w] = v

    def score_span_chunk(
        self,
        specs: list[tuple[int, int, str, int, int, str, str, list[Candidate]]],
        *,
        max_ctx_chars: int = 160,
    ) -> list[SpanScoreResult]:
        """Score a batch of spans jointly in one GPU pass.

        Each spec is `(row_idx, amb_idx, sentence, char_start, char_end, source, gold_form, allowed_cands)`.
        """
        seq_items: list[tuple[list[int], int]] = []
        needed_priors: set[str] = set()
        prepared: list[tuple[int, int, str, str, list[tuple[str, list[str]]], dict[str, int]]] = []

        for row_idx, amb_idx, sent, b, e, source, gold_form, cands in specs:
            # Trim very long prefixes/suffixes symmetrically to keep memory & latency bounded
            prefix = sent[max(0, b - max_ctx_chars) : b]
            suffix = sent[e : min(len(sent), e + max_ctx_chars)]
            p_ids = self.tok(prefix, add_special_tokens=False)["input_ids"]

            cand_hws: list[tuple[str, list[str]]] = []
            uniq_hws: list[str] = []
            for c in cands:
                hws = extract_headwords(c.gloss, source, max_hw=2)
                cand_hws.append((c.form, hws))
                for w in hws:
                    if w not in uniq_hws:
                        uniq_hws.append(w)
                        needed_priors.add(w)

            item_map: dict[str, int] = {}
            for w in uniq_hws:
                full_ids = self.tok(prefix + w + suffix, add_special_tokens=False)["input_ids"]
                st = 0
                while st < len(p_ids) and st < len(full_ids) and p_ids[st] == full_ids[st]:
                    st += 1
                item_map[w] = len(seq_items)
                seq_items.append(([self.bos_id, *full_ids], st + 1))

            prepared.append((row_idx, amb_idx, source, gold_form, cand_hws, item_map))

        self._ensure_priors(needed_priors)
        ll_scores = self._score_token_sequences(seq_items)

        results: list[SpanScoreResult] = []
        for row_idx, amb_idx, source, gold_form, cand_hws, item_map in prepared:
            forms = [f for f, _ in cand_hws]
            hw_dict = {f: hws for f, hws in cand_hws}
            raw_dict: dict[str, float] = {}
            for form, hws in cand_hws:
                best_s = max(
                    ll_scores[item_map[w]] - self.prior_beta * self._prior_cache[w]
                    for w in hws
                )
                raw_dict[form] = best_s

            # Softmax with calibration temperature
            vals = [raw_dict[f] / max(self.teacher_temp, 1e-4) for f in forms]
            m_val = max(vals)
            exps = [math.exp(v - m_val) for v in vals]
            z = sum(exps)
            probs = [v / z for v in exps]
            q_teacher = dict(zip(forms, probs, strict=True))

            k = len(forms)
            entropy = -sum(p * math.log(max(p, 1e-12)) for p in probs)
            norm_h = entropy / math.log(max(k, 2))
            p_max = max(probs)
            top_form = forms[probs.index(p_max)]
            p_gold = q_teacher.get(gold_form, 0.0)

            # Quality gate
            gate_passed = True
            gate_reason = "ok"
            if gold_form not in q_teacher:
                gate_passed = False
                gate_reason = "gold_not_in_cands"
            elif norm_h > self.max_norm_entropy or p_max < self.min_p_max:
                gate_passed = False
                gate_reason = f"high_entropy(H={norm_h:.2f},pmax={p_max:.2f})"
            elif top_form != gold_form and p_gold < self.min_p_gold:
                gate_passed = False
                gate_reason = f"teacher_disagrees(p_gold={p_gold:.2f},top={top_form})"

            blended: dict[str, float] | None = None
            if gate_passed:
                a = self.blend_alpha
                blended = {
                    f: round(a * (1.0 if f == gold_form else 0.0) + (1.0 - a) * q_teacher[f], 6)
                    for f in forms
                }

            results.append(
                SpanScoreResult(
                    row_idx=row_idx,
                    amb_idx=amb_idx,
                    source=source,
                    gold_form=gold_form,
                    forms=forms,
                    headwords=hw_dict,
                    raw_scores={f: round(v, 4) for f, v in raw_dict.items()},
                    q_teacher={f: round(v, 6) for f, v in q_teacher.items()},
                    top_form=top_form,
                    norm_entropy=round(norm_h, 4),
                    p_max=round(p_max, 4),
                    p_gold=round(p_gold, 4),
                    gate_passed=gate_passed,
                    gate_reason=gate_reason,
                    blended_soft=blended,
                )
            )
        return results


def run_stage2_teacher_scoring(
    rows: list[dict[str, Any]],
    hard_spans: list[dict[str, Any]],
    store: CandidateStore,
    stage2_path: Path,
    *,
    teacher_model: str = DEFAULT_TEACHER,
    load_in_4bit: bool = True,
    device: str = "cuda",
    max_cands: int = 6,
    teacher_batch_size: int = 32,
    prior_beta: float = 0.5,
    teacher_temp: float = 2.5,
    blend_alpha: float = 0.5,
    chunk_spans: int = 64,
    resume: bool = True,
) -> dict[tuple[int, int], dict[str, Any]]:
    """Run resumable Stage 2 teacher scoring over mined hard spans."""
    cached: dict[tuple[int, int], dict[str, Any]] = {}
    if resume and stage2_path.exists():
        with stage2_path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                cached[(int(rec["row_idx"]), int(rec["amb_idx"]))] = rec
        console.print(f"Resumed {len(cached):,} scored spans from {stage2_path}")

    # Resolve remaining eligible hard spans
    pending_specs: list[tuple[int, int, str, int, int, str, str, list[Candidate]]] = []
    n_ineligible = 0
    row_lattice_cache: dict[int, list[tuple[int, int, LatticeSpan]]] = {}

    for h in hard_spans:
        r_idx = int(h["row_idx"])
        amb_idx = int(h["amb_idx"])
        if (r_idx, amb_idx) in cached:
            continue
        r = rows[r_idx]
        prof = profile_from_dict(r["profile"])
        if r_idx not in row_lattice_cache:
            row_lattice_cache[r_idx] = locate_amb_span_offsets(build_lattice(r["modern"], prof))
        amb_list = row_lattice_cache[r_idx]
        if amb_idx >= len(amb_list):
            n_ineligible += 1
            continue
        b, e, sp = amb_list[amb_idx]
        all_cands = store.candidates(sp, prof)[:-1]
        ranked = sorted(all_cands, key=lambda c: (not c.allowed, -c.log_prior))[:max_cands]
        allowed = [c for c in ranked if c.allowed]
        if not is_eligible_kana_span(sp.source, allowed):
            n_ineligible += 1
            continue
        pending_specs.append(
            (r_idx, amb_idx, r["modern"], b, e, sp.source, h["gold_form"], allowed)
        )
    row_lattice_cache.clear()

    console.print(
        f"[bold cyan]Stage 2:[/bold cyan] Scoring {len(pending_specs):,} eligible hard spans "
        f"(cached={len(cached):,}, skipped_ineligible={n_ineligible:,})"
    )

    if not pending_specs:
        return cached

    teacher = KanjiSubstitutionTeacher(
        model_id=teacher_model,
        load_in_4bit=load_in_4bit,
        device=device,
        max_batch=teacher_batch_size,
        prior_beta=prior_beta,
        teacher_temp=teacher_temp,
        blend_alpha=blend_alpha,
    )

    t0 = time.time()
    n_done = 0
    n_passed = 0
    stage2_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if (resume and stage2_path.exists()) else "w"
    try:
        with stage2_path.open(mode, encoding="utf-8") as fout:
            for s_idx in range(0, len(pending_specs), chunk_spans):
                chunk = pending_specs[s_idx : s_idx + chunk_spans]
                results = teacher.score_span_chunk(chunk)
                for res in results:
                    rec = {
                        "row_idx": res.row_idx,
                        "amb_idx": res.amb_idx,
                        "source": res.source,
                        "gold_form": res.gold_form,
                        "top_form": res.top_form,
                        "norm_entropy": res.norm_entropy,
                        "p_max": res.p_max,
                        "p_gold": res.p_gold,
                        "gate_passed": res.gate_passed,
                        "gate_reason": res.gate_reason,
                        "blended_soft": res.blended_soft,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cached[(res.row_idx, res.amb_idx)] = rec
                    n_done += 1
                    if res.gate_passed:
                        n_passed += 1
                fout.flush()
                if n_done % 512 == 0 or s_idx + chunk_spans >= len(pending_specs):
                    dt = max(time.time() - t0, 1e-3)
                    vram = (
                        torch.cuda.max_memory_allocated() / (1024.0**3)
                        if device.startswith("cuda")
                        else 0.0
                    )
                    console.print(
                        f"  Stage 2 progress: {n_done:,}/{len(pending_specs):,} "
                        f"({n_done / dt:.1f} spans/s) | gate_pass={n_passed:,} "
                        f"({100.0 * n_passed / max(n_done, 1):.1f}%) | "
                        f"VRAM={vram:.2f} GB | RSS={live_rss_gb():.2f} GB"
                    )
    finally:
        teacher.close()

    return cached


# ---- Stage 3: Assemble Final v7 KD Dataset ----


def write_v7_kd_dataset(
    rows: list[dict[str, Any]],
    teacher_scores: dict[tuple[int, int], dict[str, Any]],
    out_path: Path,
    w_soft: float = 0.5,
) -> tuple[int, int]:
    """Attach quality-gated blended soft targets and write `span_train_v7_kd.jsonl`."""
    n_attached = 0
    n_rejected = 0
    gate_reasons: Counter[str] = Counter()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fout:
        for r_idx, r in enumerate(rows):
            for lb in r.get("labels", []):
                key = (r_idx, int(lb["amb_idx"]))
                rec = teacher_scores.get(key)
                if rec is None:
                    continue
                if rec.get("gate_passed") and rec.get("blended_soft"):
                    lb["soft"] = rec["blended_soft"]
                    lb["w_soft"] = round(w_soft, 4)
                    n_attached += 1
                else:
                    n_rejected += 1
                    gate_reasons[rec.get("gate_reason", "unknown").split("(", 1)[0]] += 1
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_path)

    console.print(
        f"[bold green]Wrote {len(rows):,} rows -> {out_path}[/bold green]\n"
        f"  KD attached: {n_attached:,} (w_soft={w_soft}) | "
        f"quality-gate rejected: {n_rejected:,} ({dict(gate_reasons)})"
    )
    return n_attached, n_rejected


# ---- 10-Sentence Hard Semantic Smoke Test ----


def run_smoke_test(
    store_path: Path,
    teacher_model: str = DEFAULT_TEACHER,
    *,
    load_in_4bit: bool = True,
    device: str = "cuda",
    prior_beta: float = 0.5,
    teacher_temp: float = 2.5,
    blend_alpha: float = 0.5,
    max_cands: int = 6,
) -> None:
    """Verify Qwen3-Swallow-8B kanji-substitution on 10 hard semantic sentences."""
    store = CandidateStore(store_path)
    specs: list[tuple[int, int, str, int, int, str, str, list[Candidate]]] = []

    for s_idx, (sent, targets) in enumerate(SMOKE_TEST_SENTENCES):
        amb_list = locate_amb_span_offsets(build_lattice(sent, PROFILE_STANDARD))
        for src_want, gold_want, occ in targets:
            seen = 0
            found = None
            for ai, (b, e, sp) in enumerate(amb_list):
                if sp.source == src_want:
                    if seen == occ:
                        found = (ai, b, e, sp)
                        break
                    seen += 1
            if found is None:
                raise RuntimeError(f"Could not locate span {src_want!r}#{occ} in {sent!r}")
            ai, b, e, sp = found
            ranked = sorted(
                store.candidates(sp, PROFILE_STANDARD)[:-1],
                key=lambda c: (not c.allowed, -c.log_prior),
            )[:max_cands]
            allowed = [c for c in ranked if c.allowed]
            specs.append((s_idx, ai, sent, b, e, sp.source, gold_want, allowed))

    teacher = KanjiSubstitutionTeacher(
        model_id=teacher_model,
        load_in_4bit=load_in_4bit,
        device=device,
        max_batch=32,
        prior_beta=prior_beta,
        teacher_temp=teacher_temp,
        blend_alpha=blend_alpha,
    )
    try:
        # Warmup once, then time 3 repeats to report steady-state throughput
        results = teacher.score_span_chunk(specs)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t_bench = time.time()
        for _ in range(3):
            _ = teacher.score_span_chunk(specs)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        dt = time.time() - t_bench
        spans_per_sec = (3 * len(specs)) / max(dt, 1e-4)

        peak_vram = (
            torch.cuda.max_memory_allocated() / (1024.0**3)
            if device.startswith("cuda")
            else 0.0
        )
        rss = live_rss_gb()

        console.print("\n[bold cyan]=== 10-Sentence Hard Semantic Smoke Test ===[/bold cyan]")
        n_ok = 0
        n_gate = 0
        for spec, res in zip(specs, results, strict=True):
            sent = spec[2]
            ok = res.top_form == res.gold_form
            if ok:
                n_ok += 1
            if res.gate_passed:
                n_gate += 1
            mark = "[green]OK[/green]" if ok else "[yellow]MISS[/yellow]"
            gate_tag = "[green]PASS[/green]" if res.gate_passed else f"[dim]SKIP:{res.gate_reason}[/dim]"
            top2 = sorted(res.q_teacher.items(), key=lambda x: -x[1])[:2]
            top2_s = ", ".join(f"{f}({res.headwords[f][0]}):{p:.2f}" for f, p in top2)
            console.print(
                f"  {mark} [{res.source}] gold={res.gold_form} pred={res.top_form} "
                f"| {top2_s} | gate={gate_tag}"
            )
            console.print(f"       sent: {sent}")

        console.print(
            f"\n[bold]Summary:[/bold] model={teacher_model} (4bit={load_in_4bit})\n"
            f"  Accuracy: {n_ok}/{len(results)} spans ({100.0 * n_ok / len(results):.1f}%) "
            f"| Quality gate passed: {n_gate}/{len(results)}\n"
            f"  Throughput: {spans_per_sec:.1f} spans/sec "
            f"| Peak VRAM: {peak_vram:.2f} GB (<10 GB) | Live RSS: {rss:.2f} GB (<4 GB)"
        )
    finally:
        teacher.close()
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Active Qwen3-Swallow-8B Kanji-Substitution KD")
    mode_grp = parser.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--smoke-test", action="store_true", help="Run 10-sentence semantic smoke test")
    mode_grp.add_argument("--limit", type=int, help="Run full 3-stage pipeline on first N train rows")
    mode_grp.add_argument("--all", action="store_true", help="Run full 3-stage pipeline on all train rows")

    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--store", type=Path, default=DEFAULT_STORE)
    parser.add_argument("--out-file", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--ckpt-dir", type=Path, default=DEFAULT_CKPT_DIR)
    parser.add_argument("--ckpt-130m", type=Path, default=DEFAULT_CKPT_130M)
    parser.add_argument("--ckpt-310m", type=Path, default=DEFAULT_CKPT_310M)
    parser.add_argument("--temp-130m", type=float, default=1.004)
    parser.add_argument("--temp-310m", type=float, default=1.313)
    parser.add_argument("--risk-threshold", type=float, default=0.15)
    parser.add_argument("--max-hard-spans", type=int, default=25000)
    parser.add_argument("--teacher-model", type=str, default=DEFAULT_TEACHER)
    parser.add_argument("--no-4bit", action="store_true", help="Load teacher in BF16 instead of 4-bit NF4")
    parser.add_argument("--prior-beta", type=float, default=0.5)
    parser.add_argument("--teacher-temp", type=float, default=2.5)
    parser.add_argument("--w-soft", type=float, default=0.5)
    parser.add_argument("--blend-alpha", type=float, default=0.5)
    parser.add_argument("--stage1-batch-size", type=int, default=64)
    parser.add_argument("--teacher-batch-size", type=int, default=32)
    parser.add_argument("--max-cands", type=int, default=6)
    parser.add_argument("--skip-stage1", action="store_true", help="Reuse existing Stage 1 checkpoint")
    parser.add_argument("--no-resume", action="store_true", help="Restart Stage 2 from scratch")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    load_in_4bit = not args.no_4bit

    if args.smoke_test:
        run_smoke_test(
            store_path=args.store,
            teacher_model=args.teacher_model,
            load_in_4bit=load_in_4bit,
            device=args.device,
            prior_beta=args.prior_beta,
            teacher_temp=args.teacher_temp,
            blend_alpha=args.blend_alpha,
            max_cands=args.max_cands,
        )
        return

    t0 = time.time()
    store = CandidateStore(args.store)
    try:
        rows = load_and_clean_train_rows(args.train_file, limit=args.limit)
        stage1_path = args.ckpt_dir / "stage1_hard_spans.jsonl"
        stage2_path = args.ckpt_dir / "stage2_teacher_scores.jsonl"

        if args.skip_stage1 and stage1_path.exists():
            hard_spans = [
                json.loads(line)
                for line in stage1_path.open(encoding="utf-8")
                if line.strip()
            ]
            console.print(f"Loaded {len(hard_spans):,} mined spans from {stage1_path}")
        else:
            hard_spans = mine_stage1_hard_spans(
                rows,
                store,
                args.ckpt_130m,
                args.ckpt_310m,
                stage1_path,
                temp_130m=args.temp_130m,
                temp_310m=args.temp_310m,
                risk_threshold=args.risk_threshold,
                max_hard_spans=args.max_hard_spans,
                batch_size=args.stage1_batch_size,
                max_cands=args.max_cands,
                device=args.device,
            )

        teacher_scores = run_stage2_teacher_scoring(
            rows,
            hard_spans,
            store,
            stage2_path,
            teacher_model=args.teacher_model,
            load_in_4bit=load_in_4bit,
            device=args.device,
            max_cands=args.max_cands,
            teacher_batch_size=args.teacher_batch_size,
            prior_beta=args.prior_beta,
            teacher_temp=args.teacher_temp,
            blend_alpha=args.blend_alpha,
            resume=not args.no_resume,
        )

        write_v7_kd_dataset(rows, teacher_scores, args.out_file, w_soft=args.w_soft)
        console.print(f"[bold green]Pipeline finished in {(time.time() - t0) / 60:.2f} min![/bold green]")
    finally:
        store.close()


if __name__ == "__main__":
    main()
