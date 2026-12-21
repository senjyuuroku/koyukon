"""Bidirectional Gloss-Aware Lattice-Span Scorer (ModernBERT-ja-130m).

Architecture:
  <s> sentence (tokenizer split at ambiguous-span edges) </s>
  <mask> form_1 gloss_1 <mask> form_2 gloss_2 ... <mask> ∅ 該当なし ...

Key invariants:
  - Final output projection is zero-initialized, so at step 0 the scorer's logits
    equal the empirical corpus count prior (`cand_prior`) identically.
  - Pure ONNX-exportable forward pass (no dynamic Python loops or in-place ops).
  - 0-ambiguity sentences bypass the neural encoder completely.
"""

from __future__ import annotations

import threading
import weakref
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel

from seiji_seikana.models.candidates import NULL_FORM, Candidate, CandidateStore
from seiji_seikana.orthography.profile import (
    JionMode,
    KakikaeMode,
    MazegakiMode,
    OrthographyProfile,
    YouMode,
)
from seiji_seikana.orthography.projections import apply_projections
from seiji_seikana.orthography.symbolic import LatticeSpan, build_lattice

DEFAULT_BACKBONE = "sbintuitions/modernbert-ja-130m"
DEFAULT_MASK_TOKEN_ID = 5  # mask_token_id for sbintuitions/modernbert-ja-{130m,310m}
MAX_POS_LIMIT = 8191  # clamp < 8192 so ModernBERT RoPE never overflows
MAX_SPANS = 16
_AXES = (list(KakikaeMode), list(JionMode), list(YouMode), list(MazegakiMode))

ONNX_INPUT_NAMES: tuple[str, ...] = (
    "input_ids",
    "attention_mask",
    "seg_ids",
    "profile_ids",
    "span_start",
    "span_end",
    "cand_pos",
    "cand_prior",
    "cand_ok",
)

ONNX_INPUT_NAMES_V6: tuple[str, ...] = (*ONNX_INPUT_NAMES, "pos_ids", "cand_ids")

_TOK_REGISTRY: dict[int, weakref.ReferenceType[Any]] = {}
_TOK_REGISTRY_LOCK = threading.Lock()


def _batch_encode_ids(tok: Any, texts: list[str]) -> list[list[int]]:
    """Batch-tokenize strings without special tokens using Rust fast path when available."""
    if not texts:
        return []
    backend = getattr(tok, "backend_tokenizer", None)
    encode_batch_fast = getattr(backend, "encode_batch_fast", None)
    if callable(encode_batch_fast):
        encs = encode_batch_fast(texts, add_special_tokens=False)
        return [e.ids if t else [] for t, e in zip(texts, encs, strict=True)]
    return [tok(t, add_special_tokens=False)["input_ids"] if t else [] for t in texts]


def _on_tok_gc(_ref: Any, tok_id: int) -> None:
    with _TOK_REGISTRY_LOCK:
        if _TOK_REGISTRY.get(tok_id) is _ref:
            _TOK_REGISTRY.pop(tok_id, None)
            _cached_cand_piece_ids.cache_clear()


def _register_tok(tok: Any) -> int:
    tok_id = id(tok)
    ref = _TOK_REGISTRY.get(tok_id)
    if ref is not None and ref() is tok:
        return tok_id
    with _TOK_REGISTRY_LOCK:
        ref = _TOK_REGISTRY.get(tok_id)
        if ref is not None and ref() is tok:
            return tok_id
        try:
            _TOK_REGISTRY[tok_id] = weakref.ref(tok, lambda r, tid=tok_id: _on_tok_gc(r, tid))
        except TypeError:
            return -1
    return tok_id


@lru_cache(maxsize=65536)
def _cached_cand_piece_ids(tok_id: int, form: str, gloss: str) -> tuple[int, ...]:
    ref = _TOK_REGISTRY.get(tok_id)
    tok = ref() if ref is not None else None
    if tok is None:
        return ()
    parts = _batch_encode_ids(tok, [form, gloss])
    return (tok.mask_token_id, *parts[0], *parts[1])


def profile_ids(p: OrthographyProfile) -> list[int]:
    return [a.index(v) for a, v in zip(_AXES, (p.kakikae, p.jion, p.you, p.mazegaki), strict=True)]


def profile_from_dict(d: dict[str, str]) -> OrthographyProfile:
    return OrthographyProfile(
        kakikae=KakikaeMode(d.get("kakikae", "standard")),
        jion=JionMode(d.get("jion", "on")),
        you=YouMode(d.get("you", "conservative")),
        mazegaki=MazegakiMode(d.get("mazegaki", "off")),
    )


@dataclass
class Encoded:
    """Single-sentence encoded tensors & candidate metadata for LatticeSpanScorer."""

    input_ids: list[int]
    seg_ids: list[int]
    pos_ids: list[int]
    cand_ids: list[int]
    profile: list[int]
    span_start: list[int]
    span_end: list[int]
    cand_pos: list[int]
    cand_span: list[int]
    cand_prior: list[float]
    cand_ok: list[bool]
    amb_indices: list[int]  # lattice span index for each scored ambiguous span
    cands: list[list[Candidate]]


def default_max_len_for_backbone(backbone: str) -> int:
    """Return safe max sequence length for encode() given a backbone name."""
    low = backbone.lower()
    if any(k in low for k in ("seq512", "roberta-large-japanese", "ruri-large-v2", "deberta")):
        return 510
    return 768


def encode(
    text: str,
    spans: list[LatticeSpan],
    profile: OrthographyProfile,
    store: CandidateStore,
    tok: Any,
    max_cands: int = 6,
    max_len: int = 768,
    force_forms: dict[int, str] | None = None,
    only_spans: set[int] | None = None,
) -> Encoded:
    """Encode a sentence + its ambiguous lattice spans + glossed candidates in one pass."""
    amb: list[tuple[int, int, int, LatticeSpan]] = []
    pos = 0
    for sp_idx, s in enumerate(spans):
        if s.is_ambiguous:
            amb.append((pos, pos + len(s.source), sp_idx, s))
        pos += len(s.source)
    if pos != len(text):
        raise ValueError(f"lattice sources length {pos} != input text length {len(text)}")
    amb = amb[: MAX_SPANS - 1]

    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.cls_token_id
    eos_id = tok.eos_token_id if tok.eos_token_id is not None else tok.sep_token_id
    mask_id = tok.mask_token_id
    unk_id = tok.unk_token_id if tok.unk_token_id is not None else 0

    seg_texts: list[str] = []
    cur = 0
    for b, e, _, _ in amb:
        seg_texts.append(text[cur:b])
        seg_texts.append(text[b:e])
        cur = e
    seg_texts.append(text[cur:])
    seg_ids_list = _batch_encode_ids(tok, seg_texts)

    ids: list[int] = [bos_id]
    seg: list[int] = [0]
    bounds: list[tuple[int, int]] = []
    for i in range(1, len(amb) + 1):
        left = seg_ids_list[2 * (i - 1)]
        mid = seg_ids_list[2 * (i - 1) + 1] or [unk_id]
        ids.extend(left)
        seg.extend([0] * len(left))
        bounds.append((len(ids), len(ids) + len(mid) - 1))
        ids.extend(mid)
        seg.extend([i] * len(mid))
    tail = [*seg_ids_list[-1], eos_id]
    ids.extend(tail)
    seg.extend([0] * len(tail))

    sent_len = len(ids)
    out = Encoded(
        input_ids=ids,
        seg_ids=seg,
        pos_ids=[min(j, MAX_POS_LIMIT) for j in range(sent_len)],
        cand_ids=[0] * sent_len,
        profile=profile_ids(profile),
        span_start=[],
        span_end=[],
        cand_pos=[],
        cand_span=[],
        cand_prior=[],
        cand_ok=[],
        amb_indices=[],
        cands=[],
    )

    tok_id = _register_tok(tok)
    for i, (_, _, sp_idx, s) in enumerate(amb, start=1):
        if only_spans is not None and (i - 1) not in only_spans:
            continue
        real = store.candidates(s, profile)
        non_null = sorted(real[:-1], key=lambda c: (not c.allowed, -c.log_prior))
        chosen = non_null[:max_cands]
        # Ensure training gold form is never truncated if a span has > max_cands
        if force_forms is not None and (i - 1) in force_forms:
            want = force_forms[i - 1]
            if want != NULL_FORM and all(c.form != want for c in chosen):
                for c in non_null[max_cands:]:
                    if c.form == want:
                        chosen = [*chosen[:-1], c]
                        break
        cs = [*chosen, real[-1]]

        # Build candidate token pieces (from bounded LRU cache) and check max_len budget
        pieces: list[tuple[int, ...]] = []
        extra_len = 0
        if tok_id != -1:
            for c in cs:
                piece = _cached_cand_piece_ids(tok_id, c.form, c.gloss)
                pieces.append(piece)
                extra_len += len(piece)
        else:
            raw_parts = _batch_encode_ids(tok, [x for c in cs for x in (c.form, c.gloss)])
            for j in range(len(cs)):
                piece = (mask_id, *raw_parts[2 * j], *raw_parts[2 * j + 1])
                pieces.append(piece)
                extra_len += len(piece)
        if len(out.input_ids) + extra_len > max_len:
            break

        local_span_idx = len(out.cands)
        out.cands.append(cs)
        out.amb_indices.append(sp_idx)
        s_start = bounds[i - 1][0]
        for c, piece in zip(cs, pieces, strict=True):
            out.cand_pos.append(len(out.input_ids))
            cid = len(out.cand_pos)
            out.cand_span.append(local_span_idx)
            out.span_start.append(s_start)
            out.span_end.append(bounds[i - 1][1])
            out.cand_prior.append(c.log_prior)
            out.cand_ok.append(c.allowed)
            out.input_ids.extend(piece)
            out.seg_ids.extend([i] * len(piece))
            out.pos_ids.extend(min(s_start + j, MAX_POS_LIMIT) for j in range(len(piece)))
            out.cand_ids.extend([cid] * len(piece))

    return out


def collate_encoded(items: list[Encoded], pad_id: int) -> dict[str, torch.Tensor]:
    """Collate a batch of Encoded items into dense padded tensors."""
    bsz = len(items)
    max_t = max(len(it.input_ids) for it in items)
    max_c = max(max((len(it.cand_pos) for it in items), default=0), 1)

    input_ids = torch.full((bsz, max_t), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_t), dtype=torch.long)
    seg_ids = torch.zeros((bsz, max_t), dtype=torch.long)
    pos_ids = torch.zeros((bsz, max_t), dtype=torch.long)
    cand_ids = torch.zeros((bsz, max_t), dtype=torch.long)
    prof_ids = torch.zeros((bsz, len(_AXES)), dtype=torch.long)

    span_start = torch.zeros((bsz, max_c), dtype=torch.long)
    span_end = torch.zeros((bsz, max_c), dtype=torch.long)
    cand_pos = torch.zeros((bsz, max_c), dtype=torch.long)
    cand_prior = torch.zeros((bsz, max_c), dtype=torch.float32)
    cand_ok = torch.zeros((bsz, max_c), dtype=torch.bool)
    cand_valid = torch.zeros((bsz, max_c), dtype=torch.bool)

    for b, it in enumerate(items):
        t = len(it.input_ids)
        input_ids[b, :t] = torch.tensor(it.input_ids, dtype=torch.long)
        attention_mask[b, :t] = 1
        seg_ids[b, :t] = torch.tensor(it.seg_ids, dtype=torch.long)
        pos_ids[b, :t] = torch.tensor(it.pos_ids, dtype=torch.long)
        cand_ids[b, :t] = torch.tensor(it.cand_ids, dtype=torch.long)
        prof_ids[b] = torch.tensor(it.profile, dtype=torch.long)

        c = len(it.cand_pos)
        if c > 0:
            span_start[b, :c] = torch.tensor(it.span_start, dtype=torch.long)
            span_end[b, :c] = torch.tensor(it.span_end, dtype=torch.long)
            cand_pos[b, :c] = torch.tensor(it.cand_pos, dtype=torch.long)
            cand_prior[b, :c] = torch.tensor(it.cand_prior, dtype=torch.float32)
            cand_ok[b, :c] = torch.tensor(it.cand_ok, dtype=torch.bool)
            cand_valid[b, :c] = True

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
        "cand_valid": cand_valid,
    }


class LatticeSpanScorer(nn.Module):
    """ModernBERT-ja bidirectional span scorer initialized identically to the count prior."""

    def __init__(
        self,
        backbone: str = DEFAULT_BACKBONE,
        k: int = 256,
        attn: str = "sdpa",
        *,
        from_config_only: bool = False,
        context_window: bool = True,
        isolate_cands: bool = False,
        mask_id: int = DEFAULT_MASK_TOKEN_ID,
    ) -> None:
        super().__init__()
        self.context_window = context_window
        self.isolate_cands = isolate_cands
        self.mask_id = int(mask_id)
        if from_config_only:
            cfg = AutoConfig.from_pretrained(backbone)
            cfg._attn_implementation = attn
            self.encoder = AutoModel.from_config(cfg)
        else:
            self.encoder = AutoModel.from_pretrained(backbone, attn_implementation=attn)
        d = self.encoder.config.hidden_size
        self.span_tag = nn.Embedding(MAX_SPANS, d)
        self.profile = nn.ModuleList([nn.Embedding(len(a), d) for a in _AXES])
        self.span_proj = nn.Linear((4 if context_window else 2) * d, k)
        self.cand_proj = nn.Linear(d, k)
        self.out = nn.Sequential(
            nn.LayerNorm(3 * k),
            nn.Linear(3 * k, k),
            nn.GELU(),
            nn.Linear(k, 1),
        )
        self.prior_scale = nn.Parameter(torch.ones(()))
        for emb in (self.span_tag, *self.profile):
            nn.init.zeros_(emb.weight)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        seg_ids: torch.Tensor,
        profile_ids: torch.Tensor,
        span_start: torch.Tensor,
        span_end: torch.Tensor,
        cand_pos: torch.Tensor,
        cand_prior: torch.Tensor,
        cand_ok: torch.Tensor,
        pos_ids: torch.Tensor | None = None,
        cand_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        prof = (
            self.profile[0](profile_ids[:, 0])
            + self.profile[1](profile_ids[:, 1])
            + self.profile[2](profile_ids[:, 2])
            + self.profile[3](profile_ids[:, 3])
        )  # [B, d]
        x = self.encoder.get_input_embeddings()(input_ids) + self.span_tag(seg_ids)
        x = torch.cat([x[:, :1] + prof[:, None], x[:, 1:]], dim=1)
        if self.isolate_cands and pos_ids is not None and cand_ids is not None:
            q = cand_ids.unsqueeze(2)  # [B, T, 1]
            k = cand_ids.unsqueeze(1)  # [B, 1, T]
            same_span = seg_ids.unsqueeze(2) == seg_ids.unsqueeze(1)
            k_mask = (input_ids == self.mask_id).unsqueeze(1)
            allow = (k == 0) | ((q > 0) & (k > 0) & ((q == k) | (same_span & k_mask)))
            full = allow & attention_mask.bool().unsqueeze(1)  # [B, T, T]
            full_4d = full.unsqueeze(1)
            model_type = getattr(self.encoder.config, "model_type", "modernbert")
            if model_type == "modernbert":
                sw_cfg = getattr(self.encoder.config, "sliding_window", None)
                if sw_cfg is None:
                    sw = int(getattr(self.encoder.config, "local_attention", 128)) // 2
                else:
                    sw = int(sw_cfg)
                near = (pos_ids.unsqueeze(2) - pos_ids.unsqueeze(1)).abs() <= sw
                slide_4d = (full & near).unsqueeze(1)
                if self.encoder.config._attn_implementation == "sdpa":
                    enc_mask: Any = {
                        "full_attention": full_4d,
                        "sliding_attention": slide_4d,
                    }
                else:
                    zero = x.new_zeros(())
                    neg_inf = x.new_full((), torch.finfo(x.dtype).min)
                    enc_mask = {
                        "full_attention": torch.where(full_4d, zero, neg_inf),
                        "sliding_attention": torch.where(slide_4d, zero, neg_inf),
                    }
                pos_ids_enc = pos_ids
            else:
                # Standard RoBERTa / BERT / XLM-RoBERTa 4D isolation mask & safe position_ids
                max_pos_idx = int(getattr(self.encoder.config, "max_position_embeddings", 514)) - 1
                if model_type in ("roberta", "xlm-roberta"):
                    pad_off = int(getattr(self.encoder.config, "pad_token_id", 0) or 0) + 1
                    pos_ids_enc = (pos_ids + pad_off).clamp(max=max_pos_idx)
                else:
                    pos_ids_enc = pos_ids.clamp(max=max_pos_idx)
                if self.encoder.config._attn_implementation == "sdpa":
                    enc_mask = full_4d
                else:
                    zero = x.new_zeros(())
                    neg_inf = x.new_full((), torch.finfo(x.dtype).min)
                    enc_mask = torch.where(full_4d, zero, neg_inf)
            h = self.encoder(
                inputs_embeds=x,
                attention_mask=enc_mask,
                position_ids=pos_ids_enc,
            ).last_hidden_state
        else:
            h = self.encoder(inputs_embeds=x, attention_mask=attention_mask).last_hidden_state

        d = h.size(-1)
        s_start = h.gather(1, span_start.unsqueeze(-1).expand(-1, -1, d))
        s_end = h.gather(1, span_end.unsqueeze(-1).expand(-1, -1, d))
        if self.context_window:
            s_left_idx = (span_start - 1).clamp(min=0)
            s_right_idx = (span_end + 1).clamp(max=h.size(1) - 1)
            s_left = h.gather(1, s_left_idx.unsqueeze(-1).expand(-1, -1, d))
            s_right = h.gather(1, s_right_idx.unsqueeze(-1).expand(-1, -1, d))
            s_in = torch.cat([s_start, s_end, s_left, s_right], dim=-1)
        else:
            s_in = torch.cat([s_start, s_end], dim=-1)
        c_rep = h.gather(1, cand_pos.unsqueeze(-1).expand(-1, -1, d))

        s = self.span_proj(s_in)
        c = self.cand_proj(c_rep + prof[:, None])
        z = self.out(torch.cat([s, c, s * c], dim=-1)).squeeze(-1)
        return (z.float() + self.prior_scale.float() * cand_prior.float()).masked_fill(
            ~cand_ok, -1e4
        )


@dataclass
class SpanDecision:
    span_index: int
    source: str
    chosen: str
    p_max: float
    null_prob: float
    null_won: bool
    candidates: list[tuple[str, str, float]]  # (form, gloss, prob)


@dataclass
class ScorerOutput:
    output: str
    risk: float
    null_won: bool
    n_ambiguous: int
    decisions: list[SpanDecision]


def decode_encoded_logits(
    spans: list[LatticeSpan],
    enc: Encoded,
    logits_1d: torch.Tensor,
    profile: OrthographyProfile,
    store: CandidateStore,
    temperature: float = 1.0,
) -> ScorerOutput:
    """Decode per-candidate logits into final text + per-span confidence & risk."""
    scored_set = set(enc.amb_indices)
    chosen_forms = [
        store.best_candidate(sp, profile) if (sp.is_ambiguous and idx not in scored_set) else sp.best
        for idx, sp in enumerate(spans)
    ]
    decisions: list[SpanDecision] = []
    max_risk = 0.0
    any_null = False

    offset = 0
    for local_i, cs in enumerate(enc.cands):
        k = len(cs)
        sl = logits_1d[offset : offset + k].float() / max(temperature, 1e-4)
        offset += k
        probs = F.softmax(sl, dim=0).tolist()
        best_idx = int(torch.argmax(sl).item())
        best_c = cs[best_idx]
        null_p = probs[-1] if cs[-1].form == NULL_FORM else 0.0
        null_won = best_c.form == NULL_FORM

        # When NULL wins, still pick best non-null form as fallback default (hybrid router handles fallback)
        if null_won and k > 1:
            real_best_idx = int(torch.argmax(sl[:-1]).item())
            chosen_form = cs[real_best_idx].form
            p_top = probs[real_best_idx]
            any_null = True
        else:
            chosen_form = best_c.form
            p_top = probs[best_idx]

        sp_idx = enc.amb_indices[local_i]
        chosen_forms[sp_idx] = chosen_form
        risk = 1.0 - p_top
        max_risk = max(max_risk, risk)

        decisions.append(
            SpanDecision(
                span_index=sp_idx,
                source=spans[sp_idx].source,
                chosen=chosen_form,
                p_max=p_top,
                null_prob=null_p,
                null_won=null_won,
                candidates=[(c.form, c.gloss, p) for c, p in zip(cs, probs, strict=True)],
            )
        )

    canonical = "".join(chosen_forms)
    final = apply_projections(canonical, profile)
    return ScorerOutput(
        output=final,
        risk=max_risk,
        null_won=any_null,
        n_ambiguous=sum(1 for sp in spans if sp.is_ambiguous),
        decisions=decisions,
    )


@torch.no_grad()
def predict_batch(
    model: LatticeSpanScorer,
    texts: list[str],
    profile: OrthographyProfile,
    store: CandidateStore,
    tok: Any,
    device: torch.device | str = "cuda",
    batch_size: int = 64,
    max_cands: int = 6,
    temperature: float = 1.0,
) -> list[ScorerOutput]:
    """Run fast batched inference with 0-ambiguity fastpath."""
    results: list[ScorerOutput | None] = [None] * len(texts)
    to_score: list[tuple[int, list[LatticeSpan], Encoded]] = []
    max_pos_cfg = int(getattr(model.encoder.config, "max_position_embeddings", 768))
    max_len = min(768, max(256, max_pos_cfg - 4))

    for idx, text in enumerate(texts):
        spans = build_lattice(text, profile)
        if not any(s.is_ambiguous for s in spans):
            out = apply_projections("".join(s.best for s in spans), profile)
            results[idx] = ScorerOutput(
                output=out, risk=0.0, null_won=False, n_ambiguous=0, decisions=[]
            )
            continue
        enc = encode(text, spans, profile, store, tok, max_cands=max_cands, max_len=max_len)
        if not enc.cands:
            canonical = "".join(
                store.best_candidate(s, profile) if s.is_ambiguous else s.best for s in spans
            )
            results[idx] = ScorerOutput(
                output=apply_projections(canonical, profile),
                risk=0.0,
                null_won=False,
                n_ambiguous=sum(1 for s in spans if s.is_ambiguous),
                decisions=[],
            )
            continue
        to_score.append((idx, spans, enc))

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    use_bf16 = str(device).startswith("cuda") and torch.cuda.is_bf16_supported()

    for start in range(0, len(to_score), batch_size):
        chunk = to_score[start : start + batch_size]
        batch = collate_encoded([c[2] for c in chunk], pad_id=pad_id)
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
        logits_cpu = logits.detach().cpu()
        for b, (orig_idx, spans, enc) in enumerate(chunk):
            results[orig_idx] = decode_encoded_logits(
                spans, enc, logits_cpu[b, : len(enc.cand_pos)], profile, store, temperature=temperature
            )

    return [r for r in results if r is not None]
