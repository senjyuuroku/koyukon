"""Unit tests for LatticeSpanScorer invariants, v6 candidate isolation, and hybrid ORT feeds."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer, ModernBertConfig, ModernBertModel

from seiji_seikana.models.candidates import CandidateStore
from seiji_seikana.models.hybrid import HybridSeijiConverter
from seiji_seikana.models.span_scorer import (
    _AXES,
    DEFAULT_BACKBONE,
    MAX_SPANS,
    ONNX_INPUT_NAMES,
    ONNX_INPUT_NAMES_V6,
    LatticeSpanScorer,
    collate_encoded,
    encode,
)
from seiji_seikana.orthography.profile import PROFILE_STANDARD, JionMode, OrthographyProfile
from seiji_seikana.orthography.symbolic import build_lattice


def _make_tiny_v6_scorer(tok, attn: str, *, isolate_cands: bool = True) -> LatticeSpanScorer:
    """Build a tiny 4-layer ModernBERT LatticeSpanScorer for fast low-RAM unit tests."""
    cfg = ModernBertConfig(
        vocab_size=tok.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        global_attn_every_n_layers=2,
        local_attention=16,
        sliding_window=8,
        pad_token_id=tok.pad_token_id,
        bos_token_id=tok.bos_token_id,
        eos_token_id=tok.eos_token_id,
        cls_token_id=tok.cls_token_id,
        sep_token_id=tok.sep_token_id,
    )
    cfg._attn_implementation = attn
    m = object.__new__(LatticeSpanScorer)
    torch.nn.Module.__init__(m)
    m.context_window = True
    m.isolate_cands = isolate_cands
    m.mask_id = int(tok.mask_token_id)
    m.encoder = ModernBertModel(cfg)
    d = cfg.hidden_size
    k = 32
    m.span_tag = torch.nn.Embedding(MAX_SPANS, d)
    m.profile = torch.nn.ModuleList([torch.nn.Embedding(len(a), d) for a in _AXES])
    m.span_proj = torch.nn.Linear(4 * d, k)
    m.cand_proj = torch.nn.Linear(d, k)
    m.out = torch.nn.Sequential(
        torch.nn.LayerNorm(3 * k),
        torch.nn.Linear(3 * k, k),
        torch.nn.GELU(),
        torch.nn.Linear(k, 1),
    )
    m.prior_scale = torch.nn.Parameter(torch.ones(()))
    return m


def test_step0_equals_prior_and_invariances() -> None:
    tok = AutoTokenizer.from_pretrained(DEFAULT_BACKBONE)
    store = CandidateStore()

    # Use tiny random-init config? Wait: from_config_only with full config is fast on CPU for 2 sentences
    model = LatticeSpanScorer(DEFAULT_BACKBONE, attn="eager", from_config_only=True)
    model.eval()

    s1 = "大きなじしんが起きたので、じしんを失った。"
    s2 = "かじの現場から逃げ出した後、かじを済ませた。"
    e1 = encode(s1, build_lattice(s1, PROFILE_STANDARD), PROFILE_STANDARD, store, tok)
    e2 = encode(s2, build_lattice(s2, PROFILE_STANDARD), PROFILE_STANDARD, store, tok)

    # 1. Step-0 logits MUST equal exact cand_prior (for allowed candidates) and -1e4 (for disallowed)
    b1 = collate_encoded([e1], pad_id=tok.pad_token_id)
    with torch.no_grad():
        out1 = model(
            b1["input_ids"],
            b1["attention_mask"],
            b1["seg_ids"],
            b1["profile_ids"],
            b1["span_start"],
            b1["span_end"],
            b1["cand_pos"],
            b1["cand_prior"],
            b1["cand_ok"],
        )
    expected1 = b1["cand_prior"].masked_fill(~b1["cand_ok"], -1e4)
    assert torch.allclose(out1, expected1, atol=1e-5), (out1, expected1)

    # 2. Give final linear layer non-zero random weights to test padding & batch-order invariance!
    torch.manual_seed(0)
    torch.nn.init.normal_(model.out[-1].weight, std=0.05)
    torch.nn.init.normal_(model.out[-1].bias, std=0.05)

    b12 = collate_encoded([e1, e2], pad_id=tok.pad_token_id)
    b21 = collate_encoded([e2, e1], pad_id=tok.pad_token_id)
    with torch.no_grad():
        o_single = model(
            b1["input_ids"], b1["attention_mask"], b1["seg_ids"], b1["profile_ids"],
            b1["span_start"], b1["span_end"], b1["cand_pos"], b1["cand_prior"], b1["cand_ok"],
        )
        o_12 = model(
            b12["input_ids"], b12["attention_mask"], b12["seg_ids"], b12["profile_ids"],
            b12["span_start"], b12["span_end"], b12["cand_pos"], b12["cand_prior"], b12["cand_ok"],
        )
        o_21 = model(
            b21["input_ids"], b21["attention_mask"], b21["seg_ids"], b21["profile_ids"],
            b21["span_start"], b21["span_end"], b21["cand_pos"], b21["cand_prior"], b21["cand_ok"],
        )

    c1 = len(e1.cand_pos)
    c2 = len(e2.cand_pos)
    assert torch.allclose(o_single[0, :c1], o_12[0, :c1], atol=1e-4)
    assert torch.allclose(o_12[0, :c1], o_21[1, :c1], atol=1e-4)
    assert torch.allclose(o_12[1, :c2], o_21[0, :c2], atol=1e-4)

    # 3. Profile gating check: JION:OFF disables ぢしん for じしん
    p_joff = OrthographyProfile(jion=JionMode.OFF)
    e_joff = encode("じしんが起きた。", build_lattice("じしんが起きた。", p_joff), p_joff, store, tok)
    disallowed = [c.form for c in e_joff.cands[0] if not c.allowed]
    assert "ぢしん" in disallowed, e_joff.cands[0]


def test_v6_encode_and_collate_pos_and_cand_ids() -> None:
    tok = AutoTokenizer.from_pretrained(DEFAULT_BACKBONE)
    store = CandidateStore()

    s1 = "大きなじしんが起きたので、じしんを失った。"
    s2 = "じしんが起きた。"
    e1 = encode(s1, build_lattice(s1, PROFILE_STANDARD), PROFILE_STANDARD, store, tok)
    e2 = encode(s2, build_lattice(s2, PROFILE_STANDARD), PROFILE_STANDARD, store, tok)

    for enc in (e1, e2):
        n_tok = len(enc.input_ids)
        assert len(enc.pos_ids) == n_tok
        assert len(enc.cand_ids) == n_tok
        assert all(0 <= p < 8192 for p in enc.pos_ids)

        sent_len = enc.cand_pos[0]
        assert enc.pos_ids[:sent_len] == list(range(sent_len))
        assert enc.cand_ids[:sent_len] == [0] * sent_len

        n_cands = len(enc.cand_pos)
        for ci in range(n_cands):
            start_t = enc.cand_pos[ci]
            end_t = enc.cand_pos[ci + 1] if ci + 1 < n_cands else n_tok
            s_start = enc.span_start[ci]
            piece_len = end_t - start_t
            assert enc.pos_ids[start_t:end_t] == [s_start + j for j in range(piece_len)]
            assert enc.cand_ids[start_t:end_t] == [ci + 1] * piece_len

    batch = collate_encoded([e1, e2], pad_id=tok.pad_token_id)
    assert batch["pos_ids"].dtype == torch.long
    assert batch["cand_ids"].dtype == torch.long
    assert batch["pos_ids"].shape == batch["input_ids"].shape
    assert batch["cand_ids"].shape == batch["input_ids"].shape

    # Padding positions must be zero-padded for pos_ids and cand_ids
    t2 = len(e2.input_ids)
    assert t2 < batch["input_ids"].shape[1]
    assert (batch["pos_ids"][1, t2:] == 0).all()
    assert (batch["cand_ids"][1, t2:] == 0).all()


def test_v6_isolate_cands_parity_isolation_and_onnx(tmp_path: Path) -> None:
    tok = AutoTokenizer.from_pretrained(DEFAULT_BACKBONE)
    store = CandidateStore()

    s1 = "大きなじしんが起きたので、じしんを失った。"
    s2 = "かじの現場から逃げ出した後、かじを済ませた。"
    e1 = encode(s1, build_lattice(s1, PROFILE_STANDARD), PROFILE_STANDARD, store, tok)
    e2 = encode(s2, build_lattice(s2, PROFILE_STANDARD), PROFILE_STANDARD, store, tok)
    assert len(e1.cands) >= 2

    torch.manual_seed(42)
    m_sdpa = _make_tiny_v6_scorer(tok, "sdpa", isolate_cands=True).eval()
    torch.nn.init.normal_(m_sdpa.out[-1].weight, std=0.2)
    torch.nn.init.normal_(m_sdpa.out[-1].bias, std=0.05)

    m_eager = _make_tiny_v6_scorer(tok, "eager", isolate_cands=True).eval()
    m_eager.load_state_dict(m_sdpa.state_dict())
    assert m_sdpa.encoder.config._attn_implementation == "sdpa"
    assert m_eager.encoder.config._attn_implementation == "eager"

    b12 = collate_encoded([e1, e2], pad_id=tok.pad_token_id)
    b21 = collate_encoded([e2, e1], pad_id=tok.pad_token_id)
    b1 = collate_encoded([e1], pad_id=tok.pad_token_id)

    inp12 = tuple(b12[n] for n in ONNX_INPUT_NAMES_V6)
    inp21 = tuple(b21[n] for n in ONNX_INPUT_NAMES_V6)
    inp1 = tuple(b1[n] for n in ONNX_INPUT_NAMES_V6)

    with torch.no_grad():
        y_sdpa = m_sdpa(*inp12)
        y_eager = m_eager(*inp12)
        y_21 = m_sdpa(*inp21)
        y_single = m_sdpa(*inp1)

    # 1. sdpa vs eager numerical parity
    assert (y_sdpa - y_eager).abs().max().item() < 1e-4

    # 2. Padding & batch-order invariance with isolate_cands=True
    c1 = len(e1.cand_pos)
    c2 = len(e2.cand_pos)
    assert torch.allclose(y_single[0, :c1], y_sdpa[0, :c1], atol=1e-4)
    assert torch.allclose(y_sdpa[0, :c1], y_21[1, :c1], atol=1e-4)
    assert torch.allclose(y_sdpa[1, :c2], y_21[0, :c2], atol=1e-4)

    # 3. Strict candidate isolation: perturbing span 2 gloss tokens causes 0.0000 change to span 1 logits
    b1_pert = {k: v.clone() for k, v in b1.items()}
    span2_gloss_mask = (
        (b1["seg_ids"][0] == 2)
        & (b1["cand_ids"][0] > 0)
        & (b1["input_ids"][0] != tok.mask_token_id)
    )
    assert span2_gloss_mask.any()
    b1_pert["input_ids"][0, span2_gloss_mask] = 123

    with torch.no_grad():
        y_eager_1 = m_eager(*inp1)
        y_pert_sdpa = m_sdpa(*tuple(b1_pert[n] for n in ONNX_INPUT_NAMES_V6))
        y_pert_eager = m_eager(*tuple(b1_pert[n] for n in ONNX_INPUT_NAMES_V6))

    n_span1_cands = len(e1.cands[0])
    assert (y_single[0, :n_span1_cands] - y_pert_sdpa[0, :n_span1_cands]).abs().max().item() == 0.0
    assert (y_eager_1[0, :n_span1_cands] - y_pert_eager[0, :n_span1_cands]).abs().max().item() == 0.0
    assert (y_single[0, n_span1_cands:c1] - y_pert_sdpa[0, n_span1_cands:c1]).abs().max().item() > 1e-6

    # 4. 11-input ONNX opset 18 export & ORT parity
    onnx_path = tmp_path / "tiny_v6.onnx"
    dyn_axes = {
        n: {0: "b", 1: "t"}
        for n in ("input_ids", "attention_mask", "seg_ids", "pos_ids", "cand_ids")
    }
    dyn_axes |= {
        n: {0: "b", 1: "c"}
        for n in ("span_start", "span_end", "cand_pos", "cand_prior", "cand_ok", "logits")
    }
    dyn_axes["profile_ids"] = {0: "b"}

    torch.onnx.export(
        m_eager,
        inp12,
        str(onnx_path),
        input_names=list(ONNX_INPUT_NAMES_V6),
        output_names=["logits"],
        dynamic_axes=dyn_axes,
        opset_version=18,
        dynamo=False,
    )
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert tuple(i.name for i in sess.get_inputs()) == ONNX_INPUT_NAMES_V6

    # Run via HybridSeijiConverter._run_ort to test end-to-end 11-input ORT execution
    conv = object.__new__(HybridSeijiConverter)
    conv.sess = sess
    conv._sess_input_names = {}
    y_ort_12 = conv._run_ort(b12)
    y_ort_1 = conv._run_ort(b1)
    assert float(np.abs(y_ort_12 - y_eager.numpy()).max()) < 1e-4
    assert float(np.abs(y_ort_1 - y_eager_1.numpy()).max()) < 1e-4


def test_hybrid_run_ort_dynamic_inputs() -> None:
    @dataclass
    class _FakeInput:
        name: str

    class _FakeSession:
        def __init__(self, input_names: tuple[str, ...]) -> None:
            self._input_names = input_names
            self.get_inputs_calls = 0
            self.last_feeds: dict[str, np.ndarray] = {}

        def get_inputs(self) -> list[_FakeInput]:
            self.get_inputs_calls += 1
            return [_FakeInput(n) for n in self._input_names]

        def run(self, outputs: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
            assert outputs == ["logits"]
            self.last_feeds = feeds
            bsz, n_c = feeds["cand_prior"].shape
            return [np.zeros((bsz, n_c), dtype=np.float32)]

    tok = AutoTokenizer.from_pretrained(DEFAULT_BACKBONE)
    store = CandidateStore()
    s1 = "大きなじしんが起きた。"
    e1 = encode(s1, build_lattice(s1, PROFILE_STANDARD), PROFILE_STANDARD, store, tok)
    batch = collate_encoded([e1], pad_id=tok.pad_token_id)

    sess_9 = _FakeSession(ONNX_INPUT_NAMES)
    sess_11 = _FakeSession(ONNX_INPUT_NAMES_V6)

    conv = object.__new__(HybridSeijiConverter)
    conv.sess = sess_9
    conv._sess_input_names = {}

    # 9-input legacy session receives ONLY the 9 legacy keys
    out9 = conv._run_ort(batch, sess_9)
    assert out9.shape == batch["cand_prior"].shape
    assert tuple(sess_9.last_feeds.keys()) == ONNX_INPUT_NAMES
    assert "pos_ids" not in sess_9.last_feeds
    assert "cand_ids" not in sess_9.last_feeds
    assert sess_9.last_feeds["cand_ok"].dtype == np.bool_
    assert sess_9.last_feeds["cand_prior"].dtype == np.float32
    assert sess_9.last_feeds["input_ids"].dtype == np.int64

    # 11-input v6 session receives all 11 keys including pos_ids & cand_ids
    out11 = conv._run_ort(batch, sess_11)
    assert out11.shape == batch["cand_prior"].shape
    assert tuple(sess_11.last_feeds.keys()) == ONNX_INPUT_NAMES_V6
    assert sess_11.last_feeds["pos_ids"].dtype == np.int64
    assert sess_11.last_feeds["cand_ids"].dtype == np.int64

    # Second call uses cached input names (no extra get_inputs() calls)
    conv._run_ort(batch, sess_9)
    conv._run_ort(batch, sess_11)
    assert sess_9.get_inputs_calls == 1
    assert sess_11.get_inputs_calls == 1
