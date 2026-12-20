"""Verify that `llguidance` compiles our Japanese Ambiguity Lattice regexes cleanly."""

from __future__ import annotations

from pathlib import Path

import llguidance
import llguidance.hf
import pytest
from transformers import AutoTokenizer

from seiji_seikana.eval.metrics import load_benchmark
from seiji_seikana.models.constrained import lattice_to_regex
from seiji_seikana.orthography.profile import PROFILE_STANDARD
from seiji_seikana.orthography.symbolic import build_lattice

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
GOLD_PATH = Path(__file__).resolve().parents[1] / "data" / "benchmark" / "gold_v1.jsonl"


@pytest.mark.slow
def test_llguidance_accepts_gold_paths_on_qwen3_tokenizer() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    ll_tok = llguidance.hf.from_tokenizer(tok)
    examples = load_benchmark(GOLD_PATH)

    accepted = 0
    for ex in examples:
        spans = build_lattice(ex.modern, PROFILE_STANDARD)
        regex = lattice_to_regex(spans)
        grammar = llguidance.grammar_from("regex", regex)
        matcher = llguidance.LLMatcher(ll_tok, grammar)
        # Feed exact gold tokens and verify llguidance accepts every token!
        gold_ids = tok.encode(ex.seiji, add_special_tokens=False)
        ok = True
        for tid in gold_ids:
            if not matcher.consume_token(tid):
                ok = False
                break
        if ok and matcher.is_accepting():
            accepted += 1

    # Should match Lattice Oracle Recall (~98%+)
    assert accepted >= int(len(examples) * 0.95), f"Only {accepted}/{len(examples)} accepted by llguidance!"
