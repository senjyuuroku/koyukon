"""Verify the entire gold_v1 benchmark satisfies strict schema & round-trip invariants."""

from __future__ import annotations

from pathlib import Path

from seiji_seikana.eval.metrics import load_benchmark
from seiji_seikana.orthography.reverse import seiji_to_modern

BENCHMARK_PATH = Path(__file__).resolve().parents[1] / "data" / "benchmark" / "gold_v1.jsonl"


def test_gold_v1_unique_ids_and_categories() -> None:
    examples = load_benchmark(BENCHMARK_PATH)
    assert len(examples) >= 75
    ids = [e.id for e in examples]
    assert len(ids) == len(set(ids)), "Duplicate benchmark IDs found"
    categories = {e.category for e in examples}
    assert len(categories) == 12


def test_gold_v1_roundtrip_invariant() -> None:
    """Every gold (modern, seiji) pair must satisfy seiji_to_modern(seiji) == modern."""
    examples = load_benchmark(BENCHMARK_PATH)
    failures: list[str] = []
    for ex in examples:
        got = seiji_to_modern(ex.seiji)
        if got != ex.modern:
            failures.append(f"[{ex.id} | {ex.category}] expected={ex.modern!r} got={got!r} (from {ex.seiji!r})")
    assert not failures, "Round-trip mismatches:\n" + "\n".join(failures)
