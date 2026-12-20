"""Evaluation metrics and benchmark loader for seiji-seikana."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from seiji_seikana.orthography.reverse import seiji_to_modern


@dataclass(frozen=True)
class BenchmarkExample:
    id: str
    category: str
    modern: str
    seiji: str
    notes: str = ""


@dataclass
class CategoryMetrics:
    total: int = 0
    exact_matches: int = 0
    total_chars: int = 0
    edit_distance: int = 0
    kanji_total: int = 0
    kanji_errors: int = 0
    kana_total: int = 0
    kana_errors: int = 0
    roundtrip_passes: int = 0

    @property
    def exact_acc(self) -> float:
        return self.exact_matches / self.total if self.total else 0.0

    @property
    def cer(self) -> float:
        return self.edit_distance / self.total_chars if self.total_chars else 0.0

    @property
    def char_acc(self) -> float:
        return max(0.0, 1.0 - self.cer)

    @property
    def roundtrip_rate(self) -> float:
        return self.roundtrip_passes / self.total if self.total else 0.0


@dataclass
class EvalReport:
    overall: CategoryMetrics = field(default_factory=CategoryMetrics)
    by_category: dict[str, CategoryMetrics] = field(default_factory=lambda: defaultdict(CategoryMetrics))
    failures: list[dict[str, str]] = field(default_factory=list)


def is_kanji(ch: str) -> bool:
    code = ord(ch)
    return (0x4E00 <= code <= 0x9FFF) or (0x3400 <= code <= 0x4DBF) or (0x20000 <= code <= 0x2A6DF)


def is_kana(ch: str) -> bool:
    code = ord(ch)
    return (0x3040 <= code <= 0x309F) or (0x30A0 <= code <= 0x30FF)


def levenshtein(a: str, b: str) -> int:
    """Compute exact character-level Levenshtein edit distance."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


def load_benchmark(path: Path) -> list[BenchmarkExample]:
    """Load JSONL benchmark file."""
    examples: list[BenchmarkExample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            examples.append(
                BenchmarkExample(
                    id=row["id"],
                    category=row["category"],
                    modern=row["modern"],
                    seiji=row["seiji"],
                    notes=row.get("notes", row.get("note", "")),
                )
            )
    return examples


def evaluate_predictions(
    examples: list[BenchmarkExample],
    predictions: list[str],
) -> EvalReport:
    """Score predictions against gold examples across all metrics & categories."""
    if len(examples) != len(predictions):
        raise ValueError(f"Length mismatch: {len(examples)} examples vs {len(predictions)} predictions")

    report = EvalReport()
    for ex, pred in zip(examples, predictions, strict=True):
        ed = levenshtein(ex.seiji, pred)
        exact = pred == ex.seiji
        rt_back = seiji_to_modern(pred)
        rt_ok = rt_back == ex.modern

        # Script-specific edit distances (kanji-only / kana-only projections)
        gold_kanji = "".join(c for c in ex.seiji if is_kanji(c))
        pred_kanji = "".join(c for c in pred if is_kanji(c))
        kanji_ed = levenshtein(gold_kanji, pred_kanji)

        gold_kana = "".join(c for c in ex.seiji if is_kana(c))
        pred_kana = "".join(c for c in pred if is_kana(c))
        kana_ed = levenshtein(gold_kana, pred_kana)

        for bucket in (report.overall, report.by_category[ex.category]):
            bucket.total += 1
            bucket.exact_matches += int(exact)
            bucket.total_chars += len(ex.seiji)
            bucket.edit_distance += ed
            bucket.kanji_total += len(gold_kanji)
            bucket.kanji_errors += kanji_ed
            bucket.kana_total += len(gold_kana)
            bucket.kana_errors += kana_ed
            bucket.roundtrip_passes += int(rt_ok)

        if not exact:
            report.failures.append(
                {
                    "id": ex.id,
                    "category": ex.category,
                    "modern": ex.modern,
                    "gold": ex.seiji,
                    "pred": pred,
                    "roundtrip_ok": str(rt_ok),
                    "roundtrip_back": rt_back,
                }
            )

    return report
