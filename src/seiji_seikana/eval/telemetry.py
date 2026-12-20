"""Telemetry helpers for writing live training/benchmark state to the WebUI dashboard."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from seiji_seikana.eval.metrics import EvalReport

REPO_ROOT = Path(__file__).resolve().parents[3]
OUTPUTS_DIR = REPO_ROOT / "outputs"
METRICS_FILE = OUTPUTS_DIR / "live_metrics.jsonl"
BENCHMARKS_FILE = OUTPUTS_DIR / "benchmarks.json"
SAMPLES_FILE = OUTPUTS_DIR / "live_samples.json"
CANARY_FILE = OUTPUTS_DIR / "live_canary.json"
STATUS_FILE = OUTPUTS_DIR / "run_status.json"


def set_status(phase: str, message: str, *, active: bool = True) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(
        json.dumps(
            {"active": active, "phase": phase, "message": message, "ts": time.time()},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def reset_metrics() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text("", encoding="utf-8")
    CANARY_FILE.write_text(json.dumps({"history": [], "latest": None}), encoding="utf-8")


def record_canary(
    step: int,
    model_label: str,
    exact: int,
    total: int,
    char_acc: float,
    items: list[dict[str, str]],
) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    data: dict[str, Any] = {"history": [], "latest": None}
    if CANARY_FILE.exists():
        try:
            data = json.loads(CANARY_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {"history": [], "latest": None}
    hist = [h for h in data.get("history", []) if h.get("step") != step]
    hist.append({"step": step, "exact": exact, "total": total, "char_acc": round(char_acc, 4), "ts": time.time()})
    data["history"] = hist
    data["latest"] = {
        "step": step,
        "model": model_label,
        "exact": exact,
        "total": total,
        "char_acc": round(char_acc, 4),
        "items": items,
        "ts": time.time(),
    }
    CANARY_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def append_metric(row: dict[str, Any]) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with METRICS_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def record_benchmark(
    model: str,
    dataset: str,
    report: EvalReport,
    *,
    samples: list[dict[str, str]] | None = None,
) -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    existing: list[dict[str, Any]] = []
    if BENCHMARKS_FILE.exists():
        try:
            existing = json.loads(BENCHMARKS_FILE.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing = []

    om = report.overall
    entry = {
        "model": model,
        "dataset": dataset,
        "n": om.total,
        "exact_acc": om.exact_acc,
        "char_acc": om.char_acc,
        "cer": om.cer,
        "roundtrip_rate": om.roundtrip_rate,
        "n_failures": len(report.failures),
        "failures": report.failures[:100],
        "categories": {
            cat: {
                "n": m.total,
                "exact_acc": m.exact_acc,
                "char_acc": m.char_acc,
                "cer": m.cer,
            }
            for cat, m in report.by_category.items()
        },
        "ts": time.time(),
    }
    # Replace if same (model, dataset) already exists
    existing = [e for e in existing if not (e.get("model") == model and e.get("dataset") == dataset)]
    existing.append(entry)
    BENCHMARKS_FILE.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")

    if samples is not None:
        SAMPLES_FILE.write_text(
            json.dumps({"model": model, "dataset": dataset, "items": samples}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
