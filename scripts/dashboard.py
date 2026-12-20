#!/usr/bin/env python3
"""Live Training Monitor + Interactive 正字・正仮名 Conversion Playground WebUI.

Zero external web dependencies (Python stdlib ThreadingHTTPServer + inline SVG charts).
Serves at http://0.0.0.0:8765 (LAN-accessible, mobile-friendly).

Tabs:
  1. Interactive Playground (`POST /api/convert`):
     - Powered by our ~8 ms CPU ONNX INT8 Hybrid Engine (zero GPU VRAM!)
     - Live profile switches: KAKIKAE (OFF/STANDARD/STRICT), JION (ON/OFF),
       YOU (CONSERVATIVE/YAU), SOKUON (SMALL/LARGE), KOUKI_IVS (ON/OFF)
     - Highlighted character conversion diff + per-span confidence & gloss breakdown
  2. Live Training Monitor & Benchmark Leaderboard:
     - Step-by-step loss curve + validation loss + throughput
     - Live 12-sentence Canary Probe + RTX 5070 Ti GPU telemetry
     - Full Benchmark Leaderboard across gold_v1, gold_v2_hard, gold_v3_ultimate, aozora_twins_test
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import resource
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from seiji_seikana.models.candidates import convert_with_prior
from seiji_seikana.orthography.profile import (
    JionMode,
    KakikaeMode,
    KanjiStandard,
    MazegakiMode,
    OrthographyProfile,
    SokuonMode,
    YouMode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPO_ROOT / "outputs"
METRICS_FILE = OUTPUTS_DIR / "live_metrics.jsonl"
BENCHMARKS_FILE = OUTPUTS_DIR / "benchmarks.json"
PUBLIC_BENCHMARKS_FILE = OUTPUTS_DIR / "public_benchmarks.json"
DASHBOARD_UI_FILE = Path(__file__).resolve().parent / "dashboard_ui.html"
SAMPLES_FILE = OUTPUTS_DIR / "live_samples.json"
CANARY_FILE = OUTPUTS_DIR / "live_canary.json"
STATUS_FILE = OUTPUTS_DIR / "run_status.json"
ONNX_DIR = REPO_ROOT / "checkpoints" / "onnx"

_CONVERTER_LOCK = threading.Lock()
_CONVERT_EXEC_LOCK = threading.Lock()
_HYBRID_CONVERTER: Any = None
_HYBRID_LOADED_MTIME: float = 0.0
_IDLE_REAPER_STARTED = False
_IDLE_REAPER_INTERVAL_SECONDS = 60.0
MAX_SEGMENT_GROUPS = 256
_VALID_KAKIKAE_VALUES = {m.value for m in KakikaeMode}


_LOG = logging.getLogger(__name__)


def _idle_reaper_loop() -> None:
    """Periodically unload idle 310M specialist sessions without racing active requests."""
    while True:
        time.sleep(_IDLE_REAPER_INTERVAL_SECONDS)
        conv = _HYBRID_CONVERTER
        if conv is None:
            continue
        with _CONVERT_EXEC_LOCK:
            try:
                conv.maybe_unload_specialists()
            except Exception:  # noqa: BLE001
                _LOG.debug("Idle specialist unload failed", exc_info=True)


def _ensure_idle_reaper_started() -> None:
    global _IDLE_REAPER_STARTED
    if _IDLE_REAPER_STARTED:
        return
    _IDLE_REAPER_STARTED = True
    t = threading.Thread(target=_idle_reaper_loop, name="specialist-idle-reaper", daemon=True)
    t.start()


def _current_rss_mb() -> float:
    """Read current process resident memory (RSS) in MiB without side effects."""
    try:
        statm = Path("/proc/self/statm").read_text(encoding="ascii").split()
        if len(statm) >= 2:
            pages = int(statm[1])
            page_size = os.sysconf("SC_PAGE_SIZE")
            return (pages * page_size) / (1024.0 * 1024.0)
    except (OSError, ValueError):
        _LOG.debug("Could not read /proc/self/statm", exc_info=True)
    try:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except (OSError, ValueError):
        return 0.0


def get_hybrid_converter() -> Any | None:
    """Lazy-load (and auto-reload on update) the CPU ONNX INT8 HybridSeijiConverter."""
    global _HYBRID_CONVERTER, _HYBRID_LOADED_MTIME
    meta_path = ONNX_DIR / "metadata.json"
    onnx_path = ONNX_DIR / "scorer.int8.onnx"
    watch_path = meta_path if meta_path.exists() else onnx_path
    if not watch_path.exists():
        return None
    mtime = watch_path.stat().st_mtime
    with _CONVERTER_LOCK:
        if _HYBRID_CONVERTER is None or mtime != _HYBRID_LOADED_MTIME:
            if _HYBRID_CONVERTER is not None and hasattr(_HYBRID_CONVERTER, "clear_cache"):
                _HYBRID_CONVERTER.clear_cache()
            from seiji_seikana.models.hybrid import HybridSeijiConverter

            _HYBRID_CONVERTER = HybridSeijiConverter(
                onnx_dir=ONNX_DIR,
                threads=4,
                lazy_specialists=True,
                specialist_idle_seconds=300.0,
            )
            _HYBRID_LOADED_MTIME = mtime
            _ensure_idle_reaper_started()
        return _HYBRID_CONVERTER


def query_gpu() -> dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=2,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return {
            "name": parts[0],
            "util_pct": float(parts[1]),
            "vram_used_mb": float(parts[2]),
            "vram_total_mb": float(parts[3]),
            "temp_c": float(parts[4]),
            "power_w": float(parts[5]),
            "power_limit_w": float(parts[6]),
        }
    except (subprocess.SubprocessError, OSError, ValueError, IndexError) as e:
        return {"error": str(e)}


def read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def read_metrics() -> list[dict[str, Any]]:
    if not METRICS_FILE.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for line in METRICS_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    except (OSError, json.JSONDecodeError):
        _LOG.debug("Failed to read metrics file", exc_info=True)
    return rows


def _parse_mazegaki(raw: Any, default: str = "off") -> MazegakiMode:
    if raw is None:
        return MazegakiMode(default)
    if isinstance(raw, bool):
        return MazegakiMode.ON if raw else MazegakiMode.OFF
    val = str(raw).strip().lower()
    if val in ("on", "true", "1"):
        return MazegakiMode.ON
    if val in ("off", "false", "0"):
        return MazegakiMode.OFF
    return MazegakiMode(val)


def _parse_profile(
    data: dict[str, Any],
    *,
    default_sokuon: str = "large",
    default_mazegaki: str = "off",
) -> OrthographyProfile:
    kakikae_raw = data.get("kakikae")
    if kakikae_raw is None:
        douon_raw = data.get("douon")
        if douon_raw is not None and str(douon_raw).lower() in _VALID_KAKIKAE_VALUES:
            kakikae_raw = douon_raw
    return OrthographyProfile(
        kanji_standard=(
            KanjiStandard.KOUKI_IVS if data.get("kouki_ivs") else KanjiStandard.SEIIJI_UNI
        ),
        kakikae=KakikaeMode(str(kakikae_raw if kakikae_raw is not None else "standard").lower()),
        mazegaki=_parse_mazegaki(data.get("mazegaki"), default=default_mazegaki),
        jion=JionMode(str(data.get("jion", "on")).lower()),
        you=YouMode(str(data.get("you", "conservative")).lower()),
        sokuon=SokuonMode(str(data.get("sokuon", default_sokuon)).lower()),
    )


def handle_health_payload() -> dict[str, Any]:
    """Return health & memory status without triggering lazy converter initialization."""
    conv = _HYBRID_CONVERTER
    if conv is not None:
        gpu_mode = bool(getattr(conv, "gpu_mode", False))
        gpu_available = bool(getattr(conv, "gpu_available", False))
        gpu_loaded = bool(getattr(conv, "gpu_loaded", False))
        gpu_vram_mb = round(float(getattr(conv, "gpu_vram_mb", 0.0)), 1)
        if gpu_mode:
            engine = "gpu_turbo"
        else:
            engine = "hybrid_cascade" if conv.fast_sess is not None else "onnx_int8"
        specialists_loaded = bool(conv.specialists_loaded)
    else:
        onnx_path = ONNX_DIR / "scorer.int8.onnx"
        if onnx_path.exists():
            meta = read_json(ONNX_DIR / "metadata.json", {})
            fast_path = meta.get("fast_onnx_int8") if isinstance(meta, dict) else None
            engine = (
                "hybrid_cascade" if (fast_path and Path(fast_path).exists()) else "onnx_int8"
            )
        else:
            engine = "prior_v0"
        specialists_loaded = False
        gpu_mode = False
        gpu_available = False
        gpu_loaded = False
        gpu_vram_mb = 0.0
    return {
        "ok": True,
        "engine": engine,
        "specialists_loaded": specialists_loaded,
        "gpu_available": gpu_available,
        "gpu_mode": gpu_mode,
        "gpu_loaded": gpu_loaded,
        "gpu_vram_mb": gpu_vram_mb,
        "rss_mb": round(_current_rss_mb(), 1),
    }


def handle_gpu_mode_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Toggle optional GPU Turbo Mode ON/OFF at runtime (0 MB VRAM when OFF)."""
    raw = data.get("enabled")
    if isinstance(raw, bool):
        enabled = raw
    elif isinstance(raw, str):
        enabled = raw.strip().lower() in ("1", "true", "on", "yes")
    else:
        enabled = bool(raw)
    conv = get_hybrid_converter()
    if conv is None or not hasattr(conv, "set_gpu_mode"):
        raise RuntimeError("Hybrid converter is not available")
    with _CONVERT_EXEC_LOCK:
        conv.set_gpu_mode(enabled)
    return handle_health_payload()


def handle_convert_payload(data: dict[str, Any]) -> dict[str, Any]:
    text = str(data.get("text", ""))
    profile = _parse_profile(data, default_sokuon="small", default_mazegaki="off")
    conv = get_hybrid_converter()
    if conv is not None:
        with _CONVERT_EXEC_LOCK:
            res = conv.convert_text(text, profile)
        return {
            "input": text,
            "output": res.output,
            "engine": res.engine_used,
            "latency_ms": round(res.latency_ms, 2),
            "risk": round(res.risk, 4),
            "null_won": res.null_won,
            "n_ambiguous": res.n_ambiguous,
            "control_tokens": profile.to_control_tokens(),
            "decisions": [
                {
                    "source": d.source,
                    "chosen": d.chosen,
                    "p_max": round(d.p_max, 4),
                    "null_prob": round(d.null_prob, 4),
                    "null_won": d.null_won,
                    "candidates": [
                        {"form": f, "gloss": g, "prob": round(p, 4)} for f, g, p in d.candidates
                    ],
                }
                for d in res.decisions
            ],
        }
    # Fallback to Prior v0 if ONNX not yet exported
    t0 = time.perf_counter()
    out_lines = [convert_with_prior(ln, profile) if ln.strip() else ln for ln in text.splitlines()]
    return {
        "input": text,
        "output": "\n".join(out_lines),
        "engine": "prior_v0",
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "risk": 0.0,
        "null_won": False,
        "n_ambiguous": 0,
        "control_tokens": profile.to_control_tokens(),
        "decisions": [],
    }


def handle_convert_batch_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Fast batch endpoint for browser extension DOM text-node conversion."""
    texts = data.get("texts")
    if not isinstance(texts, list):
        raise TypeError("'texts' must be a list of strings")
    profile = _parse_profile(data, default_sokuon="large", default_mazegaki="on")
    t0 = time.perf_counter()
    conv = get_hybrid_converter()

    # Preserve exact leading/trailing DOM whitespace and deduplicate unique stripped cores
    parsed: list[tuple[str, str, str] | None] = []
    unique_cores: list[str] = []
    core_to_idx: dict[str, int] = {}
    unique_raw: set[str] = set()
    for raw in texts:
        s = str(raw)
        if not s or not s.strip():
            parsed.append(None)
            continue
        unique_raw.add(s)
        lead_len = len(s) - len(s.lstrip())
        trail_len = len(s) - len(s.rstrip())
        lead = s[:lead_len]
        trail = s[len(s) - trail_len :] if trail_len > 0 else ""
        core = s[lead_len : len(s) - trail_len] if trail_len > 0 else s[lead_len:]
        if core not in core_to_idx:
            core_to_idx[core] = len(unique_cores)
            unique_cores.append(core)
        parsed.append((lead, core, trail))

    converted_cores: list[str] = []
    if unique_cores:
        with _CONVERT_EXEC_LOCK:
            if conv is not None:
                if hasattr(conv, "convert_batch"):
                    converted_cores = [r.output for r in conv.convert_batch(unique_cores, profile)]
                else:
                    converted_cores = [conv.convert_text(c, profile).output for c in unique_cores]
            else:
                converted_cores = [
                    "\n".join(
                        convert_with_prior(ln, profile) if ln.strip() else ln
                        for ln in c.splitlines()
                    )
                    for c in unique_cores
                ]

    outputs: list[str] = []
    for raw, entry in zip(texts, parsed, strict=True):
        if entry is None:
            outputs.append(str(raw))
        else:
            lead, core, trail = entry
            outputs.append(f"{lead}{converted_cores[core_to_idx[core]]}{trail}")

    return {
        "outputs": outputs,
        "count": len(outputs),
        "unique": len(unique_raw),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def handle_convert_segments_payload(data: dict[str, Any]) -> dict[str, Any]:
    """Paragraph-context segmented conversion endpoint for inline HTML DOM groups."""
    groups = data.get("groups")
    if not isinstance(groups, list):
        raise TypeError("'groups' must be a list of string lists")
    if len(groups) > MAX_SEGMENT_GROUPS:
        raise ValueError(f"Too many groups ({len(groups)} > max {MAX_SEGMENT_GROUPS})")
    profile = _parse_profile(data, default_sokuon="large", default_mazegaki="on")
    t0 = time.perf_counter()
    conv = get_hybrid_converter()

    normalized_groups: list[list[str]] = []
    unique_groups: list[list[str]] = []
    key_to_idx: dict[tuple[str, ...], int] = {}
    group_to_idx: list[int] = []

    for raw_grp in groups:
        if not isinstance(raw_grp, list):
            raise TypeError("Each item in 'groups' must be a list of strings")
        segs = [str(x) for x in raw_grp]
        normalized_groups.append(segs)
        if not segs or not any(s.strip() for s in segs):
            group_to_idx.append(-1)
            continue
        key = tuple(segs)
        u_idx = key_to_idx.get(key)
        if u_idx is None:
            u_idx = len(unique_groups)
            key_to_idx[key] = u_idx
            unique_groups.append(segs)
        group_to_idx.append(u_idx)

    converted_unique: list[list[str]] = []
    if unique_groups:
        with _CONVERT_EXEC_LOCK:
            if conv is not None:
                if hasattr(conv, "convert_segmented_batch"):
                    converted_unique = conv.convert_segmented_batch(unique_groups, profile)
                else:
                    converted_unique = [
                        conv.convert_segmented(segs, profile) for segs in unique_groups
                    ]
            else:
                for segs in unique_groups:
                    converted: list[str] = []
                    for s in segs:
                        if not s or not s.strip():
                            converted.append(s)
                            continue
                        lead_len = len(s) - len(s.lstrip())
                        trail_len = len(s) - len(s.rstrip())
                        lead = s[:lead_len]
                        trail = s[len(s) - trail_len :] if trail_len > 0 else ""
                        core = s[lead_len : len(s) - trail_len] if trail_len > 0 else s[lead_len:]
                        conv_core = "\n".join(
                            convert_with_prior(ln, profile) if ln.strip() else ln
                            for ln in core.splitlines()
                        )
                        converted.append(f"{lead}{conv_core}{trail}")
                    converted_unique.append(converted)

    out_groups = [
        segs if u_idx == -1 else list(converted_unique[u_idx])
        for segs, u_idx in zip(normalized_groups, group_to_idx, strict=True)
    ]

    return {
        "groups": out_groups,
        "count": len(out_groups),
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>正字・正仮名 — seiji-seikana Playground & Monitor</title>
<style>
  :root {
    --bg: #0b0d13;
    --card: #131722;
    --card2: #0f131e;
    --border: #232a3d;
    --text: #e6eaf2;
    --muted: #8b95ab;
    --accent: #7aa2f7;
    --green: #9ece6a;
    --amber: #e0af68;
    --red: #f7768e;
    --purple: #bb9af7;
    --cyan: #7dcfff;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 16px 20px;
    background: var(--bg); color: var(--text);
    font-family: "Inter", "Noto Sans JP", system-ui, -apple-system, sans-serif;
    line-height: 1.5;
  }
  header {
    display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;
    border-bottom: 1px solid var(--border); padding-bottom: 12px; margin-bottom: 14px;
  }
  h1 { margin: 0; font-size: 1.25rem; letter-spacing: 0.02em; }
  h1 span.jp { font-family: "Noto Serif JP", "Yu Mincho", serif; color: var(--amber); margin-right: 8px; }
  .tabs { display: flex; gap: 8px; margin-bottom: 16px; flex-wrap: wrap; }
  .tab-btn {
    padding: 8px 16px; border-radius: 10px; border: 1px solid var(--border);
    background: var(--card); color: var(--muted); font-weight: 600; font-size: 0.88rem;
    cursor: pointer; transition: all 0.15s;
  }
  .tab-btn.active { background: #1d263d; color: var(--text); border-color: var(--accent); }
  .tab-pane { display: none; }
  .tab-pane.active { display: block; }
  .badge {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 4px 11px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
    background: #192033; border: 1px solid var(--border);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--green); animation: pulse 1.5s infinite; }
  .dot.idle { background: var(--amber); animation: none; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.3; } }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin-bottom: 14px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 14px; margin-bottom: 14px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 15px 16px;
  }
  .card h2 {
    margin: 0 0 10px; font-size: 0.84rem; text-transform: uppercase;
    letter-spacing: 0.06em; color: var(--muted); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 6px;
  }
  .kpi-val { font-size: 1.5rem; font-weight: 700; font-variant-numeric: tabular-nums; }
  .kpi-sub { font-size: 0.78rem; color: var(--muted); margin-top: 3px; }
  .bar-bg { height: 7px; background: #1c2335; border-radius: 6px; overflow: hidden; margin-top: 8px; }
  .bar-fill { height: 100%; background: linear-gradient(90deg, var(--accent), var(--purple)); transition: width 0.4s; }
  .bar-fill.green { background: linear-gradient(90deg, #73daca, var(--green)); }
  .bar-fill.amber { background: linear-gradient(90deg, var(--amber), var(--red)); }
  svg.chart { width: 100%; height: 215px; display: block; background: #0e111a; border-radius: 8px; border: 1px solid #1d2436; }
  table { width: 100%; border-collapse: collapse; font-size: 0.82rem; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #1d2436; }
  th { color: var(--muted); font-weight: 600; font-size: 0.73rem; text-transform: uppercase; }
  td.num, th.num { text-align: right; }
  tr.best td { background: rgba(158, 206, 106, 0.09); }
  .canary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 10px; }
  .sample-item {
    border: 1px solid #1f273c; background: var(--card2); border-radius: 8px;
    padding: 9px 12px; font-size: 0.85rem;
  }
  .sample-item.pass { border-left: 3px solid var(--green); }
  .sample-item.fail { border-left: 3px solid var(--red); }
  .sample-item .tag { font-size: 0.72rem; color: var(--cyan); font-weight: 600; margin-bottom: 4px; display:flex; justify-content:space-between; }
  .sample-item .row { display: grid; grid-template-columns: 44px 1fr; gap: 8px; margin: 2px 0; font-family: "Noto Serif JP", "Hiragino Mincho ProN", serif; font-size: 0.92rem; }
  .lbl { color: var(--muted); font-family: monospace; font-size: 0.73rem; align-self: center; }
  .ok { color: var(--green); }
  .err { color: var(--red); }
  .diff-bad { background: rgba(247, 118, 142, 0.30); color: #ffb3c1; border-radius: 3px; padding: 0 1px; font-weight: 700; }
  .diff-good { color: #b9f27c; }
  .diff-chg { background: rgba(224, 175, 104, 0.22); color: #ffd58a; border-radius: 3px; padding: 0 1px; }
  .cat-bar-row { display: grid; grid-template-columns: 145px 1fr 56px; align-items: center; gap: 10px; margin: 5px 0; font-size: 0.81rem; }
  .cat-bar-track { height: 9px; background: #1c2233; border-radius: 5px; overflow: hidden; }
  .cat-bar-val { height: 100%; border-radius: 5px; transition: width 0.4s; }

  /* Playground styles */
  textarea.pg-input {
    width: 100%; min-height: 110px; padding: 12px; border-radius: 10px;
    border: 1px solid var(--border); background: var(--card2); color: var(--text);
    font-family: "Noto Sans JP", system-ui, sans-serif; font-size: 1.02rem; line-height: 1.65;
    resize: vertical; outline: none;
  }
  textarea.pg-input:focus { border-color: var(--accent); }
  .pg-output {
    min-height: 110px; padding: 13px 14px; border-radius: 10px;
    border: 1px solid #2b344d; background: #0d111a; color: #f4f1e8;
    font-family: "Noto Serif JP", "Yu Mincho", "Hiragino Mincho ProN", serif;
    font-size: 1.15rem; line-height: 1.85; white-space: pre-wrap; word-break: break-word;
  }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; margin: 12px 0; align-items: center; }
  .ctrl-group {
    display: inline-flex; align-items: center; gap: 6px;
    background: var(--card2); border: 1px solid var(--border); border-radius: 8px; padding: 5px 9px;
    font-size: 0.8rem;
  }
  .ctrl-group label { color: var(--muted); font-weight: 600; font-size: 0.74rem; }
  .ctrl-group select {
    background: #171d2e; color: var(--text); border: 1px solid #2d3650; border-radius: 6px;
    padding: 3px 7px; font-size: 0.8rem;
  }
  .btn {
    padding: 7px 14px; border-radius: 8px; border: 1px solid var(--accent);
    background: rgba(122, 162, 247, 0.16); color: var(--text); font-weight: 600;
    cursor: pointer; font-size: 0.84rem;
  }
  .btn:hover { background: rgba(122, 162, 247, 0.28); }
  .btn.sec { border-color: var(--border); background: #192033; color: var(--muted); }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .chip {
    padding: 4px 10px; border-radius: 999px; font-size: 0.76rem; cursor: pointer;
    background: #171d2e; border: 1px solid var(--border); color: var(--cyan);
  }
  .chip:hover { border-color: var(--cyan); background: #1e2740; }
  .span-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 9px; margin-top: 10px; }
  .span-card {
    background: var(--card2); border: 1px solid var(--border); border-radius: 9px; padding: 9px 11px; font-size: 0.82rem;
  }
  .span-head { display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }
  .span-arrow { font-family: "Noto Serif JP", serif; font-size: 0.98rem; font-weight: 700; color: var(--amber); }
  .cand-row { display: grid; grid-template-columns: 74px 1fr 48px; gap: 6px; align-items: center; font-size: 0.77rem; margin: 2px 0; }
  .cand-bar { height: 6px; background: #1c2233; border-radius: 4px; overflow: hidden; }
  .cand-bar-fill { height: 100%; background: var(--accent); }
  .cand-bar-fill.top { background: var(--green); }
</style>
</head>
<body>
<header>
  <h1><span class="jp">正字・正仮名</span> seiji-seikana</h1>
  <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
    <span class="badge"><span id="status-dot" class="dot idle"></span><span id="status-text">Idle</span></span>
    <span class="badge" id="clock" style="color:var(--muted)">—</span>
  </div>
</header>

<div class="tabs">
  <button class="tab-btn active" onclick="switchTab('playground', this)">⚡ 変換プレイグラウンド (Live CPU ONNX)</button>
  <button class="tab-btn" onclick="switchTab('monitor', this)">📊 Monitor &amp; Leaderboard</button>
</div>

<!-- TAB 1: INTERACTIVE PLAYGROUND -->
<div id="tab-playground" class="tab-pane active">
  <div class="card" style="margin-bottom:14px;">
    <h2>
      <span>現代日本語 → 正字・正仮名 リアルタイム変換</span>
      <span id="pg-meta" style="color:var(--green); text-transform:none; font-family:monospace;">Ready</span>
    </h2>

    <div class="chips">
      <span class="chip" onclick="setExample('大きなじしんが起きたが、彼はじしんを失わなかった。')">地震 / 自信</span>
      <span class="chip" onclick="setExample('がいちゅうを防ぐ作業は、専門業者にがいちゅうした。')">害虫 / 外注</span>
      <span class="chip" onclick="setExample('弁護士が花弁を観察し、弁当を食べながら弁論した。')">1-to-N 弁 (辨/瓣/辯)</span>
      <span class="chip" onclick="setExample('委員会へ連絡し、編集と総合計画の障害を報告した。')">書きかえ切替</span>
      <span class="chip" onclick="setExample('甘いかしを食べながら、懐かしい歌のかしを思い出した。')">菓子 / 歌詞</span>
      <span class="chip" onclick="setExample('明日は早く起きて新しい本を読もうと思い、まず朝ごはんを食べよう。')">推量 よう</span>
      <span class="chip" onclick="setExample('強い刺激が思考の根底を揺さぶり、文化の退廃を防いだ。')">厳格 書きかえ</span>
    </div>

    <div class="controls">
      <div class="ctrl-group">
        <label>KAKIKAE</label>
        <select id="opt-kakikae" onchange="runConvert()">
          <option value="off">OFF (正字のみ)</option>
          <option value="standard" selected>STANDARD (聯絡・編輯)</option>
          <option value="strict">STRICT (刺戟・浸蝕)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label>JION</label>
        <select id="opt-jion" onchange="runConvert()">
          <option value="on" selected>ON (字音仮名遣い)</option>
          <option value="off">OFF (和語のみ)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label>YOU</label>
        <select id="opt-you" onchange="runConvert()">
          <option value="conservative" selected>CONSERVATIVE (食べよう)</option>
          <option value="yau">YAU (食べやう)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label>SOKUON</label>
        <select id="opt-sokuon" onchange="runConvert()">
          <option value="large" selected>LARGE (言つて・とうきやう)</option>
          <option value="small">SMALL (言って・とうきゃう)</option>
        </select>
      </div>
      <div class="ctrl-group">
        <label><input type="checkbox" id="opt-ivs" onchange="runConvert()" /> 康熙SVS</label>
      </div>
      <button class="btn" onclick="runConvert()">変換する</button>
      <button class="btn sec" onclick="copyOut()">コピー</button>
    </div>

    <div class="grid-2" style="margin-bottom:0;">
      <div>
        <div style="font-size:0.75rem;color:var(--muted);margin-bottom:4px;">入力（現代日本語）</div>
        <textarea id="pg-in" class="pg-input" placeholder="ここに現代日本語を入力してください..." oninput="debouncedConvert()">大きなじしんが起きたが、彼はじしんを失わなかった。弁護士が花弁を観察し、委員会へ連絡した。</textarea>
      </div>
      <div>
        <div style="font-size:0.75rem;color:var(--muted);margin-bottom:4px;">出力（正字・正仮名 · 変換箇所ハイライト）</div>
        <div id="pg-out" class="pg-output"></div>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>
      <span>曖昧スパン確信度 &amp; 候補内訳 (Bidirectional ModernBERT-ja INT8)</span>
      <span id="pg-span-count" style="color:var(--cyan); text-transform:none">0 spans</span>
    </h2>
    <div id="pg-spans" class="span-cards">
      <div style="color:var(--muted);font-size:0.84rem;">テキストを入力すると曖昧な箇所の候補確率が表示されます。</div>
    </div>
  </div>
</div>

<!-- TAB 2: LIVE MONITOR & LEADERBOARD -->
<div id="tab-monitor" class="tab-pane">
  <div class="grid-4">
    <div class="card">
      <h2>Step &amp; Throughput <span id="pct-label">0%</span></h2>
      <div class="kpi-val" id="step-val">—</div>
      <div class="kpi-sub" id="eta-val">Waiting for run...</div>
      <div class="bar-bg"><div class="bar-fill" id="prog-bar" style="width:0%"></div></div>
    </div>
    <div class="card">
      <h2>Live Loss (Train / Val)</h2>
      <div class="kpi-val" id="loss-val">—</div>
      <div class="kpi-sub" id="lr-val">LR: — · Speed: —</div>
    </div>
    <div class="card">
      <h2>Live Canary Probe</h2>
      <div class="kpi-val ok" id="canary-kpi">—</div>
      <div class="kpi-sub" id="canary-sub">Updates during LLM runs</div>
      <div class="bar-bg"><div class="bar-fill green" id="canary-bar" style="width:0%"></div></div>
    </div>
    <div class="card">
      <h2>GPU <span id="gpu-name" style="font-size:0.72rem;text-transform:none">RTX 5070 Ti</span></h2>
      <div class="kpi-val" id="vram-val">—</div>
      <div class="kpi-sub" id="gpu-sub">Util: — · Temp: — · Power: —</div>
      <div class="bar-bg"><div class="bar-fill amber" id="vram-bar" style="width:0%"></div></div>
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Step-by-Step Loss Curve <span id="pts-count" style="color:var(--muted)">0 pts</span></h2>
      <svg id="loss-chart" class="chart" viewBox="0 0 600 215"></svg>
    </div>
    <div class="card">
      <h2>Live Canary Accuracy Trajectory <span id="canary-pts" style="color:var(--green)">0 probes</span></h2>
      <svg id="canary-chart" class="chart" viewBox="0 0 600 215"></svg>
    </div>
  </div>

  <div class="grid-2">
    <div class="card" style="overflow-x:auto;">
      <h2>Benchmark Leaderboard</h2>
      <table id="bench-table">
        <thead>
          <tr>
            <th>Model / Stage</th>
            <th>Dataset</th>
            <th class="num">Exact%</th>
            <th class="num">CharAcc%</th>
            <th class="num">CER%</th>
            <th class="num">RT%</th>
          </tr>
        </thead>
        <tbody></tbody>
      </table>
    </div>
    <div class="card">
      <h2>Category Breakdown (Latest gold_v3_ultimate) <span id="cat-model" style="color:var(--cyan)">—</span></h2>
      <div id="cat-bars"></div>
    </div>
  </div>

  <div class="card" style="margin-bottom:14px;">
    <h2>
      Live Japanese Conversion Probe
      <span id="canary-meta" style="color:var(--cyan); text-transform:none">—</span>
    </h2>
    <div id="canary-grid" class="canary-grid">
      <div style="color:var(--muted);font-size:0.86rem;">No active canary probe.</div>
    </div>
  </div>
</div>

<script>
let lastRawOutput = "";
let debounceTimer = null;

function switchTab(name, btn) {
  document.querySelectorAll(".tab-pane").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".tab-btn").forEach(el => el.classList.remove("active"));
  document.getElementById("tab-" + name).classList.add("active");
  btn.classList.add("active");
}

function esc(s) {
  return String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
}

function setExample(txt) {
  document.getElementById("pg-in").value = txt;
  runConvert();
}

function copyOut() {
  if (!lastRawOutput) return;
  navigator.clipboard?.writeText(lastRawOutput);
}

function debouncedConvert() {
  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(runConvert, 140);
}

function highlightConverted(src, out) {
  const a = Array.from(src), b = Array.from(out);
  let html = "";
  for (let i = 0; i < b.length; i++) {
    if (i < a.length && a[i] === b[i]) {
      html += esc(b[i]);
    } else {
      html += `<span class="diff-chg">${esc(b[i])}</span>`;
    }
  }
  return html;
}

async function runConvert() {
  const payload = {
    text: document.getElementById("pg-in").value,
    kakikae: document.getElementById("opt-kakikae").value,
    jion: document.getElementById("opt-jion").value,
    you: document.getElementById("opt-you").value,
    sokuon: document.getElementById("opt-sokuon").value,
    kouki_ivs: document.getElementById("opt-ivs").checked,
  };
  try {
    const res = await fetch("/api/convert", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify(payload),
    });
    const d = await res.json();
    if (d.error) {
      document.getElementById("pg-meta").textContent = "Error: " + d.error;
      return;
    }
    lastRawOutput = d.output || "";
    document.getElementById("pg-out").innerHTML = highlightConverted(d.input || "", d.output || "");
    document.getElementById("pg-meta").textContent =
      `${d.engine} · ${d.latency_ms.toFixed(1)} ms · risk=${(d.risk*100).toFixed(1)}% · ${d.n_ambiguous} ambig`;
    const decs = d.decisions || [];
    document.getElementById("pg-span-count").textContent = `${decs.length} scored span${decs.length===1?'':'s'}`;
    if (!decs.length) {
      document.getElementById("pg-spans").innerHTML =
        `<div style="color:var(--green);font-size:0.84rem;">✓ 0-ambiguity deterministic fastpath (100% unambiguous).</div>`;
    } else {
      document.getElementById("pg-spans").innerHTML = decs.map(sp => {
        const rows = sp.candidates.slice(0, 4).map((c, idx) => {
          const isTop = c.form === sp.chosen;
          const pct = (c.prob * 100).toFixed(1);
          return `<div class="cand-row">
            <span style="font-family:'Noto Serif JP',serif;color:${isTop?'var(--green)':'var(--text)'};font-weight:${isTop?700:400}">${esc(c.form)}</span>
            <div>
              <div style="color:var(--muted);font-size:0.71rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${esc(c.gloss)}</div>
              <div class="cand-bar"><div class="cand-bar-fill ${isTop?'top':''}" style="width:${pct}%"></div></div>
            </div>
            <span style="text-align:right;font-variant-numeric:tabular-nums;color:${isTop?'var(--green)':'var(--muted)'}">${pct}%</span>
          </div>`;
        }).join("");
        return `<div class="span-card">
          <div class="span-head">
            <span class="span-arrow">${esc(sp.source)} → ${esc(sp.chosen)}</span>
            <span class="badge" style="padding:2px 8px;font-size:0.71rem;">${(sp.p_max*100).toFixed(1)}%</span>
          </div>
          ${rows}
        </div>`;
      }).join("");
    }
  } catch (e) {
    document.getElementById("pg-meta").textContent = "Error: " + e;
  }
}

function fmtEta(s) {
  if (s == null || !isFinite(s) || s < 0) return "—";
  const m = Math.floor(s / 60), sec = Math.floor(s % 60);
  if (m >= 60) return `${Math.floor(m/60)}h ${m%60}m`;
  return `${m}m ${sec}s`;
}

function highlightDiff(pred, gold) {
  if (pred === gold) return `<span class="diff-good">${esc(pred)}</span>`;
  const p = Array.from(pred), g = Array.from(gold);
  let out = "";
  for (let i = 0; i < p.length; i++) {
    out += (i < g.length && p[i] === g[i]) ? esc(p[i]) : `<span class="diff-bad">${esc(p[i])}</span>`;
  }
  return out || `<span class="diff-bad">(empty)</span>`;
}

function drawLossChart(metrics) {
  const svg = document.getElementById("loss-chart");
  const trainPts = metrics.filter(m => (m.loss ?? m.train_loss) != null);
  const evalPts = metrics.filter(m => m.eval_loss != null);
  document.getElementById("pts-count").textContent = `${trainPts.length} steps / ${evalPts.length} val`;
  if (trainPts.length < 1) {
    svg.innerHTML = `<text x="300" y="112" text-anchor="middle" fill="#636d83" font-size="13">Waiting for step 1...</text>`;
    return;
  }
  const padL = 48, padR = 16, padT = 16, padB = 26;
  const W = 600 - padL - padR, H = 215 - padT - padB;
  const maxX = Math.max(2, ...metrics.map(m => m.step || 1));
  const minX = Math.min(...metrics.map(m => m.step || 0));
  const allY = [...trainPts.map(m => m.loss ?? m.train_loss), ...evalPts.map(m => m.eval_loss)];
  const maxY = Math.max(...allY) * 1.06;
  const minY = Math.max(0, Math.min(...allY) * 0.85);
  const sx = x => padL + ((x - minX) / Math.max(1, maxX - minX)) * W;
  const sy = y => padT + H - ((y - minY) / Math.max(1e-6, maxY - minY)) * H;

  let html = "";
  for (let i = 0; i <= 4; i++) {
    const yv = minY + (maxY - minY) * (i / 4);
    const yp = sy(yv);
    html += `<line x1="${padL}" y1="${yp}" x2="${600-padR}" y2="${yp}" stroke="#1c2335" stroke-width="1"/>`;
    html += `<text x="${padL-6}" y="${yp+4}" text-anchor="end" fill="#6d778d" font-size="10">${yv.toFixed(3)}</text>`;
  }
  if (trainPts.length >= 2) {
    const trainPath = trainPts.map((p, i) => `${i===0?'M':'L'}${sx(p.step).toFixed(1)},${sy(p.loss ?? p.train_loss).toFixed(1)}`).join(" ");
    html += `<path d="${trainPath}" fill="none" stroke="#7aa2f7" stroke-width="2"/>`;
  }
  for (const p of evalPts) {
    html += `<circle cx="${sx(p.step).toFixed(1)}" cy="${sy(p.eval_loss).toFixed(1)}" r="4" fill="#9ece6a"/>`;
  }
  html += `<text x="${padL}" y="207" fill="#6d778d" font-size="10">step ${minX}</text>`;
  html += `<text x="${600-padR}" y="207" text-anchor="end" fill="#6d778d" font-size="10">step ${maxX}</text>`;
  svg.innerHTML = html;
}

function drawCanaryChart(history) {
  const svg = document.getElementById("canary-chart");
  document.getElementById("canary-pts").textContent = `${history.length} probe${history.length===1?'':'s'}`;
  if (!history.length) {
    svg.innerHTML = `<text x="300" y="112" text-anchor="middle" fill="#636d83" font-size="13">No canary history yet.</text>`;
    return;
  }
  const padL = 48, padR = 16, padT = 16, padB = 26;
  const W = 600 - padL - padR, H = 215 - padT - padB;
  const maxX = Math.max(20, ...history.map(h => h.step));
  const sx = x => padL + (x / Math.max(1, maxX)) * W;
  const sy = pct => padT + H - (pct / 100) * H;

  let html = "";
  for (const pct of [0, 25, 50, 75, 100]) {
    const yp = sy(pct);
    html += `<line x1="${padL}" y1="${yp}" x2="${600-padR}" y2="${yp}" stroke="#1c2335" stroke-width="1"/>`;
    html += `<text x="${padL-6}" y="${yp+4}" text-anchor="end" fill="#6d778d" font-size="10">${pct}%</text>`;
  }
  const exPts = history.map(h => ({x: sx(h.step), y: sy((h.exact/h.total)*100), h}));
  if (exPts.length >= 2) {
    html += `<path d="${exPts.map((p,i)=>`${i===0?'M':'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")}" fill="none" stroke="#9ece6a" stroke-width="2.5"/>`;
  }
  for (const p of exPts) {
    html += `<circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="4" fill="#9ece6a"/>`;
  }
  svg.innerHTML = html;
}

async function refresh() {
  try {
    const res = await fetch("/api/state");
    const data = await res.json();
    document.getElementById("clock").textContent = new Date().toLocaleTimeString();

    const st = data.status || {};
    document.getElementById("status-text").textContent = st.phase ? `${st.phase}: ${st.message || ""}` : "Idle";
    document.getElementById("status-dot").className = "dot" + (st.active ? "" : " idle");

    const g = data.gpu || {};
    if (!g.error) {
      document.getElementById("gpu-name").textContent = g.name.replace("NVIDIA GeForce ", "");
      const usedGb = (g.vram_used_mb / 1024).toFixed(2);
      const totGb = (g.vram_total_mb / 1024).toFixed(1);
      document.getElementById("vram-val").textContent = `${usedGb} / ${totGb} GB`;
      document.getElementById("vram-bar").style.width = `${(g.vram_used_mb / g.vram_total_mb * 100).toFixed(1)}%`;
      document.getElementById("gpu-sub").textContent = `Util: ${g.util_pct}% · Temp: ${g.temp_c}°C · ${g.power_w.toFixed(0)}W / ${g.power_limit_w.toFixed(0)}W`;
    }

    const metrics = data.metrics || [];
    drawLossChart(metrics);
    const lastTrain = [...metrics].reverse().find(m => (m.loss ?? m.train_loss) != null);
    const lastEval = [...metrics].reverse().find(m => m.eval_loss != null);
    if (lastTrain) {
      const maxS = lastTrain.max_steps || lastTrain.total_steps || 0;
      const pct = maxS ? (lastTrain.step / maxS * 100) : 0;
      document.getElementById("step-val").textContent = `${lastTrain.step} / ${maxS || "?"}`;
      document.getElementById("pct-label").textContent = `${pct.toFixed(1)}%`;
      document.getElementById("prog-bar").style.width = `${Math.min(100, pct).toFixed(1)}%`;
      const ep = lastTrain.epoch != null ? `Epoch ${Number(lastTrain.epoch).toFixed(1)}` : "";
      const spd = lastTrain.docs_per_sec ? `${Math.round(lastTrain.docs_per_sec)} docs/s` : (lastTrain.tok_s ? `${Math.round(lastTrain.tok_s)} tok/s` : "");
      const eta = lastTrain.eta_s != null ? `ETA ${fmtEta(lastTrain.eta_s)}` : "";
      document.getElementById("eta-val").textContent = [ep, spd, eta].filter(Boolean).join(" · ");
      const lv = lastTrain.loss ?? lastTrain.train_loss;
      const evStr = lastEval ? ` / ${lastEval.eval_loss.toFixed(4)}` : "";
      document.getElementById("loss-val").textContent = `${lv.toFixed(4)}${evStr}`;
      const lr = lastTrain.lr != null ? lastTrain.lr.toExponential(2) : "—";
      const acc = lastEval && lastEval.eval_span_acc != null ? ` · Dev SpanAcc ${(lastEval.eval_span_acc*100).toFixed(2)}%` : "";
      document.getElementById("lr-val").textContent = `LR: ${lr}${acc}`;
    }

    const canary = data.canary || {history: [], latest: null};
    drawCanaryChart(canary.history || []);
    if (canary.latest) {
      const c = canary.latest;
      const pct = (c.exact / c.total * 100);
      document.getElementById("canary-kpi").textContent = `${c.exact} / ${c.total} (${pct.toFixed(0)}%)`;
      document.getElementById("canary-sub").textContent = `Step ${c.step} · CharAcc ${(c.char_acc*100).toFixed(2)}%`;
      document.getElementById("canary-bar").style.width = `${pct.toFixed(1)}%`;
      document.getElementById("canary-meta").textContent = `${c.model} @ step ${c.step} — ${c.exact}/${c.total} exact`;
      document.getElementById("canary-grid").innerHTML = c.items.map(it => {
        const ok = it.pred === it.gold;
        return `<div class="sample-item ${ok ? 'pass' : 'fail'}">
          <div class="tag"><span>${esc(it.id)} · ${esc(it.category)}</span><span class="${ok?'ok':'err'}">${ok?'✓ EXACT':'✗ DIFF'}</span></div>
          <div class="row"><span class="lbl">IN</span><span>${esc(it.modern)}</span></div>
          <div class="row"><span class="lbl">GOLD</span><span class="ok">${esc(it.gold)}</span></div>
          <div class="row"><span class="lbl">OUT</span><span>${highlightDiff(it.pred, it.gold)}</span></div>
        </div>`;
      }).join("");
    }

    const benches = data.benchmarks || [];
    const tbody = document.querySelector("#bench-table tbody");
    const v3Benches = benches.filter(b => b.dataset === "gold_v3_ultimate");
    const bestV3 = v3Benches.length ? v3Benches.reduce((a, b) => (b.exact_acc > a.exact_acc ? b : a)) : null;
    tbody.innerHTML = benches.map(b => {
      const isBest = bestV3 && b === bestV3;
      return `<tr class="${isBest ? 'best' : ''}">
        <td><b>${esc(b.model)}</b></td>
        <td style="color:var(--muted)">${esc(b.dataset)} (${b.n})</td>
        <td class="num">${(b.exact_acc*100).toFixed(1)}%</td>
        <td class="num">${(b.char_acc*100).toFixed(2)}%</td>
        <td class="num">${(b.cer*100).toFixed(2)}%</td>
        <td class="num">${b.roundtrip_rate != null ? (b.roundtrip_rate*100).toFixed(1)+'%' : '—'}</td>
      </tr>`;
    }).join("");

    const withCats = [...v3Benches].reverse().find(b => b.categories && Object.keys(b.categories).length)
      || [...benches].reverse().find(b => b.categories && Object.keys(b.categories).length);
    if (withCats) {
      document.getElementById("cat-model").textContent = `${withCats.model} (${withCats.dataset})`;
      const cats = Object.entries(withCats.categories).sort((a, b) => a[0].localeCompare(b[0]));
      document.getElementById("cat-bars").innerHTML = cats.map(([k, v]) => {
        const pct = (v.exact_acc * 100);
        const col = pct >= 95 ? "#9ece6a" : pct >= 80 ? "#7aa2f7" : pct >= 50 ? "#e0af68" : "#f7768e";
        return `<div class="cat-bar-row">
          <div>${esc(k)} <span style="color:var(--muted)">(${v.n})</span></div>
          <div class="cat-bar-track"><div class="cat-bar-val" style="width:${pct.toFixed(1)}%;background:${col}"></div></div>
          <div style="text-align:right;font-weight:600;color:${col}">${pct.toFixed(1)}%</div>
        </div>`;
      }).join("");
    }
  } catch (e) {
    console.error(e);
  }
}

runConvert();
refresh();
setInterval(refresh, 2500);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(self, code: int, content_type: str, body: bytes) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self._send(204, "text/plain", b"")

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html_bytes = (
                DASHBOARD_UI_FILE.read_bytes()
                if DASHBOARD_UI_FILE.exists()
                else HTML_PAGE.encode("utf-8")
            )
            self._send(200, "text/html; charset=utf-8", html_bytes)
        elif self.path == "/api/health":
            payload = handle_health_payload()
            self._send(
                200,
                "application/json; charset=utf-8",
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            )
        elif self.path == "/api/state":
            payload = {
                "gpu": query_gpu(),
                "status": read_json(STATUS_FILE, {"active": False, "phase": "Idle", "message": ""}),
                "metrics": read_metrics(),
                "canary": read_json(CANARY_FILE, {"history": [], "latest": None}),
                "benchmarks": read_json(BENCHMARKS_FILE, []),
                "public_benchmarks": read_json(PUBLIC_BENCHMARKS_FILE, {}),
                "health": handle_health_payload(),
                "samples": read_json(SAMPLES_FILE, {}),
            }
            self._send(
                200,
                "application/json; charset=utf-8",
                json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            )
        else:
            self._send(404, "text/plain", b"Not Found")

    def do_POST(self) -> None:
        if self.path == "/api/convert":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(min(length, 262144))
                data = json.loads(raw.decode("utf-8")) if raw else {}
                out = handle_convert_payload(data)
                self._send(
                    200,
                    "application/json; charset=utf-8",
                    json.dumps(out, ensure_ascii=False).encode("utf-8"),
                )
            except Exception as e:  # noqa: BLE001
                self._send(
                    400,
                    "application/json; charset=utf-8",
                    json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8"),
                )
        elif self.path == "/api/convert_batch":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(min(length, 2_097_152))
                data = json.loads(raw.decode("utf-8")) if raw else {}
                out = handle_convert_batch_payload(data)
                self._send(
                    200,
                    "application/json; charset=utf-8",
                    json.dumps(out, ensure_ascii=False).encode("utf-8"),
                )
            except Exception as e:  # noqa: BLE001
                self._send(
                    400,
                    "application/json; charset=utf-8",
                    json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8"),
                )
        elif self.path == "/api/convert_segments":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(min(length, 2_097_152))
                data = json.loads(raw.decode("utf-8")) if raw else {}
                out = handle_convert_segments_payload(data)
                self._send(
                    200,
                    "application/json; charset=utf-8",
                    json.dumps(out, ensure_ascii=False).encode("utf-8"),
                )
            except Exception as e:  # noqa: BLE001
                self._send(
                    400,
                    "application/json; charset=utf-8",
                    json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8"),
                )
        elif self.path == "/api/gpu_mode":
            try:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(min(length, 16_384))
                data = json.loads(raw.decode("utf-8")) if raw else {}
                out = handle_gpu_mode_payload(data)
                self._send(
                    200,
                    "application/json; charset=utf-8",
                    json.dumps(out, ensure_ascii=False).encode("utf-8"),
                )
            except Exception as e:  # noqa: BLE001
                self._send(
                    400,
                    "application/json; charset=utf-8",
                    json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8"),
                )
        else:
            self._send(404, "text/plain", b"Not Found")


class FastThreadingHTTPServer(ThreadingHTTPServer):
    """Avoid Python HTTPServer's blocking socket.getfqdn() reverse-DNS stall on 0.0.0.0/VPN."""

    allow_reuse_address = True

    def server_bind(self) -> None:
        import socketserver

        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host or "0.0.0.0"
        self.server_port = port


def _warmup_fast_stage_bg() -> None:
    """Pre-load 130M fast stage + Sudachi/lexicon in background (keeps 310M unloaded)."""
    try:
        conv = get_hybrid_converter()
        if conv is not None:
            from seiji_seikana.orthography.profile import PROFILE_STANDARD

            with _CONVERT_EXEC_LOCK:
                # 0-ambiguity sentence warms Sudachi + lexicon without triggering 310M specialists
                conv.convert("学校で勉強する。", PROFILE_STANDARD)
            _LOG.info(
                "Background warmup ready (specialists_loaded=%s)",
                bool(getattr(conv, "specialists_loaded", False)),
            )
    except Exception:  # noqa: BLE001
        _LOG.debug("Background fast-stage warmup failed", exc_info=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    threading.Thread(
        target=_warmup_fast_stage_bg,
        name="fast-stage-warmup",
        daemon=True,
    ).start()
    server = FastThreadingHTTPServer((args.host, args.port), Handler)
    print(f"seiji-seikana dashboard running at http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
