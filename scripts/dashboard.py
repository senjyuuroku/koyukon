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
from urllib.parse import parse_qs, quote, urlparse

from seiji_seikana.epub import convert_epub_bytes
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


MAX_EPUB_BYTES = 64 * 1024 * 1024


class _PriorFallbackConverter:
    """Rules-only fallback converter for EPUB conversion when ONNX weights are absent."""

    def convert_segmented_batch(
        self, groups: list[list[str]], profile: OrthographyProfile
    ) -> list[list[str]]:
        out: list[list[str]] = []
        for segs in groups:
            out.append([convert_with_prior(s, profile) if s.strip() else s for s in segs])
        return out


def handle_convert_epub_payload(
    raw_bytes: bytes, params: dict[str, Any]
) -> tuple[bytes, dict[str, str]]:
    """Convert an uploaded EPUB binary in full paragraph context and return (epub_bytes, headers)."""
    if not raw_bytes:
        raise ValueError("Empty EPUB payload")
    profile = _parse_profile(params, default_sokuon="large", default_mazegaki="off")
    conv = get_hybrid_converter() or _PriorFallbackConverter()
    with _CONVERT_EXEC_LOCK:
        res = convert_epub_bytes(raw_bytes, conv, profile)
    orig_name = str(params.get("filename") or "book.epub")
    stem = orig_name[:-5] if orig_name.lower().endswith(".epub") else orig_name
    stem = stem.replace("/", "_").replace("\\", "_").replace("\r", "").replace("\n", "").strip()
    out_name = f"{stem or 'book'}_正字.epub"
    headers = {
        "Content-Disposition": f"attachment; filename=\"converted.epub\"; filename*=UTF-8''{quote(out_name)}",
        "X-Seiji-Docs": str(res.n_documents),
        "X-Seiji-Paragraphs": str(res.n_paragraphs),
        "X-Seiji-Chars": str(res.n_chars),
        "X-Seiji-Latency-Ms": f"{res.latency_ms:.1f}",
    }
    return res.epub_bytes, headers


HTML_PAGE = "<!DOCTYPE html><html><body><p>dashboard_ui.html not found.</p></body></html>"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send(
        self,
        code: int,
        content_type: str,
        body: bytes,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header(
            "Access-Control-Expose-Headers",
            "Content-Disposition, X-Seiji-Docs, X-Seiji-Paragraphs, X-Seiji-Chars, X-Seiji-Latency-Ms",
        )
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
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
        elif self.path.startswith("/api/convert_epub"):
            try:
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                params: dict[str, Any] = {k: v[0] for k, v in qs.items() if v}
                if "kouki_ivs" in params:
                    params["kouki_ivs"] = str(params["kouki_ivs"]).lower() in ("1", "true", "on")
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_EPUB_BYTES:
                    raise ValueError(f"EPUB must be between 1 B and {MAX_EPUB_BYTES // (1024 * 1024)} MB")
                raw = self.rfile.read(length)
                out_bytes, extra = handle_convert_epub_payload(raw, params)
                self._send(200, "application/epub+zip", out_bytes, extra_headers=extra)
            except Exception as e:  # noqa: BLE001
                self._send(
                    400,
                    "application/json; charset=utf-8",
                    json.dumps({"error": str(e)}, ensure_ascii=False).encode("utf-8"),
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
        elif self.path.startswith("/api/convert_epub"):
            try:
                parsed = urlparse(self.path)
                qs = parse_qs(parsed.query)
                params: dict[str, Any] = {k: v[0] for k, v in qs.items() if v}
                if "kouki_ivs" in params:
                    params["kouki_ivs"] = str(params["kouki_ivs"]).lower() in ("1", "true", "on")
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > MAX_EPUB_BYTES:
                    raise ValueError(f"EPUB must be between 1 B and {MAX_EPUB_BYTES // (1024 * 1024)} MB")
                raw = self.rfile.read(length)
                out_bytes, extra = handle_convert_epub_payload(raw, params)
                self._send(200, "application/epub+zip", out_bytes, extra_headers=extra)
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
