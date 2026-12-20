"""Unit tests for paragraph-context segmented conversion, lazy specialist unloading,
and dashboard /api/convert_segments + /api/health endpoints (low-RAM stub ORT sessions).
"""

from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import pytest

from seiji_seikana.models.hybrid import (
    HybridSeijiConverter,
    _project_replacements_to_segments,
)
from seiji_seikana.orthography.profile import (
    PROFILE_STANDARD,
    KanjiStandard,
    OrthographyProfile,
    SokuonMode,
)


class _StubSession:
    """Lightweight stand-in for ort.InferenceSession that returns controllable logits."""

    def __init__(self, path: str, mode: str, score_fn: Any) -> None:
        self.path = path
        self.mode = mode
        self._score_fn = score_fn
        self.calls = 0

    def run(self, _output_names: list[str], feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        self.calls += 1
        cand_prior = feeds["cand_prior"]
        cand_ok = feeds["cand_ok"]
        logits = self._score_fn(self.mode, cand_prior, cand_ok)
        return [logits.astype(np.float32)]


def _make_stub_converter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score_fn: Any,
    *,
    lazy_specialists: bool = True,
    specialist_idle_seconds: float = 300.0,
    cascade_threshold: float = 0.05,
) -> tuple[HybridSeijiConverter, list[str]]:
    """Create a real HybridSeijiConverter backed by tiny stub ONNX files & sessions."""
    fast_p = tmp_path / "fast_130m.int8.onnx"
    spec1_p = tmp_path / "spec1_310m.int8.onnx"
    spec2_p = tmp_path / "spec2_310m.int8.onnx"
    for p in (fast_p, spec1_p, spec2_p):
        p.write_bytes(b"stub")

    meta = {
        "backbone": "sbintuitions/modernbert-ja-130m",
        "onnx_int8": str(spec2_p),
        "fast_onnx_int8": str(fast_p),
        "fast_temperature": 1.0,
        "cascade_threshold": cascade_threshold,
        "ensemble_fast_weight": 0.0,
        "temperature": 1.0,
        "specialists": [
            {"onnx_int8": str(spec1_p), "temperature": 1.0, "weight": 0.5},
            {"onnx_int8": str(spec2_p), "temperature": 1.0, "weight": 0.5},
        ],
    }
    (tmp_path / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")

    loaded_paths: list[str] = []

    def _fake_session(path: str, _opts: Any = None, providers: Any = None) -> _StubSession:
        loaded_paths.append(Path(path).name)
        mode = "fast" if Path(path).name == fast_p.name else "specialist"
        return _StubSession(path, mode, score_fn)

    monkeypatch.setattr(ort, "InferenceSession", _fake_session)
    conv = HybridSeijiConverter(
        onnx_dir=tmp_path,
        threads=1,
        lazy_specialists=lazy_specialists,
        specialist_idle_seconds=specialist_idle_seconds,
    )
    return conv, loaded_paths


def test_convert_segmented_inline_links_disambiguate_in_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two identical 'いる' spans in one paragraph resolve differently with full context."""

    def _score_two_iru(
        _mode: str, cand_prior: np.ndarray, cand_ok: np.ndarray
    ) -> np.ndarray:
        # "庭にいる猫は餌がいるので。" has 2 ambiguous 'いる' spans -> 3 cands each: (ゐる, いる, ∅)
        out = np.where(cand_ok, cand_prior, -1e4).astype(np.float32)
        if out.shape[1] == 6:
            # Span 0 ('庭にいる'): pick ゐる (index 0) with high confidence
            out[0, 0:3] = np.array([10.0, -5.0, -10.0], dtype=np.float32)
            # Span 1 ('餌がいる'): pick いる (index 1) with high confidence
            out[0, 3:6] = np.array([-5.0, 10.0, -10.0], dtype=np.float32)
        return out

    conv, _ = _make_stub_converter(tmp_path, monkeypatch, _score_two_iru)
    segs = ["庭に", "いる", "猫は餌が", "いる", "ので。"]
    out = conv.convert_segmented(segs, PROFILE_STANDARD)

    assert len(out) == len(segs)
    assert out == ["庭に", "ゐる", "猫は餌が", "いる", "ので。"]
    assert "".join(out) == conv.convert_text("".join(segs), PROFILE_STANDARD).output


def test_convert_segmented_context_kanji_across_tag_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """'画' + '期的な...' forms compound '画期的' -> '劃期的' split cleanly across tag boundary."""

    def _prior_score(_mode: str, cand_prior: np.ndarray, cand_ok: np.ndarray) -> np.ndarray:
        return np.where(cand_ok, cand_prior, -1e4).astype(np.float32)

    conv, _ = _make_stub_converter(tmp_path, monkeypatch, _prior_score)
    segs = ["画家は", "画面", "を細かく", "区画", "し、", "画", "期的な構図を生み出した。"]
    out = conv.convert_segmented(segs, PROFILE_STANDARD)

    assert len(out) == len(segs)
    assert out == ["畫家は", "畫面", "を細かく", "區劃", "し、", "劃", "期的な構圖を生み出した。"]
    assert "".join(out) == conv.convert_text("".join(segs), PROFILE_STANDARD).output


def test_convert_segmented_length_change_multisentece_and_whitespace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-sentence paragraphs, whitespace preservation, edge cases, and length-changing spans."""

    def _high_conf_first(_mode: str, cand_prior: np.ndarray, cand_ok: np.ndarray) -> np.ndarray:
        out = np.where(cand_ok, cand_prior, -1e4).astype(np.float32)
        if out.shape[1] >= 1:
            # Strongly favor top-prior candidate so 'きゅう' -> 'きふ' cleanly
            out[:, 0] += 8.0
        return out

    conv, _ = _make_stub_converter(tmp_path, monkeypatch, _high_conf_first)

    # Edge cases: empty list, all-whitespace, single segment with leading/trailing whitespace
    assert conv.convert_segmented([], PROFILE_STANDARD) == []
    assert conv.convert_segmented(["  ", "\n\t"], PROFILE_STANDARD) == ["  ", "\n\t"]
    assert conv.convert_segmented(["  \t画家と区画。\n  "], PROFILE_STANDARD) == [
        "  \t畫家と區劃。\n  "
    ]

    # Length-changing span across boundary: 'きゅう' (3 chars) -> 'きふ' (2 chars)
    segs_len_chg = ["きゅ", "う", "な坂"]
    out_len_chg = conv.convert_segmented(segs_len_chg, PROFILE_STANDARD)
    assert len(out_len_chg) == 3
    assert out_len_chg == ["き", "ふ", "な坂"]
    assert "".join(out_len_chg) == conv.convert_text("".join(segs_len_chg), PROFILE_STANDARD).output

    # 3-way split over 2-char replacement must still be 100% lossless
    segs_3way = ["き", "ゅ", "う", "な坂"]
    out_3way = conv.convert_segmented(segs_3way, PROFILE_STANDARD)
    assert len(out_3way) == 4
    assert "".join(out_3way) == "きふな坂"

    # Multi-sentence paragraph with newlines, empty segments, and preserved whitespace
    multi = [
        "  ",
        "画家は",
        "",
        "画面を描く。\n",
        "\tきゅ",
        "うな坂を",
        "登った。  ",
    ]
    prof_large = OrthographyProfile(sokuon=SokuonMode.LARGE)
    out_multi = conv.convert_segmented(multi, prof_large)
    assert len(out_multi) == len(multi)
    assert out_multi[0] == "  "
    assert out_multi[2] == ""
    assert out_multi[-1].endswith("  ")
    assert "".join(out_multi) == conv.convert_text("".join(multi), prof_large).output

    # KOUKI_IVS grapheme unit preservation across boundary (base kanji + IVS never split)
    ivs_profile = OrthographyProfile(kanji_standard=KanjiStandard.KOUKI_IVS)
    ivs_out = conv.convert_segmented(["神", "社へ行く。"], ivs_profile)
    assert len(ivs_out) == 2
    assert "".join(ivs_out) == conv.convert_text("神社へ行く。", ivs_profile).output
    # Ensure no segment starts with an orphaned variation selector
    for seg in ivs_out:
        if seg:
            assert not (0xE0100 <= ord(seg[0]) <= 0xE01EF)


def test_project_replacements_negative_rounding_overflow_is_lossless() -> None:
    """Proportional allocation clamps cleanly even when rounded counts exceed n_units."""
    segs = ["a", "b", "c", "d", "e"]
    ranges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    out = _project_replacements_to_segments(segs, ranges, [(0, 5, "XYZ")])
    assert len(out) == 5
    assert "".join(out) == "XYZ"


def test_lazy_specialists_load_on_escalation_and_unload_on_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """lazy_specialists=True keeps 310M unloaded at init, loads on escalation, and unloads when idle."""
    state = {"escalate": False}

    def _controlled_score(
        mode: str, cand_prior: np.ndarray, cand_ok: np.ndarray
    ) -> np.ndarray:
        out = np.where(cand_ok, cand_prior, -1e4).astype(np.float32)
        if mode == "fast":
            if state["escalate"]:
                # Near-tie logits -> high risk (~0.5) >= cascade_threshold -> triggers specialist escalation
                out[:, :] = np.where(cand_ok, 0.0, -1e4)
            else:
                # Very confident logits -> risk ~0 -> fast 130M handles directly
                out[:, :] = -10.0
                out[:, 0] = 12.0
        else:
            # Specialist strongly prefers candidate 0
            out[:, :] = -10.0
            out[:, 0] = 12.0
        return out

    conv, loaded_paths = _make_stub_converter(
        tmp_path,
        monkeypatch,
        _controlled_score,
        lazy_specialists=True,
        specialist_idle_seconds=60.0,
        cascade_threshold=0.05,
    )

    # 1. At init, ONLY fast_130m is loaded; specialists_loaded is False
    assert loaded_paths == ["fast_130m.int8.onnx"]
    assert conv.fast_sess is not None
    assert conv.specialists_loaded is False
    assert conv.maybe_unload_specialists() is False

    # 2. High-confidence sentence stays on 130M without loading specialists
    res_fast = conv.convert("庭にいる猫。", PROFILE_STANDARD)
    assert res_fast.engine_used == "onnx_130m"
    assert conv.specialists_loaded is False
    assert loaded_paths == ["fast_130m.int8.onnx"]

    # 3. Uncertain sentence escalates -> loads both 310M specialists on demand
    state["escalate"] = True
    conv.clear_cache()
    res_esc = conv.convert("庭にいる猫。", PROFILE_STANDARD)
    assert res_esc.engine_used == "ensemble_310m"
    assert conv.specialists_loaded is True
    assert loaded_paths == ["fast_130m.int8.onnx", "spec1_310m.int8.onnx", "spec2_310m.int8.onnx"]

    # 4. Before idle timeout, maybe_unload_specialists() keeps them resident
    assert conv.maybe_unload_specialists() is False
    assert conv.specialists_loaded is True

    # 5. Once idle > specialist_idle_seconds, maybe_unload_specialists() releases them cleanly
    conv._last_specialist_use = time.monotonic() - 120.0
    assert conv.maybe_unload_specialists() is True
    assert conv.specialists_loaded is False
    assert conv.fast_sess is not None  # 130M fast stage stays hot

    # 6. Subsequent escalation reloads specialists seamlessly
    conv.clear_cache()
    res_esc2 = conv.convert("庭にいる猫。", PROFILE_STANDARD)
    assert res_esc2.engine_used == "ensemble_310m"
    assert conv.specialists_loaded is True
    assert len(loaded_paths) == 5


def _load_dashboard_module() -> Any:
    dash_path = Path(__file__).resolve().parents[1] / "scripts" / "dashboard.py"
    spec = importlib.util.spec_from_file_location("seiji_dashboard_test", dash_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dashboard_health_and_convert_segments_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify /api/health avoids lazy loading and /api/convert_segments dedups & caps groups."""
    dash = _load_dashboard_module()

    # 1. Health check when converter is not yet loaded must NOT call get_hybrid_converter()
    dash._HYBRID_CONVERTER = None

    def _forbid_load() -> Any:
        raise AssertionError("handle_health_payload must not eagerly load the converter!")

    monkeypatch.setattr(dash, "get_hybrid_converter", _forbid_load)
    health = dash.handle_health_payload()
    assert health["ok"] is True
    assert health["specialists_loaded"] is False
    assert isinstance(health["rss_mb"], float) and health["rss_mb"] > 0.0
    assert health["engine"] in ("hybrid_cascade", "onnx_int8", "prior_v0")

    # 2. /api/convert_segments deduplicates identical groups, passes profile, and enforces max cap
    calls: list[tuple[list[str], OrthographyProfile]] = []

    class _FakeConv:
        fast_sess = object()
        specialists_loaded = True

        def convert_segmented(
            self, segs: list[str], profile: OrthographyProfile
        ) -> list[str]:
            calls.append((list(segs), profile))
            return [f"[{s}]" for s in segs]

    fake_conv = _FakeConv()
    dash._HYBRID_CONVERTER = fake_conv
    monkeypatch.setattr(dash, "get_hybrid_converter", lambda: fake_conv)

    health_loaded = dash.handle_health_payload()
    assert health_loaded["engine"] == "hybrid_cascade"
    assert health_loaded["specialists_loaded"] is True

    resp = dash.handle_convert_segments_payload(
        {
            "groups": [
                ["庭に", "いる"],
                ["庭に", "いる"],  # duplicate group -> should be deduplicated
                ["  ", "\n"],  # whitespace-only -> returned unchanged without model call
                ["画", "期的"],
            ],
            "jion": "off",
            "mazegaki": "on",
            "odoriji": "ignored",
        }
    )
    assert resp["count"] == 4
    assert resp["groups"] == [
        ["[庭に]", "[いる]"],
        ["[庭に]", "[いる]"],
        ["  ", "\n"],
        ["[画]", "[期的]"],
    ]
    assert isinstance(resp["latency_ms"], float)
    assert len(calls) == 2
    assert calls[0][1].sokuon == SokuonMode.LARGE  # default sokuon for segments is large
    assert calls[0][1].jion.value == "off"
    assert calls[0][1].mazegaki.value == "on"

    # Cap check (> 256 groups raises ValueError)
    with pytest.raises(ValueError, match="Too many groups"):
        dash.handle_convert_segments_payload({"groups": [["a"]] * (dash.MAX_SEGMENT_GROUPS + 1)})
