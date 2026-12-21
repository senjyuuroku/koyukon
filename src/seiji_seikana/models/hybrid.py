"""Production Hybrid Converter: 0-ambiguity fastpath -> ONNX INT8 CPU Span Scorer ->
optional confidence-gated 8B LLM fallback.

Runs on pure CPU (<10 ms p50, zero GPU VRAM) by default, making it ideal for both
`seiji-convert --engine hybrid` CLI usage and the live LAN WebUI playground.
"""

from __future__ import annotations

import ctypes
import gc
import json
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoTokenizer

from seiji_seikana.models.candidates import DEFAULT_CANDIDATE_STORE, CandidateStore
from seiji_seikana.models.span_scorer import (
    DEFAULT_BACKBONE,
    ONNX_INPUT_NAMES,
    Encoded,
    ScorerOutput,
    SpanDecision,
    collate_encoded,
    decode_encoded_logits,
    default_max_len_for_backbone,
    encode,
)
from seiji_seikana.orthography.profile import PROFILE_STANDARD, OrthographyProfile
from seiji_seikana.orthography.projections import apply_projections
from seiji_seikana.orthography.symbolic import REPO_ROOT, LatticeSpan, build_lattice

DEFAULT_ONNX_DIR = REPO_ROOT / "checkpoints" / "onnx"
DEFAULT_CACHE_MAXSIZE = 8192
DEFAULT_BATCH_WORKERS = 6
DEFAULT_DUP_SURFACE_RISK_THRESHOLD = 0.025


def _has_shared_homophone_root(amb_sources: list[str]) -> bool:
    """True when >= 2 ambiguous spans share a surface or 2-char hiragana homograph prefix
    (e.g. `あい` / `あい染め` / `あいの手`, or repeated `しょうかい`), signaling high risk of
    sibling-span context bleed on the fast 130M model.
    """
    if len(amb_sources) < 2:
        return False
    if len(amb_sources) != len(set(amb_sources)):
        return True
    kana_p2 = [
        s[:2]
        for s in amb_sources
        if len(s) >= 2 and "\u3041" <= s[0] <= "\u3096" and "\u3041" <= s[1] <= "\u3096"
    ]
    return len(kana_p2) != len(set(kana_p2))


@dataclass
class _PendingItem:
    u_idx: int
    text: str
    spans: list[LatticeSpan]
    n_amb: int
    enc: Encoded
    batch: dict[str, torch.Tensor]


def _pick_aggregate_engine(engines: set[str]) -> str:
    if "llm_fallback" in engines:
        return "llm_fallback"
    if "gpu_ensemble_310m" in engines:
        return "gpu_ensemble_310m"
    if "gpu_130m" in engines:
        return "gpu_130m"
    if "ensemble_310m" in engines:
        return "ensemble_310m"
    if "onnx_int8" in engines:
        return "onnx_int8"
    if "onnx_130m" in engines:
        return "onnx_130m"
    return "fastpath"


def _malloc_trim() -> None:
    """Return freed glibc heap arenas back to Linux OS after model load/unload."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _resolve_repo_path(path_str: str | None) -> Path | None:
    if not path_str:
        return None
    p = Path(path_str)
    if p.is_absolute():
        return p if p.exists() else None
    cand = REPO_ROOT / p
    return cand if cand.exists() else None


@dataclass
class HybridResult:
    """Rich output from HybridSeijiConverter for CLI & interactive WebUI."""

    output: str
    engine_used: str  # "fastpath", "onnx_int8", or "llm_fallback"
    risk: float
    null_won: bool
    n_ambiguous: int
    latency_ms: float
    decisions: list[SpanDecision]


class HybridSeijiConverter:
    """Fast CPU-first hybrid converter with optional confidence-gated LLM fallback."""

    def __init__(
        self,
        onnx_dir: Path = DEFAULT_ONNX_DIR,
        store_path: Path = DEFAULT_CANDIDATE_STORE,
        *,
        threads: int = 4,
        llm_fallback: Any = None,
        risk_threshold: float | None = None,
        lazy_specialists: bool = False,
        specialist_idle_seconds: float = 300.0,
        cache_maxsize: int = DEFAULT_CACHE_MAXSIZE,
        batch_workers: int = DEFAULT_BATCH_WORKERS,
        gpu_mode: bool = False,
    ) -> None:
        self.onnx_dir = Path(onnx_dir)
        meta_path = self.onnx_dir / "metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            meta = {}

        self.backbone = meta.get("backbone", DEFAULT_BACKBONE)
        self.max_cands = int(meta.get("max_cands", 6))
        self.temperature = float(meta.get("temperature", 1.0))
        self.risk_threshold = (
            float(risk_threshold)
            if risk_threshold is not None
            else float(meta.get("risk_threshold", 0.25))
        )
        def _res_onnx(raw_p: str | None) -> Path | None:
            if not raw_p:
                return None
            p = Path(raw_p)
            if p.exists():
                return p
            if not p.is_absolute():
                rp = REPO_ROOT / p
                if rp.exists():
                    return rp
            local = self.onnx_dir / p.name
            return local if local.exists() else None

        onnx_path = _res_onnx(meta.get("onnx_int8")) or (self.onnx_dir / "scorer.int8.onnx")
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX INT8 scorer not found at {onnx_path}")
        self._onnx_path = onnx_path

        self.tok = AutoTokenizer.from_pretrained(self.backbone)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        self._tok_cache: dict[str, tuple[Any, int, int]] = {
            self.backbone: (self.tok, self.pad_id, default_max_len_for_backbone(self.backbone))
        }
        resolved_store = Path(store_path)
        if resolved_store == DEFAULT_CANDIDATE_STORE and meta.get("candidate_store"):
            meta_store = _resolve_repo_path(meta["candidate_store"])
            if meta_store is not None:
                resolved_store = meta_store
        self.store = CandidateStore(resolved_store)
        self.llm_fallback = llm_fallback

        self._threads = threads
        self._batch_workers = max(1, int(batch_workers))
        self._lazy_specialists = lazy_specialists
        self._specialist_idle_seconds = float(specialist_idle_seconds)
        self._specialist_lock = threading.Lock()
        self._last_specialist_use: float | None = None
        self._pool_lock = threading.Lock()
        self._ort_pool: ThreadPoolExecutor | None = None
        self._cache_maxsize = max(0, int(cache_maxsize))
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[
            tuple[str, OrthographyProfile],
            tuple[HybridResult, tuple[tuple[int, int, str], ...]],
        ] = OrderedDict()

        # Optional fast 130M cascade stage + optional multi-310M specialist ensemble!
        self.fast_sess: ort.InferenceSession | None = None
        self.fast_temperature = float(meta.get("fast_temperature", 1.5))
        self.cascade_threshold = float(meta.get("cascade_threshold", 0.15))
        self.dup_surface_risk_threshold = float(
            meta.get("dup_surface_risk_threshold", DEFAULT_DUP_SURFACE_RISK_THRESHOLD)
        )
        self.ensemble_fast_weight = float(meta.get("ensemble_fast_weight", 0.20))
        fast_path = _res_onnx(meta.get("fast_onnx_int8"))
        if fast_path is not None:
            self.fast_sess = ort.InferenceSession(
                str(fast_path), self._make_ort_opts(), providers=["CPUExecutionProvider"]
            )

        # Specialist ensemble configs: list of (onnx_path, temperature, weight, backbone) tuples
        self._specialist_configs: list[tuple[Path, float, float, str]] = []
        spec_cfg = meta.get("specialists")
        if isinstance(spec_cfg, list) and spec_cfg:
            for item in spec_cfg:
                sp = _res_onnx(item.get("onnx_int8"))
                if sp is None:
                    continue
                self._specialist_configs.append(
                    (
                        sp,
                        float(item.get("temperature", 1.0)),
                        float(item.get("weight", 1.0)),
                        str(item.get("backbone", self.backbone)),
                    )
                )
        if not self._specialist_configs:
            self._specialist_configs.append((self._onnx_path, self.temperature, 1.0, self.backbone))
            second_path = _res_onnx(meta.get("second_onnx_int8"))
            if second_path is not None:
                self._specialist_configs.append(
                    (second_path, float(meta.get("second_temperature", 1.1)), 1.0, self.backbone)
                )

        self.sess: ort.InferenceSession | None = None
        self.specialists: list[tuple[ort.InferenceSession, float, float, str]] = []
        self._sess_input_names: dict[Any, tuple[str, ...]] = {}

        # Optional GPU Turbo Mode (PyTorch BF16 batched inference, 0 GB VRAM when OFF)
        self._gpu_lock = threading.Lock()
        self._gpu_mode: bool = False
        self._last_gpu_use: float | None = None
        self._gpu_fast_model: Any = None
        self._gpu_specialists: list[tuple[Any, float, float, str]] = []
        fast_ckpt = _resolve_repo_path(meta.get("fast_ckpt"))
        self._gpu_fast_cfg: tuple[Path, str, bool] | None = (
            (
                fast_ckpt,
                str(meta.get("fast_backbone", "sbintuitions/modernbert-ja-130m")),
                bool(meta.get("fast_isolate_cands", meta.get("isolate_cands", False))),
            )
            if fast_ckpt is not None
            else None
        )
        self._gpu_specialist_cfgs: list[tuple[Path, str, bool, float, float]] = []
        if isinstance(spec_cfg, list) and spec_cfg:
            for item in spec_cfg:
                sp_ckpt = _resolve_repo_path(item.get("ckpt"))
                if sp_ckpt is None:
                    continue
                self._gpu_specialist_cfgs.append(
                    (
                        sp_ckpt,
                        str(item.get("backbone", self.backbone)),
                        bool(item.get("isolate_cands", meta.get("isolate_cands", False))),
                        float(item.get("temperature", 1.0)),
                        float(item.get("weight", 1.0)),
                    )
                )
        if not self._gpu_specialist_cfgs:
            src_ckpt = _resolve_repo_path(meta.get("source_ckpt"))
            if src_ckpt is not None:
                self._gpu_specialist_cfgs.append(
                    (
                        src_ckpt,
                        self.backbone,
                        bool(meta.get("isolate_cands", False)),
                        self.temperature,
                        1.0,
                    )
                )

        # When lazy_specialists=True and fast_sess is active, keep heavy 310M specialists unloaded
        # until an ambiguous sentence actually escalates.
        if gpu_mode and self.gpu_available:
            self.set_gpu_mode(True)
        elif not (self._lazy_specialists and self.fast_sess is not None):
            self._ensure_specialists_loaded()

    def _make_ort_opts(self) -> ort.SessionOptions:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self._threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.force_spinning_stop", "1")
        return opts

    def _get_ort_pool(self) -> ThreadPoolExecutor:
        pool = self._ort_pool
        if pool is not None:
            return pool
        with self._pool_lock:
            if self._ort_pool is None:
                self._ort_pool = ThreadPoolExecutor(
                    max_workers=self._batch_workers,
                    thread_name_prefix="seiji-ort",
                )
            return self._ort_pool

    def clear_cache(self) -> None:
        """Clear the bounded sentence-level conversion LRU cache."""
        with self._cache_lock:
            self._cache.clear()

    def _cache_get(
        self, text: str, profile: OrthographyProfile
    ) -> tuple[HybridResult, list[tuple[int, int, str]]] | None:
        if self._cache_maxsize <= 0:
            return None
        key = (text, profile)
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is None:
                return None
            self._cache.move_to_end(key)
            res, repls = hit
        return (
            HybridResult(
                output=res.output,
                engine_used=res.engine_used,
                risk=res.risk,
                null_won=res.null_won,
                n_ambiguous=res.n_ambiguous,
                latency_ms=0.0,
                decisions=list(res.decisions),
            ),
            list(repls),
        )

    def _cache_put(
        self,
        text: str,
        profile: OrthographyProfile,
        res: HybridResult,
        repls: list[tuple[int, int, str]],
    ) -> None:
        if self._cache_maxsize <= 0:
            return
        key = (text, profile)
        with self._cache_lock:
            self._cache[key] = (res, tuple(repls))
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_maxsize:
                self._cache.popitem(last=False)

    @property
    def specialists_loaded(self) -> bool:
        """Whether the heavy specialist ONNX sessions are currently resident in memory."""
        return bool(self.specialists) or self.sess is not None

    @property
    def gpu_available(self) -> bool:
        """Whether CUDA GPU Turbo Mode is available on this machine."""
        return bool(
            torch.cuda.is_available()
            and (self._gpu_fast_cfg is not None or bool(self._gpu_specialist_cfgs))
        )

    @property
    def gpu_mode(self) -> bool:
        """Whether optional GPU Turbo Mode is currently enabled."""
        return self._gpu_mode

    @property
    def gpu_loaded(self) -> bool:
        """Whether any PyTorch GPU Turbo models are currently resident in VRAM."""
        return self._gpu_fast_model is not None or bool(self._gpu_specialists)

    @property
    def gpu_vram_mb(self) -> float:
        """Current PyTorch CUDA memory allocated by GPU Turbo Mode in MiB."""
        if not self.gpu_loaded or not torch.cuda.is_available():
            return 0.0
        try:
            return float(torch.cuda.memory_allocated()) / (1024.0 * 1024.0)
        except RuntimeError:
            return 0.0

    def _shares_primary_tokenizer(self, backbone: str) -> bool:
        if backbone == self.backbone:
            return True
        low_p = self.backbone.lower()
        low_b = backbone.lower()
        mb_family = ("modernbert-ja-", "ruri-v3-")
        return any(k in low_p for k in mb_family) and any(k in low_b for k in mb_family)

    def _get_tok_info(self, backbone: str) -> tuple[Any, int, int]:
        if self._shares_primary_tokenizer(backbone):
            return self.tok, self.pad_id, default_max_len_for_backbone(self.backbone)
        info = self._tok_cache.get(backbone)
        if info is None:
            t = AutoTokenizer.from_pretrained(backbone)
            pid = t.pad_token_id if t.pad_token_id is not None else 0
            info = (t, pid, default_max_len_for_backbone(backbone))
            self._tok_cache[backbone] = info
        return info

    def _align_alt_logits(self, base_enc: Encoded, alt_enc: Encoded, alt_logits: np.ndarray) -> np.ndarray:
        n_c = len(base_enc.cand_pos)
        if len(alt_enc.cand_pos) == n_c and alt_enc.amb_indices == base_enc.amb_indices:
            return alt_logits
        aligned = np.zeros(n_c, dtype=np.float32)
        alt_off: dict[int, tuple[int, int]] = {}
        off = 0
        for sp_idx, cs in zip(alt_enc.amb_indices, alt_enc.cands, strict=True):
            alt_off[sp_idx] = (off, len(cs))
            off += len(cs)
        b_off = 0
        for sp_idx, cs in zip(base_enc.amb_indices, base_enc.cands, strict=True):
            k = len(cs)
            if sp_idx in alt_off and alt_off[sp_idx][1] == k:
                a0 = alt_off[sp_idx][0]
                aligned[b_off : b_off + k] = alt_logits[a0 : a0 + k]
            b_off += k
        return aligned

    def _load_gpu_scorer(self, ckpt_path: Path, backbone: str, isolate_cands: bool) -> Any:
        from safetensors.torch import load_file

        from seiji_seikana.models.span_scorer import LatticeSpanScorer

        sd = load_file(str(ckpt_path), device="cpu")
        proj_k = int(sd["cand_proj.weight"].shape[0])
        hidden_d = int(sd["cand_proj.weight"].shape[1])
        context_window = int(sd["span_proj.weight"].shape[1]) == 4 * hidden_d
        sp_tok, _, _ = self._get_tok_info(backbone)
        mask_id = sp_tok.mask_token_id if sp_tok.mask_token_id is not None else 5
        model = LatticeSpanScorer(
            backbone=backbone,
            k=proj_k,
            attn="sdpa",
            from_config_only=True,
            context_window=context_window,
            isolate_cands=isolate_cands,
            mask_id=mask_id,
        )
        model.load_state_dict(sd, strict=True)
        del sd
        model.to(device="cuda", dtype=torch.bfloat16).eval()
        gc.collect()
        _malloc_trim()
        return model

    def _ensure_gpu_fast_loaded(self) -> Any | None:
        if self._gpu_fast_cfg is None:
            return None
        with self._gpu_lock:
            if self._gpu_fast_model is None:
                ckpt, bb, iso = self._gpu_fast_cfg
                self._gpu_fast_model = self._load_gpu_scorer(ckpt, bb, iso)
            self._last_gpu_use = time.monotonic()
            return self._gpu_fast_model

    def _ensure_gpu_specialists_loaded(self) -> list[tuple[Any, float, float, str]]:
        with self._gpu_lock:
            if not self._gpu_specialists:
                for ckpt, bb, iso, sp_temp, sp_w in self._gpu_specialist_cfgs:
                    m = self._load_gpu_scorer(ckpt, bb, iso)
                    self._gpu_specialists.append((m, sp_temp, sp_w, bb))
            self._last_gpu_use = time.monotonic()
            return list(self._gpu_specialists)

    def _unload_gpu_models(self) -> bool:
        with self._gpu_lock:
            if self._gpu_fast_model is None and not self._gpu_specialists:
                return False
            self._gpu_fast_model = None
            self._gpu_specialists.clear()
            self._last_gpu_use = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _malloc_trim()
        return True

    def set_gpu_mode(self, enabled: bool) -> bool:
        """Toggle GPU Turbo Mode ON/OFF at runtime; frees all VRAM immediately when OFF."""
        want = bool(enabled)
        if want:
            if not self.gpu_available:
                raise RuntimeError("GPU Turbo Mode unavailable (no CUDA device or checkpoints)")
            self._gpu_mode = True
            self.maybe_unload_specialists(force=True)
            self.clear_cache()
            # Pre-load fast 130M model onto GPU (~0.27 GB VRAM) so the first request is instant
            if self._gpu_fast_cfg is not None:
                self._ensure_gpu_fast_loaded()
            else:
                self._ensure_gpu_specialists_loaded()
        else:
            self._gpu_mode = False
            self._unload_gpu_models()
            self.clear_cache()
        return self._gpu_mode

    @torch.no_grad()
    def _run_gpu_batch(
        self,
        model: Any,
        items: list[_PendingItem],
        batch_size: int = 64,
        backbone: str | None = None,
        profile: OrthographyProfile = PROFILE_STANDARD,
    ) -> list[np.ndarray]:
        """Run length-sorted BF16 GPU batch inference on a LatticeSpanScorer model."""
        n = len(items)
        if n == 0:
            return []
        use_alt = backbone is not None and not self._shares_primary_tokenizer(backbone)
        if use_alt:
            assert backbone is not None
            sp_tok, sp_pad, sp_maxlen = self._get_tok_info(backbone)
            encs = [
                encode(it.text, it.spans, profile, self.store, sp_tok, max_cands=self.max_cands, max_len=sp_maxlen)
                for it in items
            ]
        else:
            sp_pad = self.pad_id
            encs = [it.enc for it in items]
        order = sorted(range(n), key=lambda idx: len(encs[idx].input_ids))
        results: list[np.ndarray | None] = [None] * n
        for start in range(0, n, batch_size):
            sub_idx = order[start : start + batch_size]
            batch = collate_encoded([encs[i] for i in sub_idx], pad_id=sp_pad)
            batch_gpu = {k: v.to("cuda", non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(
                    batch_gpu["input_ids"],
                    batch_gpu["attention_mask"],
                    batch_gpu["seg_ids"],
                    batch_gpu["profile_ids"],
                    batch_gpu["span_start"],
                    batch_gpu["span_end"],
                    batch_gpu["cand_pos"],
                    batch_gpu["cand_prior"],
                    batch_gpu["cand_ok"],
                    batch_gpu["pos_ids"],
                    batch_gpu["cand_ids"],
                )
            logits_np = logits.detach().float().cpu().numpy()
            for row_i, orig_i in enumerate(sub_idx):
                raw_l = logits_np[row_i, : len(encs[orig_i].cand_pos)]
                results[orig_i] = (
                    self._align_alt_logits(items[orig_i].enc, encs[orig_i], raw_l)
                    if use_alt
                    else raw_l
                )
        self._last_gpu_use = time.monotonic()
        return [r for r in results if r is not None]

    def _ensure_specialists_loaded(self) -> list[tuple[ort.InferenceSession, float, float, str]]:
        """Load specialist ONNX sessions on demand (thread-safe) and refresh idle timestamp."""
        with self._specialist_lock:
            if not self.specialists:
                opts = self._make_ort_opts()
                loaded_by_path: dict[Path, ort.InferenceSession] = {}
                if self.sess is not None:
                    loaded_by_path[self._onnx_path.resolve()] = self.sess
                for sp, sp_temp, sp_w, sp_bb in self._specialist_configs:
                    resolved = sp.resolve()
                    s_sess = loaded_by_path.get(resolved)
                    if s_sess is None:
                        s_sess = ort.InferenceSession(
                            str(sp), opts, providers=["CPUExecutionProvider"]
                        )
                        loaded_by_path[resolved] = s_sess
                    self.specialists.append((s_sess, sp_temp, sp_w, sp_bb))
                if self.sess is None:
                    self.sess = loaded_by_path.get(self._onnx_path.resolve())
                    if self.sess is None and self.specialists:
                        self.sess = self.specialists[0][0]
            self._last_specialist_use = time.monotonic()
            return list(self.specialists)

    def maybe_unload_specialists(self, *, force: bool = False) -> bool:
        """Unload idle CPU specialist sessions (and idle GPU Turbo models) after idle timeout.

        Only unloads CPU specialists when `self.fast_sess` is available so fast-stage serving
        stays hot. GPU Turbo models always unload after idle timeout so VRAM returns to 0 MB.
        """
        unloaded_any = False

        # 1. Auto-unload idle GPU Turbo models (so VRAM drops back to 0 MB after 5 min idle)
        if (
            not force
            and self.gpu_loaded
            and self._last_gpu_use is not None
            and (time.monotonic() - self._last_gpu_use) > self._specialist_idle_seconds
            and self._unload_gpu_models()
        ):
            unloaded_any = True

        # 2. Auto-unload idle CPU 310M specialist ONNX sessions
        if self.fast_sess is None:
            return unloaded_any
        with self._specialist_lock:
            if not self.specialists and self.sess is None:
                return unloaded_any
            if not force:
                if self._last_specialist_use is None:
                    return unloaded_any
                if (time.monotonic() - self._last_specialist_use) <= self._specialist_idle_seconds:
                    return unloaded_any
            for sp_sess, _, _, _ in self.specialists:
                self._sess_input_names.pop(sp_sess, None)
            if self.sess is not None:
                self._sess_input_names.pop(self.sess, None)
            self.specialists.clear()
            self.sess = None
            self._last_specialist_use = None
        gc.collect()
        _malloc_trim()
        return True

    def _sess_inputs(self, sess: Any) -> tuple[str, ...]:
        cache = getattr(self, "_sess_input_names", None)
        if cache is None:
            cache = {}
            self._sess_input_names = cache
        names = cache.get(sess)
        if names is None:
            get_inputs = getattr(sess, "get_inputs", None)
            names = (
                tuple(inp.name for inp in get_inputs())
                if callable(get_inputs)
                else ONNX_INPUT_NAMES
            )
            cache[sess] = names
        return names

    def _run_ort(
        self, batch: dict[str, torch.Tensor], sess: ort.InferenceSession | None = None
    ) -> np.ndarray:
        target_sess = sess or self.sess
        if target_sess is None:
            raise RuntimeError("No ONNX InferenceSession loaded")
        feeds = {}
        for name in self._sess_inputs(target_sess):
            t = batch[name]
            if t.dtype == torch.bool:
                feeds[name] = t.numpy().astype(np.bool_)
            elif t.dtype == torch.float32:
                feeds[name] = t.numpy().astype(np.float32)
            else:
                feeds[name] = t.numpy().astype(np.int64)
        return target_sess.run(["logits"], feeds)[0]

    def _finalize_decoded(
        self,
        text: str,
        spans: list[LatticeSpan],
        decoded: ScorerOutput,
        engine: str,
        profile: OrthographyProfile,
        latency_ms: float,
    ) -> tuple[HybridResult, list[tuple[int, int, str]]]:
        """Apply optional LLM fallback and build contiguous span replacements."""
        final_output = decoded.output
        used_llm = False
        if self.llm_fallback is not None and (
            decoded.null_won or decoded.risk > self.risk_threshold
        ):
            res_llm = self.llm_fallback.convert_verified_batch(
                [text], profile, batch_size=1, strict_lattice=not decoded.null_won
            )[0]
            final_output = res_llm.output
            engine = "llm_fallback"
            used_llm = True

        if used_llm:
            repls = [(0, len(text), final_output)]
        else:
            scored_map = {d.span_index: d.chosen for d in decoded.decisions}
            chosen_forms = [
                scored_map[idx]
                if idx in scored_map
                else (self.store.best_candidate(s, profile) if s.is_ambiguous else s.best)
                for idx, s in enumerate(spans)
            ]
            repls = _spans_to_replacements(spans, chosen_forms, profile, final_output)

        return (
            HybridResult(
                output=final_output,
                engine_used=engine,
                risk=decoded.risk,
                null_won=decoded.null_won,
                n_ambiguous=decoded.n_ambiguous,
                latency_ms=latency_ms,
                decisions=decoded.decisions,
            ),
            repls,
        )

    def _convert_sentences_batch_with_spans(
        self,
        texts: list[str],
        profile: OrthographyProfile = PROFILE_STANDARD,
    ) -> list[tuple[HybridResult, list[tuple[int, int, str]]]]:
        """Deduplicate, check LRU cache, and run concurrent B=1 ONNX inference on shared sessions."""
        if not texts:
            return []

        unique_texts: list[str] = []
        unique_map: dict[str, int] = {}
        index_to_u: list[int] = []
        for text in texts:
            if not text:
                index_to_u.append(-1)
                continue
            u_idx = unique_map.get(text)
            if u_idx is None:
                u_idx = len(unique_texts)
                unique_map[text] = u_idx
                unique_texts.append(text)
            index_to_u.append(u_idx)

        n_unique = len(unique_texts)
        unique_out: list[tuple[HybridResult, list[tuple[int, int, str]]] | None] = [None] * n_unique
        pending: list[_PendingItem] = []

        for u_idx, u_text in enumerate(unique_texts):
            t_item = time.perf_counter()
            cached = self._cache_get(u_text, profile)
            if cached is not None:
                res_c, repls_c = cached
                res_c.latency_ms = (time.perf_counter() - t_item) * 1000.0
                unique_out[u_idx] = (res_c, repls_c)
                continue

            spans = build_lattice(u_text, profile)
            n_amb = sum(1 for s in spans if s.is_ambiguous)
            if n_amb == 0:
                chosen_forms = [s.best for s in spans]
                out = apply_projections("".join(chosen_forms), profile)
                repls = _spans_to_replacements(spans, chosen_forms, profile, out)
                res = HybridResult(
                    output=out,
                    engine_used="fastpath",
                    risk=0.0,
                    null_won=False,
                    n_ambiguous=0,
                    latency_ms=(time.perf_counter() - t_item) * 1000.0,
                    decisions=[],
                )
                self._cache_put(u_text, profile, res, repls)
                unique_out[u_idx] = (res, repls)
                continue

            enc = encode(u_text, spans, profile, self.store, self.tok, max_cands=self.max_cands)
            if not enc.cands:
                chosen_forms = [
                    self.store.best_candidate(s, profile) if s.is_ambiguous else s.best
                    for s in spans
                ]
                out = apply_projections("".join(chosen_forms), profile)
                repls = _spans_to_replacements(spans, chosen_forms, profile, out)
                res = HybridResult(
                    output=out,
                    engine_used="fastpath",
                    risk=0.0,
                    null_won=False,
                    n_ambiguous=n_amb,
                    latency_ms=(time.perf_counter() - t_item) * 1000.0,
                    decisions=[],
                )
                self._cache_put(u_text, profile, res, repls)
                unique_out[u_idx] = (res, repls)
                continue

            pending.append(
                _PendingItem(
                    u_idx=u_idx,
                    text=u_text,
                    spans=spans,
                    n_amb=n_amb,
                    enc=enc,
                    batch=collate_encoded([enc], pad_id=self.pad_id),
                )
            )

        if pending:
            if self._gpu_mode and self.gpu_available:
                gpu_fast = self._ensure_gpu_fast_loaded()
                if gpu_fast is not None:
                    tb_fast = time.perf_counter()
                    fast_logits_list = self._run_gpu_batch(gpu_fast, pending)
                    per_fast_ms = ((time.perf_counter() - tb_fast) * 1000.0) / len(pending)

                    escalated_gpu: list[tuple[_PendingItem, np.ndarray]] = []
                    for p, l_fast in zip(pending, fast_logits_list, strict=True):
                        dec_fast = decode_encoded_logits(
                            p.spans,
                            p.enc,
                            torch.from_numpy(l_fast),
                            profile,
                            self.store,
                            temperature=self.fast_temperature,
                        )
                        amb_sources = [p.spans[idx].source for idx in p.enc.amb_indices]
                        has_dup_surface = _has_shared_homophone_root(amb_sources)
                        should_escalate = (
                            (has_dup_surface and dec_fast.risk >= self.dup_surface_risk_threshold)
                            or dec_fast.null_won
                            or dec_fast.risk >= self.cascade_threshold
                        )
                        if not should_escalate:
                            res, repls = self._finalize_decoded(
                                p.text, p.spans, dec_fast, "gpu_130m", profile, per_fast_ms
                            )
                            self._cache_put(p.text, profile, res, repls)
                            unique_out[p.u_idx] = (res, repls)
                        else:
                            escalated_gpu.append((p, l_fast))

                    if escalated_gpu:
                        gpu_specs = self._ensure_gpu_specialists_loaded()
                        wf = self.ensemble_fast_weight
                        total_sw = sum(w for _, _, w, _ in gpu_specs) or 1.0
                        esc_items = [p for p, _ in escalated_gpu]
                        tb_spec = time.perf_counter()
                        spec_by_model = [
                            self._run_gpu_batch(sp_m, esc_items, backbone=sp_bb, profile=profile)
                            for sp_m, _, _, sp_bb in gpu_specs
                        ]
                        per_spec_ms = ((time.perf_counter() - tb_spec) * 1000.0) / len(esc_items)

                        for idx_e, (p, l_fast) in enumerate(escalated_gpu):
                            n_c = len(p.enc.cand_pos)
                            l_blend = np.zeros(n_c, dtype=np.float32)
                            if wf > 0.0:
                                l_blend += wf * (l_fast / self.fast_temperature)
                            for sp_i, (_, sp_temp, sp_w, _) in enumerate(gpu_specs):
                                l_blend += (
                                    (1.0 - wf)
                                    * (sp_w / total_sw)
                                    * (spec_by_model[sp_i][idx_e] / sp_temp)
                                )
                            decoded = decode_encoded_logits(
                                p.spans,
                                p.enc,
                                torch.from_numpy(l_blend),
                                profile,
                                self.store,
                                temperature=1.0,
                            )
                            res, repls = self._finalize_decoded(
                                p.text,
                                p.spans,
                                decoded,
                                "gpu_ensemble_310m",
                                profile,
                                per_fast_ms + per_spec_ms,
                            )
                            self._cache_put(p.text, profile, res, repls)
                            unique_out[p.u_idx] = (res, repls)
                else:
                    gpu_specs = self._ensure_gpu_specialists_loaded()
                    total_sw = sum(w for _, _, w, _ in gpu_specs) or 1.0
                    tb_spec = time.perf_counter()
                    spec_by_model = [
                        self._run_gpu_batch(sp_m, pending, backbone=sp_bb, profile=profile)
                        for sp_m, _, _, sp_bb in gpu_specs
                    ]
                    per_spec_ms = ((time.perf_counter() - tb_spec) * 1000.0) / len(pending)
                    for idx_p, p in enumerate(pending):
                        n_c = len(p.enc.cand_pos)
                        l_blend = np.zeros(n_c, dtype=np.float32)
                        for sp_i, (_, sp_temp, sp_w, _) in enumerate(gpu_specs):
                            l_blend += (sp_w / total_sw) * (spec_by_model[sp_i][idx_p] / sp_temp)
                        decoded = decode_encoded_logits(
                            p.spans,
                            p.enc,
                            torch.from_numpy(l_blend),
                            profile,
                            self.store,
                            temperature=1.0,
                        )
                        res, repls = self._finalize_decoded(
                            p.text, p.spans, decoded, "gpu_ensemble_310m", profile, per_spec_ms
                        )
                        self._cache_put(p.text, profile, res, repls)
                        unique_out[p.u_idx] = (res, repls)
            elif self.fast_sess is not None:
                # Warm input name cache on main thread before any concurrent ORT runs
                self._sess_inputs(self.fast_sess)
                tb_fast = time.perf_counter()
                if len(pending) == 1 or self._batch_workers <= 1:
                    fast_logits_list = [
                        self._run_ort(p.batch, self.fast_sess)[0, : len(p.enc.cand_pos)]
                        for p in pending
                    ]
                else:
                    pool = self._get_ort_pool()
                    fast_futs = [
                        pool.submit(self._run_ort, p.batch, self.fast_sess) for p in pending
                    ]
                    fast_logits_list = [
                        fut.result()[0, : len(p.enc.cand_pos)]
                        for fut, p in zip(fast_futs, pending, strict=True)
                    ]
                per_fast_ms = ((time.perf_counter() - tb_fast) * 1000.0) / len(pending)

                escalated: list[tuple[_PendingItem, np.ndarray]] = []
                for p, l_fast in zip(pending, fast_logits_list, strict=True):
                    dec_fast = decode_encoded_logits(
                        p.spans,
                        p.enc,
                        torch.from_numpy(l_fast),
                        profile,
                        self.store,
                        temperature=self.fast_temperature,
                    )
                    amb_sources = [p.spans[idx].source for idx in p.enc.amb_indices]
                    has_dup_surface = _has_shared_homophone_root(amb_sources)
                    should_escalate = (
                        (has_dup_surface and dec_fast.risk >= self.dup_surface_risk_threshold)
                        or dec_fast.null_won
                        or dec_fast.risk >= self.cascade_threshold
                    )
                    if not should_escalate:
                        res, repls = self._finalize_decoded(
                            p.text, p.spans, dec_fast, "onnx_130m", profile, per_fast_ms
                        )
                        self._cache_put(p.text, profile, res, repls)
                        unique_out[p.u_idx] = (res, repls)
                    else:
                        escalated.append((p, l_fast))

                if escalated:
                    specialists = self._ensure_specialists_loaded()
                    for sp_sess, _, _, _ in specialists:
                        self._sess_inputs(sp_sess)
                    wf = self.ensemble_fast_weight
                    total_sw = sum(w for _, _, w, _ in specialists) or 1.0
                    tb_spec = time.perf_counter()
                    n_specs = len(specialists)
                    # Pre-encode once per distinct alt tokenizer (e.g. RoBERTa-Large alongside ModernBERT)
                    alt_encs: dict[str, list[tuple[Encoded, dict[str, torch.Tensor]]]] = {}
                    for _, _, _, sp_bb in specialists:
                        if not self._shares_primary_tokenizer(sp_bb) and sp_bb not in alt_encs:
                            sp_tok, sp_pad, sp_maxlen = self._get_tok_info(sp_bb)
                            rows_alt: list[tuple[Encoded, dict[str, torch.Tensor]]] = []
                            for p, _ in escalated:
                                ae = encode(
                                    p.text,
                                    p.spans,
                                    profile,
                                    self.store,
                                    sp_tok,
                                    max_cands=self.max_cands,
                                    max_len=sp_maxlen,
                                )
                                rows_alt.append((ae, collate_encoded([ae], pad_id=sp_pad)))
                            alt_encs[sp_bb] = rows_alt

                    if (len(escalated) == 1 and n_specs == 1) or self._batch_workers <= 1:
                        spec_results: list[list[np.ndarray]] = []
                        for row_i, (p, _) in enumerate(escalated):
                            row_out: list[np.ndarray] = []
                            for sp_sess, _, _, sp_bb in specialists:
                                if sp_bb in alt_encs:
                                    ae, ab = alt_encs[sp_bb][row_i]
                                    raw_l = self._run_ort(ab, sp_sess)[0, : len(ae.cand_pos)]
                                    row_out.append(self._align_alt_logits(p.enc, ae, raw_l))
                                else:
                                    row_out.append(
                                        self._run_ort(p.batch, sp_sess)[0, : len(p.enc.cand_pos)]
                                    )
                            spec_results.append(row_out)
                    else:
                        pool = self._get_ort_pool()
                        spec_futs = [
                            [
                                pool.submit(
                                    self._run_ort,
                                    alt_encs[sp_bb][row_i][1] if sp_bb in alt_encs else p.batch,
                                    sp_sess,
                                )
                                for sp_sess, _, _, sp_bb in specialists
                            ]
                            for row_i, (p, _) in enumerate(escalated)
                        ]
                        spec_results = []
                        for row_i, (row_futs, (p, _)) in enumerate(
                            zip(spec_futs, escalated, strict=True)
                        ):
                            row_out = []
                            for fut, (_, _, _, sp_bb) in zip(row_futs, specialists, strict=True):
                                if sp_bb in alt_encs:
                                    ae = alt_encs[sp_bb][row_i][0]
                                    raw_l = fut.result()[0, : len(ae.cand_pos)]
                                    row_out.append(self._align_alt_logits(p.enc, ae, raw_l))
                                else:
                                    row_out.append(fut.result()[0, : len(p.enc.cand_pos)])
                            spec_results.append(row_out)
                    per_spec_ms = ((time.perf_counter() - tb_spec) * 1000.0) / len(escalated)

                    for (p, l_fast), sp_logits_row in zip(escalated, spec_results, strict=True):
                        n_c = len(p.enc.cand_pos)
                        l_blend = np.zeros(n_c, dtype=np.float32)
                        if wf > 0.0:
                            l_blend += wf * (l_fast / self.fast_temperature)
                        for l_sp, (_, sp_temp, sp_w, _) in zip(
                            sp_logits_row, specialists, strict=True
                        ):
                            l_blend += (1.0 - wf) * (sp_w / total_sw) * (l_sp / sp_temp)
                        decoded = decode_encoded_logits(
                            p.spans,
                            p.enc,
                            torch.from_numpy(l_blend),
                            profile,
                            self.store,
                            temperature=1.0,
                        )
                        res, repls = self._finalize_decoded(
                            p.text,
                            p.spans,
                            decoded,
                            "ensemble_310m",
                            profile,
                            per_fast_ms + per_spec_ms,
                        )
                        self._cache_put(p.text, profile, res, repls)
                        unique_out[p.u_idx] = (res, repls)
            else:
                if self.sess is None:
                    self._ensure_specialists_loaded()
                assert self.sess is not None
                self._sess_inputs(self.sess)
                tb = time.perf_counter()
                if len(pending) == 1 or self._batch_workers <= 1:
                    logits_list = [
                        self._run_ort(p.batch)[0, : len(p.enc.cand_pos)] for p in pending
                    ]
                else:
                    pool = self._get_ort_pool()
                    futs = [pool.submit(self._run_ort, p.batch) for p in pending]
                    logits_list = [
                        fut.result()[0, : len(p.enc.cand_pos)]
                        for fut, p in zip(futs, pending, strict=True)
                    ]
                per_item_ms = ((time.perf_counter() - tb) * 1000.0) / len(pending)
                for p, logits_1d in zip(pending, logits_list, strict=True):
                    decoded = decode_encoded_logits(
                        p.spans,
                        p.enc,
                        torch.from_numpy(logits_1d),
                        profile,
                        self.store,
                        temperature=self.temperature,
                    )
                    res, repls = self._finalize_decoded(
                        p.text, p.spans, decoded, "onnx_int8", profile, per_item_ms
                    )
                    self._cache_put(p.text, profile, res, repls)
                    unique_out[p.u_idx] = (res, repls)

        results: list[tuple[HybridResult, list[tuple[int, int, str]]]] = []
        for u_idx in index_to_u:
            if u_idx == -1:
                results.append(
                    (
                        HybridResult(
                            output="",
                            engine_used="fastpath",
                            risk=0.0,
                            null_won=False,
                            n_ambiguous=0,
                            latency_ms=0.0,
                            decisions=[],
                        ),
                        [],
                    )
                )
            else:
                item = unique_out[u_idx]
                assert item is not None
                res_u, repls_u = item
                results.append((res_u, list(repls_u)))
        return results

    def _convert_with_spans(
        self,
        text: str,
        profile: OrthographyProfile = PROFILE_STANDARD,
    ) -> tuple[HybridResult, list[tuple[int, int, str]]]:
        """Convert a single sentence and return both HybridResult and exact span replacements."""
        t0 = time.perf_counter()
        if not text:
            return (
                HybridResult(
                    output="",
                    engine_used="fastpath",
                    risk=0.0,
                    null_won=False,
                    n_ambiguous=0,
                    latency_ms=0.0,
                    decisions=[],
                ),
                [],
            )
        res, repls = self._convert_sentences_batch_with_spans([text], profile)[0]
        res = HybridResult(
            output=res.output,
            engine_used=res.engine_used,
            risk=res.risk,
            null_won=res.null_won,
            n_ambiguous=res.n_ambiguous,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            decisions=res.decisions,
        )
        return res, repls

    def convert(
        self,
        text: str,
        profile: OrthographyProfile = PROFILE_STANDARD,
    ) -> HybridResult:
        """Convert a single sentence/paragraph with full span-level provenance."""
        res, _ = self._convert_with_spans(text, profile)
        return res

    def convert_batch(
        self,
        texts: list[str],
        profile: OrthographyProfile = PROFILE_STANDARD,
    ) -> list[HybridResult]:
        """Convert a batch of texts using concurrent B=1 ONNX inference on shared sessions."""
        if not texts:
            return []
        t0 = time.perf_counter()
        split_per_text: list[list[str]] = []
        flat_cores: list[str] = []
        for text in texts:
            segs = _split_segments_lossless(text)
            split_per_text.append(segs)
            for seg in segs:
                if seg.strip():
                    flat_cores.append(seg)

        core_results = self._convert_sentences_batch_with_spans(flat_cores, profile)
        cursor = 0
        total_ms = (time.perf_counter() - t0) * 1000.0
        avg_ms = total_ms / len(texts)
        outputs: list[HybridResult] = []
        for text, segs in zip(texts, split_per_text, strict=True):
            if not text or not any(s.strip() for s in segs):
                outputs.append(
                    HybridResult(
                        output=text,
                        engine_used="fastpath",
                        risk=0.0,
                        null_won=False,
                        n_ambiguous=0,
                        latency_ms=0.0,
                        decisions=[],
                    )
                )
                continue
            if len(segs) == 1:
                r, _ = core_results[cursor]
                cursor += 1
                outputs.append(r)
                continue
            out_parts: list[str] = []
            all_decisions: list[SpanDecision] = []
            max_risk = 0.0
            any_null = False
            total_amb = 0
            engines: set[str] = set()
            for seg in segs:
                if not seg.strip():
                    out_parts.append(seg)
                    continue
                r, _ = core_results[cursor]
                cursor += 1
                out_parts.append(r.output)
                all_decisions.extend(r.decisions)
                max_risk = max(max_risk, r.risk)
                any_null = any_null or r.null_won
                total_amb += r.n_ambiguous
                engines.add(r.engine_used)
            outputs.append(
                HybridResult(
                    output="".join(out_parts),
                    engine_used=_pick_aggregate_engine(engines),
                    risk=max_risk,
                    null_won=any_null,
                    n_ambiguous=total_amb,
                    latency_ms=avg_ms,
                    decisions=all_decisions,
                )
            )
        return outputs

    def convert_text(
        self,
        text: str,
        profile: OrthographyProfile = PROFILE_STANDARD,
    ) -> HybridResult:
        """Convert multi-line / multi-sentence text cleanly with lossless sentence splitting."""
        t0 = time.perf_counter()
        segments = _split_segments_lossless(text)
        if len(segments) <= 1:
            return self.convert(text, profile)
        non_ws = [seg for seg in segments if seg.strip()]
        core_results = self._convert_sentences_batch_with_spans(non_ws, profile)
        out_parts: list[str] = []
        all_decisions: list[SpanDecision] = []
        max_risk = 0.0
        any_null = False
        total_amb = 0
        engines: set[str] = set()
        cursor = 0
        for seg in segments:
            if not seg.strip():
                out_parts.append(seg)
                continue
            r, _ = core_results[cursor]
            cursor += 1
            out_parts.append(r.output)
            all_decisions.extend(r.decisions)
            max_risk = max(max_risk, r.risk)
            any_null = any_null or r.null_won
            total_amb += r.n_ambiguous
            engines.add(r.engine_used)
        return HybridResult(
            output="".join(out_parts),
            engine_used=_pick_aggregate_engine(engines),
            risk=max_risk,
            null_won=any_null,
            n_ambiguous=total_amb,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            decisions=all_decisions,
        )

    def convert_segmented_batch(
        self,
        groups: list[list[str]],
        profile: OrthographyProfile = PROFILE_STANDARD,
    ) -> list[list[str]]:
        """Convert multiple inline DOM segment groups in one batched ONNX pass."""
        if not groups:
            return []

        unique_groups: list[list[str]] = []
        unique_map: dict[tuple[str, ...], int] = {}
        group_to_u: list[int] = []
        for segs in groups:
            if not segs or not any(s.strip() for s in segs):
                group_to_u.append(-1)
                continue
            key = tuple(segs)
            u_idx = unique_map.get(key)
            if u_idx is None:
                u_idx = len(unique_groups)
                unique_map[key] = u_idx
                unique_groups.append(list(segs))
            group_to_u.append(u_idx)

        # Collect all sentence cores across all unique groups for ONE batched ONNX pass
        flat_cores: list[str] = []
        plans: list[tuple[str, Any]] = []
        for segs in unique_groups:
            if len(segs) == 1:
                seg = segs[0]
                lead_len = len(seg) - len(seg.lstrip())
                trail_len = len(seg) - len(seg.rstrip())
                lead = seg[:lead_len]
                trail = seg[len(seg) - trail_len :] if trail_len > 0 else ""
                core = seg[lead_len : len(seg) - trail_len] if trail_len > 0 else seg[lead_len:]
                sub_sents = _split_segments_lossless(core)
                part_plan: list[tuple[bool, int | str]] = []
                for ss in sub_sents:
                    if ss.strip():
                        part_plan.append((True, len(flat_cores)))
                        flat_cores.append(ss)
                    else:
                        part_plan.append((False, ss))
                plans.append(("single", (lead, trail, part_plan)))
            else:
                full = "".join(segs)
                seg_ranges: list[tuple[int, int]] = []
                cursor = 0
                for s in segs:
                    seg_ranges.append((cursor, cursor + len(s)))
                    cursor += len(s)
                sentences = _split_segments_lossless(full)
                # Entries: ("literal", start, end, text) or ("core", core_start, flat_idx)
                sent_plan: list[tuple[Any, ...]] = []
                sent_offset = 0
                for sent in sentences:
                    if not sent:
                        continue
                    sent_len = len(sent)
                    if not sent.strip():
                        sent_plan.append(("literal", sent_offset, sent_offset + sent_len, sent))
                        sent_offset += sent_len
                        continue
                    lead_len = sent_len - len(sent.lstrip())
                    trail_len = sent_len - len(sent.rstrip())
                    if lead_len > 0:
                        sent_plan.append(
                            ("literal", sent_offset, sent_offset + lead_len, sent[:lead_len])
                        )
                    core_start = sent_offset + lead_len
                    core = (
                        sent[lead_len : sent_len - trail_len]
                        if trail_len > 0
                        else sent[lead_len:]
                    )
                    sent_plan.append(("core", core_start, len(flat_cores)))
                    flat_cores.append(core)
                    if trail_len > 0:
                        trail_start = sent_offset + sent_len - trail_len
                        sent_plan.append(
                            (
                                "literal",
                                trail_start,
                                sent_offset + sent_len,
                                sent[sent_len - trail_len :],
                            )
                        )
                    sent_offset += sent_len
                plans.append(("multi", (segs, seg_ranges, sent_plan)))

        core_results = self._convert_sentences_batch_with_spans(flat_cores, profile)

        unique_converted: list[list[str]] = []
        for kind, payload in plans:
            if kind == "single":
                lead, trail, part_plan = payload
                pieces = [
                    core_results[val][0].output if is_core else val
                    for is_core, val in part_plan
                ]
                unique_converted.append([f"{lead}{''.join(pieces)}{trail}"])
            else:
                segs, seg_ranges, sent_plan = payload
                all_repls: list[tuple[int, int, str]] = []
                for entry in sent_plan:
                    if entry[0] == "literal":
                        _, a, b, txt = entry
                        all_repls.append((a, b, txt))
                    else:
                        _, core_start, flat_idx = entry
                        _, sent_repls = core_results[flat_idx]
                        for s_start, s_end, s_out in sent_repls:
                            all_repls.append((core_start + s_start, core_start + s_end, s_out))
                unique_converted.append(
                    _project_replacements_to_segments(segs, seg_ranges, all_repls)
                )

        out_groups: list[list[str]] = []
        for orig_segs, u_idx in zip(groups, group_to_u, strict=True):
            if u_idx == -1:
                out_groups.append(list(orig_segs))
            else:
                out_groups.append(list(unique_converted[u_idx]))
        return out_groups

    def convert_segmented(
        self,
        segments: list[str],
        profile: OrthographyProfile = PROFILE_STANDARD,
    ) -> list[str]:
        """Convert inline DOM text segments with full paragraph context and project back losslessly."""
        if not segments:
            return []
        if not any(s.strip() for s in segments):
            return list(segments)
        return self.convert_segmented_batch([segments], profile)[0]


def _spans_to_replacements(
    spans: list[LatticeSpan],
    chosen_forms: list[str],
    profile: OrthographyProfile,
    full_output: str,
) -> list[tuple[int, int, str]]:
    """Build contiguous `(start, end, projected_text)` span replacements matching `full_output`.

    Runs sokuon projection across the joined sentence before slicing so cross-span medial っ
    (e.g. 言っ|て -> 言つ|て) never loses context or falls back to proportional slicing.
    """
    from seiji_seikana.orthography.profile import KanjiStandard, SokuonMode
    from seiji_seikana.orthography.projections import (
        project_kouki_ivs,
        project_small_to_large_sokuon,
        strip_ivs,
    )

    clean_forms = [strip_ivs(form) for form in chosen_forms]
    joined = "".join(clean_forms)
    if profile.sokuon == SokuonMode.LARGE:
        joined = project_small_to_large_sokuon(joined)

    repls: list[tuple[int, int, str]] = []
    pos = 0
    out_pos = 0
    for sp, clean_f in zip(spans, clean_forms, strict=True):
        end = pos + len(sp.source)
        out_end = out_pos + len(clean_f)
        chunk = joined[out_pos:out_end]
        if profile.kanji_standard == KanjiStandard.KOUKI_IVS:
            chunk = project_kouki_ivs(chunk)
        repls.append((pos, end, chunk))
        pos = end
        out_pos = out_end
    if "".join(r[2] for r in repls) != full_output:
        return [(0, pos, full_output)]
    return repls


def _split_grapheme_units(text: str) -> list[str]:
    """Group each character with trailing Variation Selectors (VS/IVS) so IVS never splits."""
    units: list[str] = []
    for ch in text:
        cp = ord(ch)
        if units and (0xFE00 <= cp <= 0xFE0F or 0xE0100 <= cp <= 0xE01EF):
            units[-1] += ch
        else:
            units.append(ch)
    return units


def _project_replacements_to_segments(
    segments: list[str],
    seg_ranges: list[tuple[int, int]],
    replacements: list[tuple[int, int, str]],
) -> list[str]:
    """Project contiguous span replacements in `"".join(segments)` back onto original segments."""
    n_segs = len(segments)
    out_chunks: list[list[str]] = [[] for _ in range(n_segs)]
    seg_cursor = 0

    for abs_start, abs_end, conv_text in replacements:
        if abs_start >= abs_end:
            continue
        while seg_cursor < n_segs and seg_ranges[seg_cursor][1] <= abs_start:
            seg_cursor += 1

        overlapping: list[tuple[int, int]] = []
        j = seg_cursor
        while j < n_segs and seg_ranges[j][0] < abs_end:
            ov_start = max(abs_start, seg_ranges[j][0])
            ov_end = min(abs_end, seg_ranges[j][1])
            if ov_end > ov_start:
                overlapping.append((j, ov_end - ov_start))
            j += 1

        if not overlapping:
            continue

        if len(overlapping) == 1:
            out_chunks[overlapping[0][0]].append(conv_text)
            continue

        span_len = abs_end - abs_start
        units = _split_grapheme_units(conv_text)
        n_units = len(units)
        if n_units == span_len:
            u_pos = 0
            for seg_i, ov in overlapping:
                out_chunks[seg_i].append("".join(units[u_pos : u_pos + ov]))
                u_pos += ov
        else:
            allocs = [round(n_units * ov / span_len) for _, ov in overlapping]
            diff = n_units - sum(allocs)
            if diff > 0:
                allocs[0] += diff
            elif diff < 0:
                need = -diff
                for idx in range(len(allocs)):
                    take = min(allocs[idx], need)
                    allocs[idx] -= take
                    need -= take
                    if need == 0:
                        break
            u_pos = 0
            for (seg_i, _), count in zip(overlapping, allocs, strict=True):
                if count > 0:
                    out_chunks[seg_i].append("".join(units[u_pos : u_pos + count]))
                    u_pos += count

    return ["".join(chunks) for chunks in out_chunks]


def _split_segments_lossless(text: str, *, max_seg_len: int = 220) -> list[str]:
    """Split text on newlines and top-level sentence terminators (。！？) losslessly.

    Resets quote/paren nesting depth on newlines and splits long segments (> max_seg_len)
    at punctuation (。！？、) so unclosed brackets never produce huge unbounded chunks.
    """
    if not text:
        return []
    segs: list[str] = []
    buf: list[str] = []
    depth = 0
    openers = {"「", "『", "（", "("}
    closers = {"」", "』", "）", ")"}
    for ch in text:
        buf.append(ch)
        if ch in openers:
            depth += 1
        elif ch in closers and depth > 0:
            depth -= 1
        elif ch == "\n":
            depth = 0
            segs.append("".join(buf))
            buf.clear()
        elif (depth == 0 and ch in ("。", "！", "？")) or (
            len(buf) > max_seg_len and ch in ("。", "！", "？", "、")
        ):
            if ch in ("。", "！", "？"):
                depth = 0
            segs.append("".join(buf))
            buf.clear()
    if buf:
        segs.append("".join(buf))
    return segs
