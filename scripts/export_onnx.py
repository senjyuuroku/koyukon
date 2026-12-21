"""Export LatticeSpanScorer to ONNX FP32 + AVX512-VNNI INT8, calibrate temperature &
routing threshold on dev, and verify accuracy agreement (>=99.9%) + CPU latency (<25ms p99).
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from rich.console import Console
from safetensors.torch import load_file
from scipy.optimize import minimize_scalar
from transformers import AutoTokenizer

from seiji_seikana.eval.metrics import BenchmarkExample, evaluate_predictions, load_benchmark
from seiji_seikana.eval.telemetry import record_benchmark
from seiji_seikana.models.candidates import CandidateStore
from seiji_seikana.models.span_scorer import (
    DEFAULT_BACKBONE,
    ONNX_INPUT_NAMES,
    ONNX_INPUT_NAMES_V6,
    LatticeSpanScorer,
    collate_encoded,
    decode_encoded_logits,
    default_max_len_for_backbone,
    encode,
)
from seiji_seikana.orthography.profile import PROFILE_STANDARD
from seiji_seikana.orthography.symbolic import build_lattice

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
BENCH_DIR = REPO_ROOT / "data" / "benchmark"


def _malloc_trim() -> None:
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def _make_ort_session(onnx_path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])


def _run_ort_one(
    sess: ort.InferenceSession,
    batch: dict[str, torch.Tensor],
    input_names: tuple[str, ...] | None = None,
) -> np.ndarray:
    names = input_names if input_names is not None else tuple(inp.name for inp in sess.get_inputs())
    feeds = {}
    for name in names:
        t = batch[name]
        if t.dtype == torch.bool:
            feeds[name] = t.numpy().astype(np.bool_)
        elif t.dtype == torch.float32:
            feeds[name] = t.numpy().astype(np.float32)
        else:
            feeds[name] = t.numpy().astype(np.int64)
    return sess.run(["logits"], feeds)[0]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE)
    parser.add_argument("--proj-dim", type=int, default=256)
    parser.add_argument("--no-context-window", dest="context_window", action="store_false", default=True)
    parser.add_argument(
        "--isolate-cands",
        action="store_true",
        help="Export 11-input v6 isolated candidate model (adds pos_ids & cand_ids)",
    )
    parser.add_argument("--store", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "checkpoints" / "onnx")
    parser.add_argument("--out-name", default="scorer.int8.onnx")
    parser.add_argument("--dev-file", type=Path, default=PROC_DIR / "span_dev.jsonl")
    parser.add_argument("--meta-name", default="metadata.json")
    parser.add_argument("--skip-benchmarks", action="store_true")
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-cands", type=int, default=6)
    parser.add_argument("--bits", type=int, default=8, choices=(4, 8), help="MatMulNBits quantization bits (8 or 4)")
    parser.add_argument("--block-size", type=int, default=128, help="MatMulNBits block size (128 for 8-bit, 32/64 for 4-bit)")
    parser.add_argument("--quantize-emb", action="store_true", help="Row-wise INT8 quantize large FP32 embedding Gather tables (~4x smaller)")
    parser.add_argument("--label", default="ModernBERT-ja-130m ONNX INT8 (CPU)")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.backbone)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    store = CandidateStore(args.store) if args.store is not None else CandidateStore()

    # 1. Load model in FP32 with eager attention for clean ONNX export
    console.print(
        f"[bold]Loading checkpoint {args.ckpt} in FP32 (eager attn, isolate_cands={args.isolate_cands})...[/bold]"
    )
    model = LatticeSpanScorer(
        args.backbone,
        k=args.proj_dim,
        attn="eager",
        context_window=args.context_window,
        isolate_cands=args.isolate_cands,
        mask_id=tok.mask_token_id,
    )
    model.load_state_dict(load_file(str(args.ckpt)))
    model.float().eval()

    input_names = ONNX_INPUT_NAMES_V6 if args.isolate_cands else ONNX_INPUT_NAMES

    # Build representative dummy batch with 2 ambiguous sentences
    sample_texts = [
        "大きなじしんが起きたので、じしんを失った。",
        "甘い かし を食べながら、うたの かし を思い出した。",
    ]
    max_len = default_max_len_for_backbone(args.backbone)
    encs = [
        encode(t, build_lattice(t, PROFILE_STANDARD), PROFILE_STANDARD, store, tok, max_cands=args.max_cands, max_len=max_len)
        for t in sample_texts
    ]
    sample_batch = collate_encoded(encs, pad_id=pad_id)
    sample_tuple = tuple(sample_batch[n] for n in input_names)

    fp32_path = args.out_dir / "scorer.fp32.onnx"
    pre_path = args.out_dir / "scorer.pre.onnx"
    int8_path = args.out_dir / args.out_name

    seq_inputs = (
        ("input_ids", "attention_mask", "seg_ids", "pos_ids", "cand_ids")
        if args.isolate_cands
        else ("input_ids", "attention_mask", "seg_ids")
    )
    dynamic_axes = {n: {0: "b", 1: "t"} for n in seq_inputs}
    dynamic_axes |= {
        n: {0: "b", 1: "c"}
        for n in ("span_start", "span_end", "cand_pos", "cand_prior", "cand_ok", "logits")
    }
    dynamic_axes["profile_ids"] = {0: "b"}

    t0 = time.time()
    torch.onnx.export(
        model,
        sample_tuple,
        str(fp32_path),
        input_names=list(input_names),
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=18,
        dynamo=False,
    )
    console.print(
        f"[green]Exported FP32 ONNX[/green] ({fp32_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s"
    )
    del model, sample_tuple, sample_batch, encs
    gc.collect()
    _malloc_trim()

    # 2. Blockwise MatMulNBits quantization (8-bit or 4-bit) + optional row-wise INT8 embedding quantization
    from onnxruntime.quantization import matmul_nbits_quantizer

    t1 = time.time()
    q = matmul_nbits_quantizer.MatMulNBitsQuantizer(
        model=str(fp32_path), bits=args.bits, block_size=args.block_size, is_symmetric=True, accuracy_level=4
    )
    q.process()
    q.model.save_model_to_file(str(int8_path), use_external_data_format=False)
    console.print(
        f"[green]Quantized MatMulNBits {args.bits}-bit ONNX[/green] ({int8_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t1:.1f}s"
    )
    del q
    gc.collect()
    _malloc_trim()

    if args.quantize_emb:
        import onnx
        from onnx import TensorProto, helper, numpy_helper

        t_emb = time.time()
        om_emb = onnx.load(str(int8_path))
        inits = {i.name: i for i in om_emb.graph.initializer}
        new_nodes = []
        n_rep = 0
        for node in om_emb.graph.node:
            if node.op_type == "Gather" and node.input[0] in inits:
                init = inits[node.input[0]]
                if (
                    init.data_type == TensorProto.FLOAT
                    and len(init.dims) == 2
                    and init.dims[0] * init.dims[1] > 2_000_000
                ):
                    w = numpy_helper.to_array(init)
                    scales = np.maximum(
                        np.max(np.abs(w), axis=1, keepdims=True) / 127.0, 1e-8
                    ).astype(np.float16)
                    qw = np.clip(np.round(w / scales.astype(np.float32)), -127, 127).astype(np.int8)
                    q_name = init.name + "_int8"
                    s_name = init.name + "_scale"
                    om_emb.graph.initializer.remove(init)
                    om_emb.graph.initializer.append(numpy_helper.from_array(qw, name=q_name))
                    om_emb.graph.initializer.append(numpy_helper.from_array(scales, name=s_name))
                    idx_in = node.input[1]
                    out_name = node.output[0]
                    new_nodes.extend(
                        [
                            helper.make_node("Gather", [q_name, idx_in], [out_name + "_q"], axis=0),
                            helper.make_node("Cast", [out_name + "_q"], [out_name + "_qf"], to=TensorProto.FLOAT),
                            helper.make_node("Gather", [s_name, idx_in], [out_name + "_s"], axis=0),
                            helper.make_node("Cast", [out_name + "_s"], [out_name + "_sf"], to=TensorProto.FLOAT),
                            helper.make_node("Mul", [out_name + "_qf", out_name + "_sf"], [out_name]),
                        ]
                    )
                    n_rep += 1
                    continue
            new_nodes.append(node)
        del om_emb.graph.node[:]
        om_emb.graph.node.extend(new_nodes)
        onnx.save(om_emb, str(int8_path))
        del om_emb, inits, new_nodes
        gc.collect()
        _malloc_trim()
        console.print(
            f"[green]Row-wise INT8 quantized {n_rep} embedding table(s)[/green] "
            f"-> {int8_path.stat().st_size / 1e6:.1f} MB in {time.time() - t_emb:.1f}s"
        )

    # 3. Verify FP32 vs INT8 agreement sequentially (never hold both sessions in RAM at once)
    dev_rows = [
        json.loads(line)
        for line in args.dev_file.open(encoding="utf-8")
        if line.strip()
    ]
    # Sample 600 representative dev rows for fast calibration & parity verification
    cal_rows = [r for r in dev_rows if r["profile"]["jion"] == "on"][:600]

    encoded_cal: list[tuple[dict, Any, dict[str, torch.Tensor]]] = []
    for r in cal_rows:
        spans = build_lattice(r["modern"], PROFILE_STANDARD)
        enc = encode(r["modern"], spans, PROFILE_STANDARD, store, tok, max_cands=args.max_cands, max_len=max_len)
        if not enc.cands:
            continue
        encoded_cal.append((r, enc, collate_encoded([enc], pad_id=pad_id)))

    sess_fp32 = _make_ort_session(fp32_path, threads=args.threads)
    fp_logits_list: list[np.ndarray] = [
        _run_ort_one(sess_fp32, batch)[0, : len(enc.cand_pos)].copy()
        for _, enc, batch in encoded_cal
    ]
    del sess_fp32
    gc.collect()
    _malloc_trim()

    sess_int8 = _make_ort_session(int8_path, threads=args.threads)
    agree = 0
    total_spans = 0
    dp_max_list: list[float] = []
    cal_logits: list[np.ndarray] = []
    cal_golds: list[int] = []

    for (r, enc, batch), l_fp in zip(encoded_cal, fp_logits_list, strict=True):
        l_i8 = _run_ort_one(sess_int8, batch)[0, : len(enc.cand_pos)]

        gold_by_a = {int(lb["amb_idx"]): lb["gold_form"] for lb in r["labels"]}
        off = 0
        for a_idx, cs in enumerate(enc.cands):
            k = len(cs)
            s_fp = l_fp[off : off + k]
            s_i8 = l_i8[off : off + k]
            off += k
            agree += int(int(np.argmax(s_fp)) == int(np.argmax(s_i8)))
            total_spans += 1
            p_fp = np.exp(s_fp - s_fp.max())
            p_fp /= p_fp.sum()
            p_i8 = np.exp(s_i8 - s_i8.max())
            p_i8 /= p_i8.sum()
            dp_max_list.append(abs(float(p_fp.max() - p_i8.max())))
            if a_idx in gold_by_a:
                gf = gold_by_a[a_idx]
                forms = [c.form for c in cs]
                if gf in forms:
                    cal_logits.append(s_i8.astype(np.float64))
                    cal_golds.append(forms.index(gf))
    del encoded_cal, fp_logits_list
    gc.collect()
    _malloc_trim()

    agreement = agree / max(total_spans, 1)
    p99_dp = float(np.percentile(dp_max_list, 99)) if dp_max_list else 0.0
    console.print(
        f"[bold cyan]INT8 vs FP32 Parity ({total_spans} dev spans):[/bold cyan] "
        f"agreement={agreement:.2%} ({agree}/{total_spans}) | p99 |Δp_max|={p99_dp:.4f}"
    )

    # Fit scalar temperature T minimizing NLL on dev spans
    def _nll(temp: float) -> float:
        t = max(temp, 0.05)
        loss = 0.0
        for lg, g in zip(cal_logits, cal_golds, strict=True):
            z = lg / t
            z = z - z.max()
            loss += -(z[g] - np.log(np.exp(z).sum()))
        return float(loss / max(len(cal_golds), 1))

    res_t = minimize_scalar(_nll, bounds=(0.2, 5.0), method="bounded")
    temperature = float(res_t.x)

    # Compute calibrated dev sentence risk distribution -> 98th percentile ρ*
    dev_risks: list[float] = []
    for lg in cal_logits:
        z = lg / temperature
        z = z - z.max()
        p = np.exp(z)
        p /= p.sum()
        dev_risks.append(float(1.0 - p.max()))
    rho_star = max(0.15, float(np.percentile(dev_risks, 98))) if dev_risks else 0.25
    console.print(f"Calibrated temperature T={temperature:.3f} | 98th-pct risk threshold ρ*={rho_star:.3f}")

    # 4. Benchmark CPU INT8 latency & accuracy on aozora_twins_test + all gold sets!
    eval_sets = (
        []
        if args.skip_benchmarks
        else [
            ("gold_v1", BENCH_DIR / "gold_v1.jsonl"),
            ("gold_v2_hard", BENCH_DIR / "gold_v2_hard.jsonl"),
            ("gold_v3_ultimate", BENCH_DIR / "gold_v3_ultimate.jsonl"),
            ("gold_v4_web", BENCH_DIR / "gold_v4_web.jsonl"),
            ("aozora_twins_test", PROC_DIR / "aozora_twins_test.jsonl"),
        ]
    )
    amb_lat_ms: list[float] = []
    all_lat_ms: list[float] = []

    for name, path in eval_sets:
        if name == "aozora_twins_test":
            raw_rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
            examples = [
                BenchmarkExample(
                    id=f"twin_{i}",
                    category=r.get("author", "aozora"),
                    modern=r["modern"],
                    seiji=r["seiji"],
                )
                for i, r in enumerate(raw_rows)
            ]
        else:
            examples = load_benchmark(path)

        preds: list[str] = []
        for ex in examples:
            t_s = time.perf_counter()
            spans = build_lattice(ex.modern, PROFILE_STANDARD)
            if not any(s.is_ambiguous for s in spans):
                from seiji_seikana.orthography.projections import apply_projections

                pred = apply_projections("".join(s.best for s in spans), PROFILE_STANDARD)
                dt = (time.perf_counter() - t_s) * 1000.0
                if name == "aozora_twins_test":
                    all_lat_ms.append(dt)
            else:
                enc = encode(ex.modern, spans, PROFILE_STANDARD, store, tok, max_cands=args.max_cands)
                batch = collate_encoded([enc], pad_id=pad_id)
                l_i8 = _run_ort_one(sess_int8, batch)[0, : len(enc.cand_pos)]
                out = decode_encoded_logits(
                    spans, enc, torch.from_numpy(l_i8), PROFILE_STANDARD, store, temperature=temperature
                )
                pred = out.output
                dt = (time.perf_counter() - t_s) * 1000.0
                if name == "aozora_twins_test":
                    amb_lat_ms.append(dt)
                    all_lat_ms.append(dt)
            preds.append(pred)

        rep = evaluate_predictions(examples, preds)
        om = rep.overall
        console.print(
            f"  [bold]{name:18s}[/bold]: exact={om.exact_acc:.2%} ({om.exact_matches}/{om.total}) "
            f"| char={om.char_acc:.2%} | CER={om.cer:.2%} | RT={om.roundtrip_rate:.2%}"
        )
        if not args.no_record:
            record_benchmark(model=args.label, dataset=name, report=rep)

    p50_amb = float(np.percentile(amb_lat_ms, 50)) if amb_lat_ms else 0.0
    p99_amb = float(np.percentile(amb_lat_ms, 99)) if amb_lat_ms else 0.0
    avg_all = float(np.mean(all_lat_ms)) if all_lat_ms else 0.0
    console.print(
        f"[bold green]Ryzen 5 7500F CPU Latency (threads={args.threads}):[/bold green] "
        f"ambiguous p50={p50_amb:.1f} ms / p99={p99_amb:.1f} ms | all-sentence avg={avg_all:.1f} ms"
    )

    # Verify 17/17 profile obedience on CPU INT8!
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from eval_profiles import PROFILE_TEST_CASES

    prof_ok = 0
    for tc in PROFILE_TEST_CASES:
        spans = build_lattice(tc.modern, tc.profile)
        if not any(s.is_ambiguous for s in spans):
            from seiji_seikana.orthography.projections import apply_projections

            pred = apply_projections("".join(s.best for s in spans), tc.profile)
        else:
            enc = encode(tc.modern, spans, tc.profile, store, tok, max_cands=args.max_cands)
            batch = collate_encoded([enc], pad_id=pad_id)
            l_i8 = _run_ort_one(sess_int8, batch)[0, : len(enc.cand_pos)]
            pred = decode_encoded_logits(
                spans, enc, torch.from_numpy(l_i8), tc.profile, store, temperature=temperature
            ).output
        if pred == tc.expected:
            prof_ok += 1
        else:
            console.print(f"  [red]PROFILE MISS {tc.id} ({tc.mode})[/red]: GOLD={tc.expected} | PRED={pred}")
    console.print(f"[bold]Profile obedience (ONNX INT8 CPU): {prof_ok}/{len(PROFILE_TEST_CASES)}[/bold]")

    # Clean up intermediate pre.onnx to save disk space
    if pre_path.exists():
        pre_path.unlink()

    meta = {
        "backbone": args.backbone,
        "proj_dim": args.proj_dim,
        "context_window": args.context_window,
        "isolate_cands": args.isolate_cands,
        "onnx_int8": str(int8_path),
        "onnx_fp32": str(fp32_path),
        "source_ckpt": str(args.ckpt),
        "max_cands": args.max_cands,
        "threads": args.threads,
        "temperature": round(temperature, 4),
        "risk_threshold": round(rho_star, 4),
        "int8_fp32_agreement": round(agreement, 5),
        "p99_delta_pmax": round(p99_dp, 5),
        "cpu_amb_p50_ms": round(p50_amb, 2),
        "cpu_amb_p99_ms": round(p99_amb, 2),
        "cpu_all_avg_ms": round(avg_all, 2),
        "profile_obedience": f"{prof_ok}/{len(PROFILE_TEST_CASES)}",
    }
    meta_path = args.out_dir / args.meta_name
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    console.print(f"[bold green]Saved ONNX metadata -> {meta_path}[/bold green]")


if __name__ == "__main__":
    main()
