"""Unified CLI (`seiji-convert`) for Modern Japanese -> 正字・正仮名 conversion.

Supports:
  - `hybrid` (default when ONNX model exists): 0-ambiguity fastpath -> CPU ONNX INT8
    ModernBERT-ja-130m bidirectional span scorer (<10 ms p50, zero GPU VRAM) with
    optional confidence-gated 8B LLM fallback (`--fallback-8b`).
  - `prior`: Fast CPU-only lattice + empirical corpus count prior (<1 ms/sentence).
  - `symbolic`: Pure rule + lexicon symbolic baseline (zero GPU required).
  - `verified`: Fine-tuned Qwen3/Swallow LoRA + Round-Trip Invariant Verifier +
    automatic `llguidance` Lattice-Constrained Repair on any failure.
  - `constrained`: Strict per-sentence `llguidance` DFA-constrained neural decoding.
  - `raw`: Direct fine-tuned LLM output.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer

from seiji_seikana.models.candidates import convert_with_prior
from seiji_seikana.orthography.profile import (
    PRESETS,
    JionMode,
    KakikaeMode,
    KanjiStandard,
    MazegakiMode,
    OrthographyProfile,
    SokuonMode,
    YouMode,
)
from seiji_seikana.orthography.symbolic import convert_symbolic

app = typer.Typer(help="Convert Modern Japanese to 正字・正仮名 (旧字体・歴史的仮名遣い).")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE = "tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2"
DEFAULT_ADAPTER = REPO_ROOT / "checkpoints" / "swallow-8b-seiji-lora-v3-turbo" / "best"
FALLBACK_ADAPTER = REPO_ROOT / "checkpoints" / "qwen3-4b-seiji-lora-v3-turbo" / "best"
DEFAULT_ONNX_DIR = REPO_ROOT / "checkpoints" / "onnx"


def _resolve_adapter(adapter: Path | None) -> Path:
    if adapter is not None:
        return adapter
    if DEFAULT_ADAPTER.exists():
        return DEFAULT_ADAPTER
    return FALLBACK_ADAPTER


def _build_profile(
    preset: str,
    kakikae: str | None,
    jion: str | None,
    you: str | None,
    sokuon: str | None,
    kouki_ivs: bool,
) -> OrthographyProfile:
    if preset not in PRESETS:
        raise typer.BadParameter(f"Unknown preset {preset!r}; choose from {list(PRESETS)}")
    p = PRESETS[preset]
    return OrthographyProfile(
        kanji_standard=KanjiStandard.KOUKI_IVS if kouki_ivs else p.kanji_standard,
        kakikae=KakikaeMode(kakikae) if kakikae else p.kakikae,
        mazegaki=p.mazegaki if not kouki_ivs else MazegakiMode.OFF,
        sokuon=SokuonMode(sokuon) if sokuon else p.sokuon,
        jion=JionMode(jion) if jion else p.jion,
        you=YouMode(you) if you else p.you,
    )


@app.command()
def convert(
    text: Annotated[str | None, typer.Argument(help="Input text (reads stdin if omitted).")] = None,
    engine: Annotated[
        str,
        typer.Option("--engine", "--mode", "-m", help="hybrid | prior | symbolic | verified | constrained | raw"),
    ] = "hybrid",
    preset: Annotated[str, typer.Option("--preset", "-p", help="standard | strict | relaxed")] = "standard",
    kakikae: Annotated[str | None, typer.Option("--kakikae", help="off | standard | strict")] = None,
    jion: Annotated[str | None, typer.Option("--jion", help="on | off")] = None,
    you: Annotated[str | None, typer.Option("--you", help="conservative | yau")] = None,
    sokuon: Annotated[str | None, typer.Option("--sokuon", help="small | large")] = None,
    kouki_ivs: Annotated[bool, typer.Option("--kouki-ivs", help="Emit Unicode Kangxi SVS glyphs")] = False,
    onnx_dir: Annotated[Path, typer.Option("--onnx-dir")] = DEFAULT_ONNX_DIR,
    base_model: Annotated[str, typer.Option("--base-model")] = DEFAULT_BASE,
    adapter: Annotated[Path | None, typer.Option("--adapter")] = None,
    fallback_8b: Annotated[bool, typer.Option("--fallback-8b", help="Enable confidence-gated 8B fallback in hybrid mode")] = False,
) -> None:
    """Convert Modern Japanese text into 正字・正仮名."""
    profile = _build_profile(preset, kakikae, jion, you, sokuon, kouki_ivs)

    src = text if text is not None else sys.stdin.read()
    lines = src.splitlines()
    if not lines:
        return

    if engine == "symbolic":
        for ln in lines:
            typer.echo(convert_symbolic(ln, profile) if ln.strip() else ln)
        return

    if engine == "prior":
        for ln in lines:
            typer.echo(convert_with_prior(ln, profile) if ln.strip() else ln)
        return

    if engine == "hybrid":
        from seiji_seikana.models.hybrid import HybridSeijiConverter

        llm_fb = None
        if fallback_8b:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

            from seiji_seikana.models.constrained import SeijiNeuralConverter

            adp = _resolve_adapter(adapter)
            tok = AutoTokenizer.from_pretrained(str(adp))
            if tok.pad_token_id is None:
                tok.pad_token = tok.eos_token
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            base = AutoModelForCausalLM.from_pretrained(
                base_model,
                dtype=torch.bfloat16,
                quantization_config=bnb,
                device_map="cuda",
                attn_implementation="sdpa",
            )
            m = PeftModel.from_pretrained(base, str(adp))
            m.eval()
            llm_fb = SeijiNeuralConverter(m, tok)

        conv = HybridSeijiConverter(onnx_dir=onnx_dir, llm_fallback=llm_fb)
        for ln in lines:
            typer.echo(conv.convert(ln, profile).output if ln.strip() else ln)
        return

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from seiji_seikana.models.constrained import SeijiNeuralConverter

    adp = _resolve_adapter(adapter)
    if not adp.exists():
        raise typer.BadParameter(
            f"LoRA adapter not found at {adp}. Run training first or use --engine hybrid."
        )

    tok = AutoTokenizer.from_pretrained(str(adp))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        base_model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    model = PeftModel.from_pretrained(base, str(adp)).merge_and_unload()
    model.eval()
    conv = SeijiNeuralConverter(model, tok)

    non_empty_idx = [i for i, ln in enumerate(lines) if ln.strip()]
    non_empty_txt = [lines[i] for i in non_empty_idx]

    if engine == "raw":
        from seiji_seikana.orthography.projections import apply_projections

        outs = [apply_projections(o, profile) for o in conv.convert_draft_batch(non_empty_txt, profile)]
    elif engine == "constrained":
        outs = [conv.convert_constrained(t, profile) for t in non_empty_txt]
    elif engine == "verified":
        outs = [r.output for r in conv.convert_verified_batch(non_empty_txt, profile)]
    else:
        raise typer.BadParameter(f"Unknown engine {engine!r}")

    out_lines = list(lines)
    for idx, converted in zip(non_empty_idx, outs, strict=True):
        out_lines[idx] = converted
    typer.echo("\n".join(out_lines))


if __name__ == "__main__":
    app()
