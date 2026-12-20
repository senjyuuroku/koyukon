#!/usr/bin/env python3
"""Evaluate multi-profile control-token obedience across all OrthographyProfile switches.

Tests that a trained model obeys:
  - [KAKIKAE:OFF]      (glyph-level 正字 only; no 1956 kakikae restoration)
  - [KAKIKAE:STANDARD] (standard kakikae restorations: 聯絡, 編輯, 障礙, 遺蹟, 智的, 綜合)
  - [KAKIKAE:STRICT]   (full pre-war print restorations: 刺戟, 屍體, 交叉, 根柢, 浸蝕, 頽廢)
  - [JION:OFF]         (wago historical kana only; jion kana stays modern)
  - [YOU:YAU]          (ichidan volitional 食べよう -> 食べやう vs conservative 食べよう)
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from peft import PeftModel
from rich.console import Console
from rich.table import Table
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from seiji_seikana.models.constrained import SeijiNeuralConverter
from seiji_seikana.orthography.profile import (
    JionMode,
    KakikaeMode,
    OrthographyProfile,
    YouMode,
)

console = Console()


@dataclass(frozen=True)
class ProfileTestCase:
    id: str
    mode: str
    profile: OrthographyProfile
    modern: str
    expected: str


PROFILE_STD = OrthographyProfile()
PROFILE_KAKIKAE_OFF = OrthographyProfile(kakikae=KakikaeMode.OFF)
PROFILE_KAKIKAE_STRICT = OrthographyProfile(kakikae=KakikaeMode.STRICT)
PROFILE_JION_OFF = OrthographyProfile(jion=JionMode.OFF)
PROFILE_YOU_YAU = OrthographyProfile(you=YouMode.YAU)

PROFILE_TEST_CASES: tuple[ProfileTestCase, ...] = (
    # KAKIKAE:OFF vs STANDARD vs STRICT on identical sentences!
    ProfileTestCase(
        "p_off_1", "KAKIKAE:OFF", PROFILE_KAKIKAE_OFF,
        "委員会へ連絡し、編集と総合計画の障害を報告した。",
        "委員會へ連絡し、編集と總合計畫の障害を報告した。",
    ),
    ProfileTestCase(
        "p_std_1", "KAKIKAE:STANDARD", PROFILE_STD,
        "委員会へ連絡し、編集と総合計画の障害を報告した。",
        "委員會へ聯絡し、編輯と綜合計畫の障礙を報告した。",
    ),
    ProfileTestCase(
        "p_off_2", "KAKIKAE:OFF", PROFILE_KAKIKAE_OFF,
        "古い遺跡の調査には知的な判断と知恵が必要である。",
        "古い遺跡の調査には知的な判斷と知惠が必要である。",
    ),
    ProfileTestCase(
        "p_std_2", "KAKIKAE:STANDARD", PROFILE_STD,
        "古い遺跡の調査には知的な判断と知恵が必要である。",
        "古い遺蹟の調査には智的な判斷と智慧が必要である。",
    ),
    ProfileTestCase(
        "p_off_3", "KAKIKAE:OFF", PROFILE_KAKIKAE_OFF,
        "激しい台風が過ぎ去り、車両の防御態勢が整った。",
        "激しい臺風が過ぎ去り、車兩の防御態勢が整った。",
    ),
    ProfileTestCase(
        "p_std_3", "KAKIKAE:STANDARD", PROFILE_STD,
        "激しい台風が過ぎ去り、車両の防御態勢が整った。",
        "激しい颱風が過ぎ去り、車輛の防禦態勢が整った。",
    ),
    ProfileTestCase(
        "p_str_1", "KAKIKAE:STRICT", PROFILE_KAKIKAE_STRICT,
        "強い刺激が思考の根底を揺さぶり、文化の退廃を防いだ。",
        "強い刺戟が思考の根柢を搖さぶり、文化の頽廢を防いだ。",
    ),
    ProfileTestCase(
        "p_str_2", "KAKIKAE:STRICT", PROFILE_KAKIKAE_STRICT,
        "古い書簡には交差する海岸の浸食と堤防の決壊が記されていた。",
        "古い書翰には交叉する海岸の浸蝕と堤防の決潰が記されてゐた。",
    ),
    ProfileTestCase(
        "p_str_3", "KAKIKAE:STRICT", PROFILE_KAKIKAE_STRICT,
        "彼は戦々恐々としながら枯渇した井戸の骨格を調べた。",
        "彼は戰々兢々としながら涸渴した井戸の骨骼を調べた。",
    ),
    # JION:OFF vs JION:ON
    ProfileTestCase(
        "p_joff_1", "JION:OFF", PROFILE_JION_OFF,
        "とうきょうの大学でがいこくのしょうせつを研究している。",
        "とうきょうの大學でがいこくのしょうせつを研究してゐる。",
    ),
    ProfileTestCase(
        "p_jon_1", "JION:ON", PROFILE_STD,
        "とうきょうの大学でがいこくのしょうせつを研究している。",
        "とうきゃうの大學でぐわいこくのせうせつを研究してゐる。",
    ),
    ProfileTestCase(
        "p_joff_2", "JION:OFF", PROFILE_JION_OFF,
        "かがくのけんきゅうを続けるため、早朝に家を出た。",
        "かがくのけんきゅうを續けるため、早朝に家を出た。",
    ),
    ProfileTestCase(
        "p_jon_2", "JION:ON", PROFILE_STD,
        "かがくのけんきゅうを続けるため、早朝に家を出た。",
        "くわがくのけんきうを續けるため、早朝に家を出た。",
    ),
    # YOU:YAU vs YOU:CONSERVATIVE
    ProfileTestCase(
        "p_yau_1", "YOU:YAU", PROFILE_YOU_YAU,
        "明日は早く起きて新しい本を読もうと思い、まず朝ごはんを食べよう。",
        "明日は早く起きて新しい本を讀まうと思ひ、まづ朝ごはんを食べやう。",
    ),
    ProfileTestCase(
        "p_ycon_1", "YOU:CONSERVATIVE", PROFILE_STD,
        "明日は早く起きて新しい本を読もうと思い、まず朝ごはんを食べよう。",
        "明日は早く起きて新しい本を讀まうと思ひ、まづ朝ごはんを食べよう。",
    ),
    ProfileTestCase(
        "p_yau_2", "YOU:YAU", PROFILE_YOU_YAU,
        "この問題についてもう一度深く考えようと決めた。",
        "この問題についてもう一度深く考へやうと決めた。",
    ),
    ProfileTestCase(
        "p_ycon_2", "YOU:CONSERVATIVE", PROFILE_STD,
        "この問題についてもう一度深く考えようと決めた。",
        "この問題についてもう一度深く考へようと決めた。",
    ),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--label", default="Model")
    args = parser.parse_args()

    tok = AutoTokenizer.from_pretrained(str(args.adapter))
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    if args.load_in_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            dtype=torch.bfloat16,
            quantization_config=bnb_cfg,
            device_map="cuda",
            attn_implementation="sdpa",
        )
        model = PeftModel.from_pretrained(base, str(args.adapter))
    else:
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
        )
        model = PeftModel.from_pretrained(base, str(args.adapter)).merge_and_unload()
    model.eval()
    conv = SeijiNeuralConverter(model, tok)

    by_mode: dict[str, list[bool]] = {}
    table = Table(title=f"{args.label} — Multi-Profile Control-Token Obedience")
    table.add_column("ID")
    table.add_column("Mode")
    table.add_column("Raw", justify="center")
    table.add_column("Verified", justify="center")
    table.add_column("Prediction / Diff")

    for tc in PROFILE_TEST_CASES:
        raw = conv.convert_draft_batch([tc.modern], tc.profile, batch_size=1)[0]
        ver = conv.convert_verified_batch([tc.modern], tc.profile, batch_size=1, strict_lattice=True)[0].output
        ok_raw = raw == tc.expected
        ok_ver = ver == tc.expected
        by_mode.setdefault(tc.mode, []).append(ok_ver)
        diff = "OK" if ok_ver else f"GOLD={tc.expected} | PRED={ver}"
        table.add_row(tc.id, tc.mode, "PASS" if ok_raw else "FAIL", "PASS" if ok_ver else "FAIL", diff)

    console.print(table)
    summary = {k: f"{sum(v)}/{len(v)} ({100*sum(v)/len(v):.0f}%)" for k, v in by_mode.items()}
    total_ok = sum(sum(v) for v in by_mode.values())
    total_n = sum(len(v) for v in by_mode.values())
    console.print(f"[bold]Overall Profile Obedience: {total_ok}/{total_n} ({100*total_ok/total_n:.1f}%)[/bold] | {json.dumps(summary)}")


if __name__ == "__main__":
    main()
