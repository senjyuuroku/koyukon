# seiji-seikana — System Architecture & Roadmap

## 1. Mission
Build the highest-accuracy local **Modern Japanese → 正字・正仮名 (旧字体・歴史的仮名遣い)** converter possible, targeting **>99.5% character accuracy** across both literary prose and modern 2020s Japanese (essays, tech, casual speech) with **zero hallucination** and **scholarly orthographic precision**.

Target hardware: **AMD Ryzen 5 7500F / 32 GB RAM / NVIDIA RTX 5070 Ti (16 GB VRAM, Blackwell, CUDA 13.5)**.

---

## 2. Why Pure Rules AND Pure LLMs Both Fail

| Failure Mode | Pure Rule/Dict Engine | Unconstrained LLM | **Our Neuro-Symbolic System** |
|---|---|---|---|
| Merged Shinjitai (`弁→辨/瓣/辯`, `予→豫/予`, `台→臺/台`) | Fails outside fixed compound lists | Good, occasional drift | **Neural context + constrained candidate lattice** |
| 同音の漢字による書きかえ (`連絡→聯絡`, `注文→註文`, `知的→智的`, `知識≠智識`) | Over/under-applies on contextual words | Inconsistent strictness | **Profile-conditioned model + deterministic whitelist/blacklist** |
| Kana-only homographs (`いる→ゐる/いる`, `そう→さう/そふ`, `じしん→ぢしん/じしん`) | Morphological errors break conversion | Strong in context | **Fine-tuned neural context disambiguation** |
| Modern grammar & slang (`食べよう`, `買おう→買はう`, `でしょう→でせう`, `言っちゃった`) | Fragile rules | Sometimes over-archaicizes into 文語 | **Explicit modern-grammar training + style tokens** |
| Long-text fidelity & rare glyphs (康熙字典体 / IVS / NFC safety) | 100% faithful | Drops words / hallucinates / breaks IVS | **Round-trip invariant verifier + deterministic IVS projection** |

---

## 3. Canonical Internal Representation & Orthographic Profiles

To keep training clean and eliminate ambiguity across orthographic conventions, the neural model targets **one canonical representation**, and deterministic projections handle surface-level variants:

### Canonical Target Representation
1. **Kanji**: Traditional Unified CJK (`SEIIJI_UNI`: `國`, `學`, `體`, `舊`, `邊`, `齋`, `澤`, `廣`, `萬`, `與`, `齒`, `龍`, `鷗`, `麴`) — NFC-safe, never raw CJK Compatibility Ideographs (`辶`, `神`).
2. **Kana**: Modern Japanese grammar rendered in strict **歴史的仮名遣い**, keeping **small 拗音・促音** (`っ/ゃ/ゅ/ょ`, e.g., `言って`, `とうきゃう`, `ちゃうど`).
   - *Why small 拗促音 internally?* Converting canonical `small → LARGE` (`言って→言つて`, `とうきゃう→とうきやう`, `ちゃうど→ちやうど`) is **100% lossless and deterministic**, whereas `LARGE → small` is ambiguous (`冷やす` vs `百`).
3. **Modern `〜よう` (一段/カ変/サ変 意志・推量)**: Kept as `食べよう / 來よう / しよう` (following post-war scholarly 正仮名 consensus: Fukuda Tsuneari / Maruya Saiichi), while 五段 意志形 strictly uses `-au` (`買はう`, `行かう`, `書かう`, `待たう`, `讀まう`, `死なう`) and `だらう / でせう / ませう` use historical forms.
4. **Control Tokens (Model-Conditioned Axes)**:
   - `[KAKIKAE:OFF | STANDARD | STRICT]` — whether to restore pre-1956 同音の漢字による書きかえ (`連絡→聯絡`, `編集→編輯`, `知的→智的`, etc.).
   - `[MAZE:OFF | ON]` — whether to restore 交ぜ書き (`改ざん→改竄`, `破たん→破綻`).
   - `[JION:OFF | ON]` — whether to apply 字音仮名遣い to kana-written Sino-Japanese words (`てふてふ`, `ぢしん`, `くわじ`, `ぐわいこく`).

### Deterministic Post-Projections (Lossless)
- `sokuon_mode=LARGE`: `っ→つ`, `ゃ→や`, `ゅ→ゆ`, `ょ→よ` (excluding katakana loanwords unless requested).
- `kanji_standard=KOUKI_IVS`: applies Moji_Joho / Adobe-Japan1 IVS (`神󠄁`, `社󠄁`, `海󠄁`, `漢󠄁`, `著󠄁`, `頻󠄁`, `道󠄁`, etc.) deterministically on top of `SEIIJI_UNI`.
- `odori_mode`: preserve or restore `々/ゝ/ゞ`.

---

## 4. The Secret Sauce: Asymmetry Data Engine & Round-Trip Invariant

### Key Linguistic Asymmetry
- **Forward (`現代 → 正字・正仮名`)** is **1-to-many** (hard, ambiguous).
- **Reverse (`正字・正仮名 → 現代`)** is **many-to-1** (nearly deterministic!).

```
  Authentic Pre-1946 Text (正字・正仮名)
                │
                ▼  Deterministic Reverse Modernizer (many-to-1)
  Synthetic Modern Input (新字・現代仮名遣い)
                │
                ▼  (Input, Gold Target) Training Pair!
```

This single invariant powers **both** training data creation and inference-time verification:

### 4-Tier Training Corpus
1. **Tier 1 — Authentic Human Parallel (Gold)**:
   - Aozora Bunko works that exist in *both* `旧字旧仮名` and `新字新仮名` editions, sentence-aligned and filtered for pure orthographic diffs (excluding editorial rewrites).
2. **Tier 2 — Massive Reverse-Modernized Classics (Silver-Gold, millions of sentences)**:
   - All Aozora Bunko `旧字旧仮名` works + Japanese Wikisource pre-1946 texts + NDL/CHJ Meiji-Taisho-Showa prose → run through our `seiji_to_modern()` reverse engine → millions of authentic contextual disambiguation examples (`辨/瓣/辯`, `ゐる/いる`, `聯絡`, `ぢしん/じしん`, etc.).
   - Filter out heavy 文語 (classical grammar) or tag with `[GRAMMAR:BUNGO]` vs `[GRAMMAR:KOUGO]` so the model never hallucinates classical verb endings on modern prose!
3. **Tier 3 — Modern 2020s Domain Adaptation (Round-Trip Filtered Distillation)**:
   - Sample modern Japanese prose (Wikipedia-ja, news, tech blogs, casual dialogue, modern fiction).
   - Convert with **Symbolic Engine + Local Teacher LLM** (`gemma-4-26B-A4B` / `gemma-4-12B` via `llama-server`) on ambiguous spans.
   - **Strict Round-Trip Filter**: accept a synthetic pair `(x, y)` *only if* `reverse_modernize(y) == normalize(x)`. This automatically rejects 99.9% of teacher hallucinations!
4. **Tier 4 — Contrastive Minimal-Pair Augmentation**:
   - Dense targeted pairs covering every rare 1-to-many kanji split, every contextual 書きかえ pair, every 四つ仮名/ワ行/ハ行 homograph, and every modern colloquial inflection.

---

## 5. Model Strategy (Optimized for RTX 5070 Ti 16 GB)

### Phase A — Primary SOTA Transducer (Fine-Tuned Japanese Causal LM)
- **Base candidates** (benchmarked on 正字 tokenizer fertility first):
  - `Qwen/Qwen3-4B` (BF16 LoRA/DoRA or full FT w/ 8-bit AdamW + grad ckpt — fits easily in 16 GB!)
  - `Qwen/Qwen2.5-7B` or `Qwen/Qwen3-8B` (4-bit QLoRA r=64 — ~10-12 GB VRAM)
  - `google/gemma-3-4b-pt` / `llm-jp` / `ByT5` (character-level baseline comparison)
- **Training format**: clean instruction/control-token prefix + sentence/paragraph window (preserving multi-sentence discourse context for pronouns/homographs like `予` or `じしん`), computing loss **only on target tokens**.
- **Inference speed**: 4B model in BF16 or AWQ/GGUF runs at 100–250+ tok/s locally on RTX 5070 Ti.

### Phase B — Alignment-Verified Decoding & Repair Layer
At inference time, every model output `y` passes through the **Alignment Verifier**:
1. Character/span alignment between input `x` and `reverse_modernize(y)`.
2. Check zero leaked 新字体 (e.g., `国`, `学`, `体`) and valid 正字 codepoints.
3. Check zero dropped/hallucinated content words (edit distance of `reverse_modernize(y)` vs `x` must be 0 outside explicitly enabled `MAZE` spans).
4. Any span failing verification triggers automatic **constrained re-generation / symbolic lattice repair** + logs a confidence warning.

### Phase C — Fast Production Distillation (Optional Later Phase)
Once the 4B/8B transducer + verifier exceeds 99.5% on our benchmark, optionally distill into:
- A tiny **~150M–350M ModernBERT-ja / DeBERTa-v3-ja span disambiguator** paired with the symbolic lattice (runs at >1,000 sent/sec on CPU / ONNX / Rust!).

---

## 6. Phased Execution Plan

- **Phase 1 (Current — Foundation & Evaluation)**:
  - Repo scaffold, orthographic profiles, core lexicon tables (1-to-1 正字, 1-to-many ambiguity groups, 同音の漢字による書きかえ, historical kana maps).
  - Deterministic **Reverse Modernizer (`seiji_to_modern`)** + unit tests.
  - **12-category Adversarial Gold Benchmark (`gold_v1.jsonl`)** + `seiji-eval` harness.
- **Phase 2 — Symbolic Baseline & Comprehensive Lexicons**:
  - Integrate UniDic + Sudachi morphological analyzer, full historical verb/adjective conjugation engine, full JIS/康熙/表外字 正字 tables, complete 1956+ extended 書きかえ dictionary, and Moji_Joho IVS table.
  - Benchmark Symbolic Baseline on `gold_v1.jsonl` to quantify exact ceiling per category.
- **Phase 3 — Data Engine (Aozora + Reverse Synthesis + Modern Distillation)**:
  - Automated Aozora Bunko crawler/cleaner/aligner (Tier 1 parallel + Tier 2 reverse-modernized 口語 works).
  - Modern 2020s round-trip-filtered distillation pipeline using local `llama-server` (`gemma-4-26B-A4B`).
  - Expand gold benchmark to 500+ human-audited sentences (`gold_v2.jsonl`, strict train/val/test leak prevention).
- **Phase 4 — Model Training on RTX 5070 Ti**:
  - Tokenizer fertility benchmark on 正字・正仮名 across Qwen3-4B / Qwen3-8B / Gemma-3-4B / ByT5.
  - Fine-tune primary transducer with control tokens + curriculum (Tier 2 → Tier 1 + Tier 3 + Tier 4).
  - Error analysis loop on `gold_v2.jsonl` → targeted data augmentation → v2 model.
- **Phase 5 — Alignment Verifier, Constrained Repair & Packaging**:
  - Build zero-hallucination verifier + constrained repair loop.
  - CLI, Python library, GGUF/vLLM local server, batch EPUB/text converter (and optional fast distilled CPU/Rust engine).
