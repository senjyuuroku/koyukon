# 古猶今 (Koyukon)

**古猶今** (`seiji-seikana`) is a local, neuro-symbolic **Modern Japanese → 正字・正仮名 (旧字体・歴史的仮名遣い)** converter with a minimal editorial WebUI (text & full-book EPUB conversion) and a Manifest V3 browser extension for automatic full-page conversion.

> **Input (Modern Japanese):**
> 大きなじしんが起きたあとも、彼女は弁論大会の会場で弁当を広げながら、データの改ざんや情報漏えいへの対策を堂々と語り、聴衆の拍手にじしんを取り戻した。やがて靴をはいて庭に出ると、傍らにいる猫にはまだ時間と手間がいるのだと気づき、向かい合わせに座って「ちょっと恥ずかしいけれど、インターネットの時代も悪くないのではなかろうか」と静かに笑っていた。
>
> **Output (古猶今 v11 · Mazegaki ON · Sokuon LARGE):**
> 大きな**ぢしん**が起きたあとも、彼女は**辯**論大會の會場で**辨**當を廣げながら、データの**改竄**や**情報漏洩**への對策を堂々と語り、聽衆の拍手に**じしん**を取り戾した。やがて**靴をはいて**庭に出ると、傍らに**ゐる**猫にはまだ時間と手間が**いる**のだと**氣づき**、**向かひ合はせ**に座つて「**ちよつと恥づかしい**けれど、**インターネツト**の時代も惡くないのでは**なからうか**」と靜かに**笑つてゐた**。

---

## Highlights

- **Neuro-Symbolic Architecture**: Deterministic morphological & orthographic lattice (`SudachiPy` + 204k-entry Daijirin4/Nikkoku2 lexicon + curated kanji/kana/bungo/verb rules) paired with a gloss-aware bidirectional **3-family heterogeneous span scorer cascade**: `ModernBERT-ja-130M v11` pure-CE fast path → lazy-loaded **`ModernBERT-ja-310M v11`** (SB Intuitions MLM, 102k BPE, 60%) + **`cl-nagoya/ruri-v3-310m v11`** (Nagoya Univ. contrastive semantic retrieval, 102k BPE, 20%) + **`nlp-waseda/roberta-large-japanese-seq512 v11`** (Waseda Univ. RoBERTa-Large 355M `h=1024`, 32k SentencePiece, 20%), trained on 404k hard-mined multi-domain Aozora + 1946 Imperial Diet + non-Aozora Wikisource + `Qwen3-Swallow-8B` KD + sibling-homophone contrast spans with candidate-block attention isolation.
- **1→N Kanji & Homophone Kana Disambiguation**: Splits context-dependent kanji (`弁 → 辯/辨/瓣/辦/辮/弁`, `画 → 畫/劃`, `予 → 豫/予`, `余 → 餘/余`, `芸 → 藝/芸`) and dense multi-way kana homophones (`あい → 愛/藍/合`, `しょうかい → 商会/紹介/照会`, `こうほう → 広報/航法/後方`, `じしん → ぢしん/じしん`, `いる → ゐる/いる`) in full sentence context.
- **Context-Aware 交ぜ書き (Mazegaki) Restoration**: Optional restoration of 470+ modern kanji+hiragana mixed spellings (`情報漏えい → 情報漏洩`, `改ざん → 改竄`, `破たん → 破綻`, `ひぼう中傷 → 誹謗中傷`), **neural context disambiguation** for ambiguous pairs (`しん食 → 浸蝕/侵蝕`, `せい算 → 精算/清算`, `よう解 → 溶解/熔解`, `かい滅 → 潰滅/壞滅`), and a **meta-linguistic quote guard** (`交ぜ書きの「改ざん」` stays intact).
- **Configurable Orthography Profiles** (`17/17` verified):
  - `Kakikae`: `OFF` / `STANDARD` / `STRICT` (同音の漢字による書きかえ restoration, e.g. `連絡 → 聯絡`, `編集 → 編輯`)
  - `Jion`: `ON` / `OFF` (字音仮名遣い toggle)
  - `Sokuon`: `SMALL` / `LARGE` (enlarges both hiragana & katakana small kana while preserving non-geminate `あっ！`/`えっ？`/`っす`)
  - `You`: `CONSERVATIVE` / `YAU` · `KanjiStandard`: Unicode Seiji / `KOUKI_IVS` (康熙字典体 IVS) · `Mazegaki`: `ON` / `OFF`
- **Meta-Linguistic Shinjitai Guard**: Preserves quoted modern characters when discussing the shinjitai glyph itself (e.g. `新字体の「弁」は、旧字体の「辨」「辯」「瓣」…` keeps `「弁」` intact while converting the rest).
- **Dual Inference Modes**:
  - **CPU Hybrid v11 (Default)**: 8-bit `MatMulNBits` ONNX Runtime (**`99.91%`** INT8/FP32 parity across all three large specialists: `ModernBERT-310M`, `ruri-v3-310m`, and `Waseda RoBERTa-Large 355M`) with concurrent `B=1` execution (`0 GB` VRAM, ~0.6 GB idle RAM with 5-min specialist auto-unload).
  - **GPU Turbo v11 (Optional Toggle)**: Batched PyTorch BF16 cascade (`~2.0 GB` VRAM when active, auto-unloads back to `0 MB` after 5 min idle) with **`100.00%` (`1,491/1,491`) bit-for-bit CPU parity** across all three architectures & two tokenizers.
- **Lossless EPUB Conversion (`epub.py` & WebUI `EPUB` tab)**: Drag-and-drop `.epub` conversion that preserves `<ruby>` furigana, inline tags, vertical CSS, images, cover, and TOC while converting prose in full paragraph context (`~10.8s` for a full 300-page novel on GPU Turbo).
- **Manifest V3 Browser Extension (`extension/`)**: Paragraph-level inline-tag stitching (`<a>`, `<b>`, `<span>`, `<ruby>` without breaking sentence context), viewport-first progressive batching, LRU cache, Mazegaki toggle, and lossless toggle-off restore.

---

## Evaluation & Speed

**古猶今** runs immediately out of the box in **Symbolic Mode** (pure GitHub repo, zero model downloads needed), and scales to **Full Hybrid Mode** when the optional ONNX/PyTorch model pack + lexicon databases are present.

### Accuracy & Latency — Curated & Round-Trip-Filtered Suites (1,491 Sentences)

| Dataset | Full Hybrid v11 (CPU / GPU) | Notes |
|---|---:|---|
| **`gold_v1`** (89 core tests) | **98.88% (88/89)** | Core 1-to-1 kanji & kana rules |
| **`gold_v2_hard`** (36 tricky homographs) | **100.00% (36/36)** | Multi-homophone & 1→N traps |
| **`gold_v3_ultimate`** (50 hard edge cases) | **100.00% (50/50)** | 10/10 1→N kanji, yotsugana, shimo-nidan |
| **`gold_v4_web`** (100 unseen modern web) | **100.00% (100/100)** | Modern web / tech / business Japanese |
| **`gold_v5_wild`** (100 unseen SNS/news/wild) | **100.00% (100/100)** | Wild SNS, news, essays, 3-way homophones |
| **`gold_v6_extreme`** (100 unseen extreme stress) | **100.00% (100/100)** | 6-way 弁, 3-way かじ, 余/予, parliamentary/science/bungo |
| **`aozora_twins_test`** (1,016 filtered Aozora sents) | **99.51% (1,011/1,016)** | Clean kougo twin test split (all 5 remaining diffs are gold typos) |
| **Total (7 Suites)** | **99.60% (1,485/1,491)** | **17/17 profiles · 24/24 ambiguous 交ぜ書き · 100.00% (1,491/1,491) CPU↔GPU parity** |

### Unfiltered Raw-Aozora Word-Level Kana Change F1 (50 Distinct Twin Works · 18,346 Sentences)

Because `aozora_twins_test` is pre-filtered to clean kougo round-trip sentences, we also evaluate directly on **50 unfiltered raw Aozora Bunko twin works** (zero `seiji_to_modern()` filtering, zero bungo filtering, pure-hiragana word-level Change Precision / Recall / F1 across 18,346 sentences):

| Split (Unfiltered Raw Aozora Twins) | Precision | Recall | Change F1 | Wrong Changes | Wrong Forms | Missed |
|---|---:|---:|---:|---:|---:|---:|
| **All 50 Works** (18,346 sents · 14,476 changes) | **98.36%** | **96.54%** | **97.44** | 172 | 59 | 437 |
| **Held-Out 15 Works** (7,054 sents, author-disjoint) | **98.57%** | **96.07%** | **97.30** | 78 | 18 | 253 |

*(Remaining ~2.6% gap on unfiltered Aozora is largely edition wording differences plus pre-war author convention splits such as `見よう/見やう`, `思うて/思ふて`, `向う/向ふ`, and `用ゐる/用ひる`, where 古猶今 v11 follows strict Daijirin4 / majority pre-war usage.)*

### Beyond-Aozora Out-of-Domain Evaluation (3,312 Zero-Aozora Sentences · 4 Historical Domains)

To measure true out-of-domain generalization completely outside Aozora Bunko (`0%` Aozora titles, `0%` Aozora authors, `0%` training overlap), we evaluate on **3,312 sentences** across four independent non-Aozora public-domain corpora (with an untouched speaker- and work-disjoint **Held-Out split of 1,803 sentences**):

| Non-Aozora Domain | Source | Sents | Kana Change F1 | 1→N Kanji Acc |
|---|---|---:|---:|---:|
| **1946 Imperial Diet Minutes** | NDL Official API (90th Session, 101 politicians, 10 policy topics) | 1,200 | **99.57** | **99.5%** |
| **Pre-War Textbooks, Law & Tribunals** | Ja-Wikisource (`初等科國語`, `国史概説`, `財産税法`, Tokyo Trial) | 512 | **98.21** | **100.0%** |
| **Pre-War Essays & Nonfiction** | Ja-Wikisource (34 non-Aozora history/linguistics/art/criticism works) | 800 | **94.01** | **81.5%** |
| **Meiji Bungo Translations** | Ja-Wikisource (27 Meiji literary bungo translations) | 800 | **95.60** | **93.1%** |
| **Overall (All 4 Zero-Aozora Domains)** | **古猶今 v11 (CPU, 9.5 ms/sent)** | **3,312** | **97.70** (`98.01% P / 97.38% R`) | **95.97%** (`357/372`) |
| **Untouched Held-Out Split** | **Speaker- & work-disjoint OOD test** | **1,803** | **97.75** (`98.14% P / 97.36% R`) | **97.60%** (`163/167`) |

### Full-Novel Speed — 夏目漱石『こころ』 (1,346 Paragraphs · 160,546 Chars)

| Engine | Total Time | Throughput | Peak VRAM | Parity |
|---|---:|---:|---:|---:|
| **CPU Hybrid** (Ryzen 5 7500F) | **46.37 s** | 3,462 chars/s | 0 MB | Baseline |
| **GPU Turbo** (RTX 5070 Ti BF16) | **10.80 s** | **14,863 chars/s** | 1,497 MB | **1,346 / 1,346 (100.00%)** |

---

## Repository Structure

```text
├── src/seiji_seikana/
│   ├── orthography/       # Symbolic lattice, kanji/kana tables, projections, reverse modernizer, mazegaki
│   ├── models/            # ModernBERT-ja span scorer (isolated candidates), hybrid CPU/GPU cascade, SQLite store
│   ├── eval/              # Metrics, round-trip verifier, telemetry
│   ├── epub.py            # Structure-preserving EPUB -> 正字・正仮名 converter
│   └── cli.py             # CLI entrypoints (`seiji-convert`, `seiji-eval`, `seiji-reverse`)
├── scripts/
│   ├── dashboard.py       # HTTP API & WebUI server (Text + EPUB conversion, GPU Turbo toggle)
│   ├── dashboard_ui.html  # Minimal Japanese letterpress WebUI (light/dark, vertical reading, EPUB drop)
│   ├── install_service.sh # Linux systemd --user auto-start installer
│   ├── train_span_scorer.py / export_onnx.py
│   ├── build_v8_glosses.py / build_v8_data.py / build_v8_1_data.py / build_v9_data.py / build_v9_glosses.py / build_v10_data.py / build_v10_glosses.py / build_v11_data.py / build_v11_glosses.py
│   └── eval_profiles.py
├── extension/             # Manifest V3 Chrome/Edge extension (paragraph stitching + popup + hanko icons)
├── data/benchmark/        # Hand-verified public benchmarks (`gold_v1` through `gold_v6_extreme`)
├── tests/                 # Unit & integration test suite (203 tests)
└── docs/ARCHITECTURE.md   # System design & neuro-symbolic overview
```

> **Out of the box vs. Model Pack:** Without any extra downloads, cloning this repo gives you **Symbolic Mode** (morphological rules, verb/yotsugana conjugations, curated 1→N kanji compounds, 470+ 交ぜ書き rules, meta-linguistic shinjitai guard, WebUI, EPUB converter, and browser extension). To enable full neural context disambiguation (**Full Hybrid Mode**), extract the model & lexicon pack (`checkpoints/onnx/` + `data/processed/`) into the repo root, or regenerate them locally using the scripts in `scripts/`.

---

## Quickstart

### 1. Install & Run Tests

```bash
uv sync --extra dev --extra nlp --extra lexicon
uv run pytest -q
node extension/test_stitching.mjs
```

*(Optional: if you have the `koyukon-v11-models.zip` pack, unzip it in the repository root before starting the server to enable neural disambiguation.)*

### 2. Run the WebUI & API Server

```bash
uv run python scripts/dashboard.py --host 0.0.0.0 --port 8765
# Open http://localhost:8765 (or http://<your-lan-ip>:8765)
```

Or install as a background `systemd --user` service on Linux:

```bash
./scripts/install_service.sh --install
```

### 3. Load the Browser Extension (Chrome / Edge / Brave)

1. Open `edge://extensions` (or `chrome://extensions`) and enable **Developer mode**.
2. Click **Load unpacked** and select the `extension/` directory.
3. Click the **古** seal icon in the toolbar to configure server URL, auto-convert, Mazegaki restoration, and orthography toggles.

### 4. CLI Usage

```bash
uv run seiji-convert "弁論大会で弁当を食べながら、じしんを取り戻した。"
uv run seiji-reverse "國立大學の圖書館で辨當を食べてゐる。"
```
