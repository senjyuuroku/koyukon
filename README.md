# 古猶今 (Koyukon)

**古猶今** (`seiji-seikana`) is a local, neuro-symbolic **Modern Japanese → 正字・正仮名 (旧字体・歴史的仮名遣い)** converter with a minimal WebUI (text & full-book EPUB conversion), CLI, and Manifest V3 browser extension.

> **Input:**
> 大きなじしんが起きたあとも、彼女は弁論大会の会場で弁当を広げながら、データの改ざんや情報漏えいへの対策を堂々と語り、聴衆の拍手にじしんを取り戻した。やがて靴をはいて庭に出ると、傍らにいる猫にはまだ時間と手間がいるのだと気づき、向かい合わせに座って「ちょっと恥ずかしいけれど、インターネットの時代も悪くないのではなかろうか」と静かに笑っていた。
>
> **Output (古猶今 v11 · Mazegaki ON · Sokuon LARGE):**
> 大きな**ぢしん**が起きたあとも、彼女は**辯**論大會の會場で**辨**當を廣げながら、データの**改竄**や**情報漏洩**への對策を堂々と語り、聽衆の拍手に**じしん**を取り戾した。やがて**靴をはいて**庭に出ると、傍らに**ゐる**猫にはまだ時間と手間が**いる**のだと**氣づき**、**向かひ合はせ**に座つて「**ちよつと恥づかしい**けれど、**インターネツト**の時代も惡くないのでは**なからうか**」と靜かに**笑つてゐた**。

---

## Features

- **Neuro-Symbolic Engine**: Deterministic `SudachiPy` + Daijirin4/Nikkoku2 morphological lattice paired with a 3-family neural span-scorer cascade (`ModernBERT-ja-130M` fast path → lazy-loaded `ModernBERT-ja-310M` + `cl-nagoya/ruri-v3-310m` + `nlp-waseda/roberta-large-japanese-seq512` specialists with isolated candidate attention).
- **1→N Kanji & Homophone Kana**: Context-aware splitting for ambiguous kanji (`弁 → 辯/辨/瓣/辦/辮/弁`, `画 → 畫/劃`, `予 → 豫/予`, `余 → 餘/余`, `芸 → 藝/芸`) and kana homophones (`じしん`, `いる`, `かじ`, `あい`, `しょうかい`, `こうほう`).
- **交ぜ書き (Mazegaki) Restoration**: Optional restoration of 470+ mixed kanji/kana words (`情報漏えい → 情報漏洩`, `改ざん → 改竄`), neural disambiguation for ambiguous pairs (`しん食 → 浸蝕/侵蝕`, `せい算 → 精算/清算`, `よう解 → 溶解/熔解`, `かい滅 → 潰滅/壞滅`), plus meta-linguistic quote guards for both shinjitai and mazegaki discussions.
- **Orthography Profiles** (`17/17` verified): Configurable `Kakikae` (`OFF`/`STANDARD`/`STRICT`), `Jion` (`ON`/`OFF`), `Sokuon` (`SMALL`/`LARGE`), `You` (`CONSERVATIVE`/`YAU`), `KanjiStandard` (Seiji / 康熙字典体 IVS), and `Mazegaki` (`ON`/`OFF`).
- **CPU-First + Optional GPU Turbo**:
  - **CPU Hybrid (default)**: 8-bit `MatMulNBits` ONNX Runtime (`99.91%` INT8/FP32 parity across all three specialists, `0 MB` VRAM, ~`600 MB` idle RAM with 5-min specialist auto-unload).
  - **GPU Turbo (optional)**: Batched PyTorch BF16 with **`100.00%` (`1,491/1,491`) CPU↔GPU parity** and automatic VRAM unload after 5 min idle.
- **Lossless EPUB & Browser Extension**: Drag-and-drop `.epub` conversion preserving `<ruby>`, inline tags, vertical CSS, images, and TOC; Chrome/Edge/Brave Manifest V3 extension with paragraph-level inline-tag stitching and lossless toggle-off restore.

---

## Benchmarks (v11)

### Curated & Filtered Suites (1,491 Sentences)

| Suite | Exact Match (CPU / GPU) | Focus |
|---|---:|---|
| `gold_v1` (89) | **98.88% (88/89)** | Core kanji & kana rules |
| `gold_v2_hard` (36) | **100.00% (36/36)** | Homographs & 1→N traps |
| `gold_v3_ultimate` (50) | **100.00% (50/50)** | 1→N kanji, yotsugana, shimo-nidan |
| `gold_v4_web` (100) | **100.00% (100/100)** | Unseen modern web / tech / business |
| `gold_v5_wild` (100) | **100.00% (100/100)** | Unseen SNS, news, 3-way homophones |
| `gold_v6_extreme` (100) | **100.00% (100/100)** | 6-way 弁, 3-way かじ, parliamentary/science/bungo |
| `aozora_twins_test` (1,016) | **99.51% (1,011/1,016)** | Clean kougo twins (all 5 diffs are gold typos) |
| **Total (7 Suites)** | **99.60% (1,485/1,491)** | **`100%` CPU↔GPU parity · `17/17` profiles · `24/24` ambiguous 交ぜ書き** |

### Unfiltered Raw Aozora Twins (50 Works · 18,346 Sentences)

Evaluated directly on raw Aozora Bunko modern/historical twin pairs with zero round-trip or bungo filtering (word-level kana change P/R/F1):

| Split | Precision | Recall | F1 | Wrong Changes | Wrong Forms | Missed |
|---|---:|---:|---:|---:|---:|---:|
| **All 50 Works** (18,346 sents) | **98.36%** | **96.54%** | **97.44** | 172 | 59 | 437 |
| **Held-Out 15 Works** (7,054 sents, author-disjoint) | **98.57%** | **96.07%** | **97.30** | 78 | 18 | 253 |

### Beyond-Aozora Out-of-Domain (3,312 Zero-Aozora Sentences · 4 Domains)

Zero Aozora titles, zero Aozora authors, and zero training overlap (CPU, `9.5 ms/sent` avg):

| Domain | Sents | Kana F1 | 1→N Kanji |
|---|---:|---:|---:|
| 1946 Imperial Diet Minutes (NDL API) | 1,200 | **99.57** | **99.5%** |
| Pre-War Textbooks, Law & Tribunals (Wikisource) | 512 | **98.21** | **100.0%** |
| Pre-War Essays & Nonfiction (34 works) | 800 | **94.01** | **81.5%** |
| Meiji Bungo Translations (27 works) | 800 | **95.60** | **93.1%** |
| **Overall (All 4 Domains)** | **3,312** | **97.70** (`98.01% P / 97.38% R`) | **95.97%** (`357/372`) |
| **Untouched Held-Out Split** | **1,803** | **97.75** (`98.14% P / 97.36% R`) | **97.60%** (`163/167`) |

### Throughput — 夏目漱石『こころ』 (1,346 Paragraphs · 160,546 Chars)

| Mode | Time | Speed | Peak VRAM | Parity |
|---|---:|---:|---:|---:|
| **CPU Hybrid** (Ryzen 5 7500F) | 46.4 s | 3,462 chars/s | 0 MB | Baseline |
| **GPU Turbo** (RTX 5070 Ti BF16) | 10.8 s | 14,863 chars/s | 1.5 GB | **100.00%** |

---

## Quickstart

> **Symbolic Mode vs. Model Packs:** Cloning this repo works immediately in **Symbolic Mode** (morphological & verb rules, curated 1→N kanji compounds, 470+ 交ぜ書き rules, WebUI, EPUB converter, browser extension). To enable full neural disambiguation (**Full Hybrid Mode**), unzip one of the portable model packs into the repo root (`checkpoints/onnx/` + `data/processed/`):
>
> | Pack | Zip Size | Neural Model(s) | Beyond-Aozora Held-Out | Unfiltered Aozora (50 Works) | CPU Speed |
> |---|---:|---|---:|---:|---:|
> | **`v11-mini`** | **60 MB** | Single distilled 30M Reranker (`37 MB`) | **97.47 F1** (`94.4%` 1→N) | **97.17 F1** | **1.4 ms/sent** |
> | **`v11-lite`** | **142 MB** | Single distilled 130M (`131 MB`) | **97.72 F1** (`94.9%` 1→N) | **97.37 F1** | **4.9 ms/sent** |
> | **`v11` (Full)** | **1.6 GB** | 3-Family Cascade (`130M → 310M + ruri-v3 + RoBERTa-Large`) | **97.75 F1** (`97.6%` 1→N) | **97.44 F1** (`100/100` `gold_v6`) | **9.5 ms/sent** |

### 1. Install & Verify

```bash
uv sync --extra dev --extra nlp --extra lexicon
uv run pytest -q
node extension/test_stitching.mjs
```

### 2. Start the WebUI & API Server

```bash
uv run python scripts/dashboard.py --host 0.0.0.0 --port 8765
# Open http://localhost:8765 (or http://<lan-ip>:8765)
```

Optional Linux background service:

```bash
./scripts/install_service.sh --install
```

### 3. Browser Extension (Chrome / Edge / Brave)

1. Open `chrome://extensions` (or `edge://extensions`) and enable **Developer mode**.
2. Click **Load unpacked** and select `extension/`.
3. Click the **古** toolbar icon to set the server URL, auto-convert, Mazegaki, and orthography options.

### 4. CLI

```bash
uv run seiji-convert "弁論大会で弁当を食べながら、じしんを取り戻した。"
uv run seiji-reverse "國立大學の圖書館で辨當を食べてゐる。"
```

---

## Layout

```text
├── src/seiji_seikana/
│   ├── orthography/   # Symbolic lattice, kanji/kana tables, projections, reverse modernizer, mazegaki
│   ├── models/        # Multi-backbone span scorer, CPU/GPU hybrid cascade, SQLite gloss store
│   ├── eval/          # Metrics & round-trip verifier
│   ├── epub.py        # Structure-preserving EPUB converter
│   └── cli.py         # CLI entrypoints
├── scripts/           # WebUI server, systemd installer, dataset/training/ONNX export scripts
├── extension/         # Manifest V3 browser extension
├── data/benchmark/    # Public test suites (gold_v1 – gold_v6_extreme)
├── tests/             # Unit & integration tests (203 tests)
└── docs/ARCHITECTURE.md
```
