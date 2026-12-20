# 古猶今 (Koyukon)

**古猶今** (`seiji-seikana`) is a local, neuro-symbolic **Modern Japanese → 正字・正仮名 (旧字体・歴史的仮名遣い)** converter with a LAN-accessible WebUI Playground/Leaderboard and a Manifest V3 browser extension for automatic full-page conversion.

> **Input (Modern Japanese):**
> 大きなじしんが起きたあとも、彼女は弁論大会の会場で弁当を広げながら、データの改ざんや情報漏えいへの対策を堂々と語り、聴衆の拍手にじしんを取り戻した。やがて靴をはいて庭に出ると、傍らにいる猫にはまだ時間と手間がいるのだと気づき、向かい合わせに座って「ちょっと恥ずかしいけれど、インターネットの時代も悪くないのではなかろうか」と静かに笑っていた。
>
> **Output (古猶今 v7 · Mazegaki ON · Sokuon LARGE):**
> 大きな**ぢしん**が起きたあとも、彼女は**辯**論大會の會場で**辨**當を廣げながら、データの**改竄**や**情報漏洩**への對策を堂々と語り、聽衆の拍手に**じしん**を取り戾した。やがて**靴をはいて**庭に出ると、傍らに**ゐる**猫にはまだ時間と手間が**いる**のだと**氣づき**、**向かひ合はせ**に座つて「**ちよつと恥づかしい**けれど、**インターネツト**の時代も惡くないのでは**なからうか**」と靜かに**笑つてゐた**。

---

## Highlights

- **Neuro-Symbolic Architecture**: Deterministic morphological & orthographic lattice (`SudachiPy` + curated kanji/kana/verb tables) paired with a gloss-aware bidirectional **ModernBERT-ja** span scorer cascade (`130M` fast path → lazy-loaded `310M v7 + 310M v3` specialist ensemble, trained with candidate-block attention isolation and active `Qwen3-Swallow-8B` kanji-substitution distillation).
- **1→N Kanji & Homophone Kana Disambiguation**: Splits context-dependent kanji (`弁 → 辯/辨/瓣/辦/辮/弁`, `画 → 畫/劃`, `予 → 豫/予`, `余 → 餘/余`, `芸 → 藝/芸`) and kana homophones (`じしん → ぢしん/じしん`, `いる → ゐる/いる`, `こうしょう → かうせふ/かうしゃう/...`) in full sentence context.
- **交ぜ書き (Mazegaki) Restoration**: Optional restoration of 470+ modern kanji+hiragana mixed spellings (`情報漏えい → 情報漏洩`, `改ざん → 改竄`, `破たん → 破綻`, `ひぼう中傷 → 誹謗中傷`) with strict false-positive guards.
- **Configurable Orthography Profiles** (`17/17` verified):
  - `Kakikae`: `OFF` / `STANDARD` / `STRICT` (同音の漢字による書きかえ restoration, e.g. `連絡 → 聯絡`, `編集 → 編輯`)
  - `Jion`: `ON` / `OFF` (字音仮名遣い toggle)
  - `Sokuon`: `SMALL` / `LARGE` (enlarges both hiragana & katakana small kana while preserving non-geminate `あっ！`/`えっ？`/`っす`)
  - `You`: `CONSERVATIVE` / `YAU` · `KanjiStandard`: Unicode Seiji / `KOUKI_IVS` (康熙字典体 IVS) · `Mazegaki`: `ON` / `OFF`
- **Meta-Linguistic Shinjitai Guard**: Preserves quoted modern characters when discussing the shinjitai glyph itself (e.g. `新字体の「弁」は、旧字体の「辨」「辯」「瓣」…` keeps `「弁」` intact while converting the rest).
- **Dual Inference Modes**:
  - **CPU Hybrid v7 (Default)**: 8-bit `MatMulNBits` ONNX Runtime with concurrent `B=1` execution (`0 GB` VRAM, ~1.2 GB idle RAM with 5-min specialist auto-unload).
  - **GPU Turbo v7 (Optional Toggle)**: Batched PyTorch BF16 cascade (`~1.5 GB` VRAM when active, auto-unloads back to `0 MB` after 5 min idle) — **11–13× faster** on webpages with **100.00% bit-for-bit output parity**.
- **Manifest V3 Browser Extension (`extension/`)**: Paragraph-level inline-tag stitching (`<a>`, `<b>`, `<span>`, `<ruby>` without breaking sentence context), viewport-first progressive batching, LRU cache, Mazegaki toggle, and lossless toggle-off restore.

---

## Benchmarks (v7)

### Across All 6 Evaluation Suites (1,391 Sentences)

| Benchmark | Exact Match | Char Accuracy | CPU Hybrid v7 (Batch) | GPU Turbo v7 (BF16) |
|---|---:|---:|---:|---:|
| **`gold_v1`** (89 core tests) | **100.00% (89/89)** | 100.00% | 13.5 ms/sent | — |
| **`gold_v2_hard`** (36 tricky homographs) | **100.00% (36/36)** | 100.00% | 21.3 ms/sent | 2.16 ms/sent |
| **`gold_v3_ultimate`** (50 hard edge cases) | **100.00% (50/50)** | 100.00% | 14.2 ms/sent | 1.33 ms/sent |
| **`gold_v4_web`** (100 unseen modern web) | **98.00% (98/100)** | 99.82% | 24.6 ms/sent | **1.97 ms/sent** |
| **`gold_v5_wild`** (100 unseen SNS/news/wild) | **96.00% (96/100)** | 99.80% | 26.7 ms/sent | **2.18 ms/sent** |
| **`aozora_twins_test`** (1,016 unseen Aozora books) | **99.51% (1,011/1,016)** | 99.99% | 12.7 ms/sent | **1.15 ms/sent** |
| **Grand Total** | **99.21% (1,380/1,391)** | — | **17/17 profiles** | **100% CPU parity** |

### Head-to-Head vs. Public Converters (1,191 Sentences: `v1`–`v3` + Unseen Aozora Twins)

| Converter | Full (Kanji + Kana) | Kana Only | Kanji Only | Record |
|---|---:|---:|---:|---|
| **古猶今 (v7 CPU Hybrid)** | **99.58%** (1,186/1,191) | **99.58%** | **100.00%** | Baseline |
| `kyujitai.js` + `seikanakun` | 77.83% | 90.43% | 86.31% | **Ours 259–0** |
| `uakms/mto` | 59.70% | 86.57% | 69.19% | **Ours 475–0** |
| `okikae/kkh` | 3.86% | 64.48% | 9.99% | **Ours 1,140–0** |

*(Style differences like small vs. large `っ/ゃ/ゅ/ょ`, repeat marks `ゝ/ゞ`, and IVS selectors are normalized so public tools are not penalized for formatting choices.)*

### Full-Novel Speed Benchmark — 夏目漱石『こころ』 (1,346 Paragraphs · 160,546 Chars)

| Engine | Total Time | Throughput | Peak VRAM | Parity |
|---|---:|---:|---:|---:|
| **CPU Hybrid v7** (Ryzen 5 7500F) | **46.37 s** | 3,462 chars/s | 0 MB | Baseline |
| **GPU Turbo v7** (RTX 5070 Ti BF16) | **10.80 s** | **14,863 chars/s** | 1,497 MB | **1,346 / 1,346 (100.00%)** |

---

## Repository Structure

```text
├── src/seiji_seikana/
│   ├── orthography/       # Symbolic lattice, kanji/kana tables, projections, reverse modernizer, mazegaki
│   ├── models/            # ModernBERT-ja span scorer (isolated candidates), hybrid CPU/GPU cascade, SQLite store
│   ├── eval/              # Metrics, round-trip verifier, telemetry
│   └── cli.py             # CLI entrypoints (`seiji-convert`, `seiji-eval`, `seiji-reverse`)
├── scripts/
│   ├── dashboard.py       # HTTP API & WebUI server (Playground, Leaderboard, GPU Turbo toggle)
│   ├── dashboard_ui.html  # Single-file responsive WebUI (LAN & mobile friendly)
│   ├── install_service.sh # Linux systemd --user auto-start installer
│   ├── train_span_scorer.py / export_onnx.py
│   ├── build_v6_glosses.py / build_v7_glosses.py / build_v6_data.py / mine_v7_hard_kd.py
│   └── eval_profiles.py
├── extension/             # Manifest V3 Chrome/Edge extension (paragraph stitching + popup + hanko icons)
├── data/benchmark/        # Hand-verified public benchmarks (`gold_v1` through `gold_v5_wild`)
├── tests/                 # Unit & integration test suite (126 tests)
└── docs/ARCHITECTURE.md   # System design & neuro-symbolic overview
```

> **Note on Weights & Dictionaries:** Trained ONNX/PyTorch checkpoints (>100 MB each) and locally built dictionary SQLite stores derived from copyrighted MDX dictionaries / Aozora EPUBs are excluded via `.gitignore`. All data-building, distillation, training, and ONNX export scripts are included in `scripts/`.

---

## Quickstart

### 1. Install & Run Tests

```bash
uv sync --extra dev --extra nlp
uv run pytest -q
node extension/test_stitching.mjs
```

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
