"""Build v10 Candidate-Ranking & Gloss Store (`data/processed/candidate_store_v10.sqlite`)."""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

from rich.console import Console

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
SRC_DB = PROC_DIR / "candidate_store_v9.sqlite"
DST_DB = PROC_DIR / "candidate_store_v10.sqlite"
MASTER_LEX = PROC_DIR / "master_lexicon.sqlite"
TRAIN_JSONL = PROC_DIR / "span_train_v10.jsonl"

NATURAL_STREAMS: frozenset[str] = frozenset(
    {
        "aozora_corpus",
        "aozora_masked",
        "aozora_unfiltered_v8",
        "aozora_unfiltered_v10",
        "imperial_diet_v9",
        "imperial_diet_v10",
        "wikisource_non_aozora_v9",
        "shinji_kyukana",
        "kyuji_shinkana",
        "modern_epub_masked",
        "nipponica_2022",
        "britannica",
        "masked_dual_nat",
    }
)

_IRASSHA_RE = re.compile(r"いら(?:[っつ]し|しっ|[っつ]せ)")
_MAWA_MAP: dict[str, str] = {
    "まわり": "まはり",
    "まわし": "まはし",
    "まわっ": "まはっ",
    "まわる": "まはる",
    "まわす": "まはす",
}

CURATED_V10_GLOSSES: dict[tuple[str, str], str] = {
    ("そう", "そう"): "総・層・双・僧：すべて（総点検・総復習・総選挙・総動員）・重なり（二層構造）・僧侶",
    ("そう", "さう"): "然う・艘・そう：そのように（そう答えた）・船を数える助数詞（一艘・二艘）",
    ("おじ", "をぢ"): "叔父・伯父・小父：父母の兄弟・叔母の夫・おじさん（年老いた祖父ではない）",
    ("おじ", "おぢ"): "祖父・翁・老翁：父母の父・年老いた白髪のおじいさん・祖母の夫",
    ("くらい", "くらゐ"): "位・くらい（程度・おおよそ）：〜するくらい・一時間くらい・地位や等級",
    ("くらい", "くらい"): "暗い（形容詞）：光が少なくて暗い・部屋や夜道が暗い・気分が暗い",
}


def damped_count(raw_c: int, power: float = 0.4, scale: float = 5.0) -> int:
    if raw_c <= 0:
        return 0
    return max(1, round((raw_c**power) * scale))


def clean_label_form(modern: str, source: str, gold_form: str) -> str:
    if source == "いら" and gold_form == "ゐら" and _IRASSHA_RE.search(modern):
        return "いら"
    if source in _MAWA_MAP and gold_form == source:
        return _MAWA_MAP[source]
    return gold_form


def main() -> None:
    t0 = time.time()
    counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    sakai_seen: Counter[str] = Counter()
    n_rows = n_spans = 0
    with TRAIN_JSONL.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("stream", "") not in NATURAL_STREAMS:
                continue
            prof = r.get("profile", {})
            if prof.get("jion", "on") != "on" or prof.get("kakikae", "standard") != "standard":
                continue
            n_rows += 1
            modern = r.get("modern", "")
            for lb in r.get("labels", []):
                src = lb["source"]
                gf = clean_label_form(modern, src, lb["gold_form"])
                if src in ("さかい", "すかい") and gf == src:
                    if sakai_seen[src] >= 15:
                        continue
                    sakai_seen[src] += 1
                counts[src][gf] += 1
                n_spans += 1
    console.print(
        f"Counted [bold]{n_spans:,}[/bold] natural v10 spans across [bold]{n_rows:,}[/bold] rows "
        f"({len(counts):,} unique sources)"
    )

    tmp_db = DST_DB.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()
    shutil.copy2(SRC_DB, tmp_db)

    lex_hw: dict[tuple[str, str], tuple[str, int]] = {}
    if MASTER_LEX.exists():
        lcon = sqlite3.connect(str(MASTER_LEX))
        for mk, rk, hw in lcon.execute("SELECT modern_kana, rekishi_kana, headwords FROM kana_map"):
            prev = lex_hw.get((mk, rk))
            if prev is None:
                lex_hw[(mk, rk)] = (hw, 1)
            else:
                merged_hw = prev[0] if not hw or hw in prev[0] else (f"{prev[0]}・{hw}" if prev[0] else hw)
                lex_hw[(mk, rk)] = (merged_hw[:60], prev[1] + 1)
        lcon.close()

    conn = sqlite3.connect(str(tmp_db))
    try:
        existing: set[tuple[str, str]] = set()
        by_src: defaultdict[str, list[tuple[str, int, int]]] = defaultdict(list)
        for src, form, n_gold, n_lex in conn.execute("SELECT source, form, n_gold, n_lex FROM cand"):
            existing.add((src, form))
            by_src[src].append((form, int(n_gold), int(n_lex)))

        inserts: list[tuple[str, str, int, int, int, str, str]] = []
        for src, fcounts in counts.items():
            for form, cnt in fcounts.items():
                if (src, form) not in existing:
                    hw, n_lex = lex_hw.get((src, form), ("", 0))
                    gloss = f"{hw}（{form}）" if hw else f"{src}（{form}）"
                    inserts.append((src, form, cnt, n_lex, 0, "", gloss))
                    existing.add((src, form))
                    by_src[src].append((form, cnt, n_lex))
        if inserts:
            conn.executemany(
                "INSERT OR IGNORE INTO cand (source, form, n_gold, n_lex, jion, kakikae_tier, gloss) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                inserts,
            )

        updates: list[tuple[int, str, str]] = []
        for src, rows in by_src.items():
            src_train = counts.get(src)
            is_gt6 = len(rows) > 6
            if not src_train and not is_gt6:
                continue
            for form, orig_ng, _ in rows:
                t_cnt = src_train.get(form, 0) if src_train else 0
                raw_c = t_cnt if src == "おじ" and t_cnt > 0 else max(orig_ng, t_cnt)
                new_ng = damped_count(raw_c) if is_gt6 else raw_c
                if new_ng != orig_ng:
                    updates.append((new_ng, src, form))
        conn.executemany("UPDATE cand SET n_gold = ? WHERE source = ? AND form = ?", updates)

        n_gu = n_gi = 0
        for (src, form), gloss in CURATED_V10_GLOSSES.items():
            cur = conn.execute(
                "UPDATE cand SET gloss = ? WHERE source = ? AND form = ?", (gloss, src, form)
            )
            if cur.rowcount > 0:
                n_gu += 1
            else:
                t_cnt = counts.get(src, {}).get(form, 0)
                conn.execute(
                    "INSERT INTO cand (source, form, n_gold, n_lex, jion, kakikae_tier, gloss) "
                    "VALUES (?, ?, ?, 1, 0, '', ?)",
                    (src, form, t_cnt, gloss),
                )
                n_gi += 1

        conn.commit()
    finally:
        conn.close()

    tmp_db.replace(DST_DB)
    console.print(
        f"[bold green]Built {DST_DB} in {time.time() - t0:.1f}s![/bold green]\n"
        f"  Inserted: {len(inserts):,} | Updated priors: {len(updates):,} | "
        f"Curated glosses: {n_gu} updated, {n_gi} inserted"
    )


if __name__ == "__main__":
    main()
