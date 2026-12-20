#!/usr/bin/env python3
"""Build v7 Candidate-Ranking & Gloss Store (`data/processed/candidate_store_v7.sqlite`).

Strictly copies `data/processed/candidate_store_v6.sqlite` -> `candidate_store_v7.sqlite`
(never mutating `candidate_store_v6.sqlite` or `candidate_store.sqlite`).

Upgrades over v6:
  1. Systematic `max_cands=6` truncation fix across the entire store using strictly
     natural standard-profile training frequencies from `span_train_v6_clean.jsonl`
     (ZERO dev/test leakage!).
     - Applies label-noise hygiene during counting (`いら -> ゐら` before `っし/つし/しっ/つせ`,
       `まわ* -> まは*`, capping single-essay `さかい`/`すかい` identity <= 15).
     - For multi-way homophone hubs with >6 candidates, applies monotone sublinear damping
       `round((c ** 0.4) * 5)` so all top-6 empirically attested forms stay above
       `CandidateStore`'s `log_p >= -3.0` (`p >= 0.0498`) floor instead of tying with
       zero-count obscure dictionary forms.
  2. Applies all 15 targeted v7 gloss fixes (removing cross-contaminated definitions,
     adding missing headwords, fixing bizarre stubs, and inserting missing `(さかい, さかい)`).
  3. Prints verification tables for all 9 dev-audit truncation victims and all 15 glosses.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path

from rich.console import Console

from seiji_seikana.models.candidates import CandidateStore
from seiji_seikana.orthography.profile import PROFILE_STANDARD
from seiji_seikana.orthography.symbolic import build_lattice

console = Console()

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
SRC_DB = PROC_DIR / "candidate_store_v6.sqlite"
DST_DB = PROC_DIR / "candidate_store_v7.sqlite"
TRAIN_JSONL = PROC_DIR / "span_train_v6_clean.jsonl"

# Strictly natural corpora (exclude synthetic balanced contrast streams & non-standard profiles)
NATURAL_STREAMS: frozenset[str] = frozenset(
    {
        "aozora_corpus",
        "aozora_masked",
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

# All 15 targeted v7 gloss fixes from the v6.1 audit
CURATED_V7_GLOSSES: dict[tuple[str, str], str] = {
    ("あい", "あひ"): "間・合い・相：二つの間・季節の変わり目・合間",
    ("あい", "あい"): "愛・哀：いつくしむ心・かなしみ",
    ("こうしょう", "かうせふ"): "交渉：話し合って折り合いをつける",
    ("こうしょう", "かうしゃう"): "高尚：気品が高く上品なこと",
    ("こうしょう", "かうしょう"): "考証：文献や資料で古い事物を調べる",
    ("よう", "やう"): "様・洋：様子・西洋風・ようだ",
    ("かいてん", "かいてん"): "開店・開展：店を開く・ひろがり展開する",
    ("かんしょう", "かんしゃう"): "鑑賞・感傷：芸術作品を味わう・センチメンタル",
    ("じゃ", "ぢゃ"): "じゃ：断定の助動詞・〜ではないか",
    ("ずる", "ずる"): "〜ずる：サ変動詞の終止・連体（安ずる・論ずる）",
    ("じっと", "ぢっと"): "じっと：動かず静かに見つめる・我慢する",
    ("とう", "たふ"): "塔：高くそびえる建物・仏塔・蒸留塔",
    ("さかい", "さかい"): "さかい：関西の接続助詞（〜だから）",
    ("かん", "かん"): "間・漢・勘：あいだ・中国・直感・感",
    ("しょうかい", "しゃうくわい"): "商会：商業を営む会社・取引先の商会",
}

# Sentences to verify real lattice rankings for all 9 dev-audit truncation victims
_VERIFY_VICTIMS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("こうしょう", "粘り強いこうしょうの末に合意に達した。", ("かうせふ", "こうせう")),
    ("そうこう", "そうこうするうちに日が暮れた。", ("さうかふ",)),
    ("こうきゅう", "こうきゅうな品物を選ぶ。", ("こうきゅう",)),
    ("ほうしょう", "ほうしょうを与える。", ("はふしゃう",)),
    ("ほうじょう", "ほうじょうの海を見る。", ("ほうぜう",)),
    ("かんきょう", "かんきょうを守る。", ("かんきょう",)),
    ("こうじょう", "こうじょうで働く。", ("かふじゃう",)),
    ("しょうよう", "しょうようとした態度。", ("せうえふ", "しゃうよう", "しょうよう", "せうえう")),
    ("こうほう", "こうほうに控える。", ("かうはふ", "くわうほう", "こうほう")),
)


def clean_label_form(modern: str, source: str, gold_form: str) -> str:
    """Apply surgical shinji_kyukana label-noise corrections before counting."""
    if source == "いら" and gold_form == "ゐら" and _IRASSHA_RE.search(modern):
        return "いら"
    if source in _MAWA_MAP and gold_form == source:
        return _MAWA_MAP[source]
    return gold_form


def collect_natural_train_counts(train_path: Path) -> defaultdict[str, Counter[str]]:
    """Aggregate natural standard-profile (source, gold_form) frequencies from train only."""
    counts: defaultdict[str, Counter[str]] = defaultdict(Counter)
    sakai_sukai_seen: Counter[str] = Counter()
    n_rows_used = 0
    n_spans_counted = 0

    with train_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("stream", "") not in NATURAL_STREAMS:
                continue
            prof = r.get("profile", {})
            if prof.get("jion", "on") != "on" or prof.get("kakikae", "standard") != "standard":
                continue
            n_rows_used += 1
            modern = r.get("modern", "")
            for lb in r.get("labels", []):
                src = lb["source"]
                gf = clean_label_form(modern, src, lb["gold_form"])
                # Cap single-essay Kansai dialect noise
                if src in ("さかい", "すかい") and gf == src:
                    if sakai_sukai_seen[src] >= 15:
                        continue
                    sakai_sukai_seen[src] += 1
                counts[src][gf] += 1
                n_spans_counted += 1

    console.print(
        f"Counted [bold]{n_spans_counted:,}[/bold] natural standard-profile train spans "
        f"across [bold]{n_rows_used:,}[/bold] rows ({len(counts):,} unique sources)"
    )
    return counts


def damped_count(raw_c: int, power: float = 0.4, scale: float = 5.0) -> int:
    """Monotone sublinear damping for >6-candidate hubs so top-6 attested forms stay > exp(-3.0)."""
    if raw_c <= 0:
        return 0
    return max(1, round((raw_c**power) * scale))


def build_v7_store(
    src_db: Path = SRC_DB,
    dst_db: Path = DST_DB,
    train_path: Path = TRAIN_JSONL,
    gt6_power: float = 0.4,
    gt6_scale: float = 5.0,
) -> None:
    t0 = time.time()
    if src_db.resolve() == dst_db.resolve():
        raise ValueError("Refusing to overwrite source store in-place!")
    if not src_db.exists():
        raise FileNotFoundError(f"Source store not found: {src_db}")
    if not train_path.exists():
        raise FileNotFoundError(f"Train JSONL not found: {train_path}")

    train_counts = collect_natural_train_counts(train_path)

    tmp_db = dst_db.with_suffix(".sqlite.tmp")
    if tmp_db.exists():
        tmp_db.unlink()
    shutil.copy2(src_db, tmp_db)

    conn = sqlite3.connect(str(tmp_db))
    try:
        # Group all existing store rows by source
        by_src: defaultdict[str, list[tuple[str, int, int]]] = defaultdict(list)
        for src, form, n_gold, n_lex in conn.execute(
            "SELECT source, form, n_gold, n_lex FROM cand"
        ):
            by_src[src].append((form, int(n_gold), int(n_lex)))

        updates: list[tuple[int, str, str]] = []
        n_gt6_sources = 0
        n_boosted_rows = 0

        for src, rows in by_src.items():
            src_train = train_counts.get(src)
            is_gt6 = len(rows) > 6
            if is_gt6:
                n_gt6_sources += 1
            if not src_train and not is_gt6:
                continue

            for form, orig_ng, _ in rows:
                t_cnt = src_train.get(form, 0) if src_train else 0
                raw_c = max(orig_ng, t_cnt)
                new_ng = damped_count(raw_c, gt6_power, gt6_scale) if is_gt6 else raw_c
                if new_ng != orig_ng:
                    updates.append((new_ng, src, form))
                    if new_ng > orig_ng:
                        n_boosted_rows += 1

        conn.executemany(
            "UPDATE cand SET n_gold = ? WHERE source = ? AND form = ?",
            updates,
        )

        # Apply all 15 curated v7 gloss fixes (inserting missing rows like (さかい, さかい))
        n_gloss_updated = 0
        n_gloss_inserted = 0
        for (src, form), gloss in CURATED_V7_GLOSSES.items():
            cur = conn.execute(
                "UPDATE cand SET gloss = ? WHERE source = ? AND form = ?",
                (gloss, src, form),
            )
            if cur.rowcount > 0:
                n_gloss_updated += 1
            else:
                t_cnt = train_counts.get(src, {}).get(form, 0)
                conn.execute(
                    "INSERT INTO cand (source, form, n_gold, n_lex, jion, kakikae_tier, gloss) "
                    "VALUES (?, ?, ?, 1, 0, '', ?)",
                    (src, form, t_cnt, gloss),
                )
                n_gloss_inserted += 1

        conn.commit()
    finally:
        conn.close()

    tmp_db.replace(dst_db)
    console.print(
        f"[bold green]Built {dst_db} in {time.time() - t0:.1f}s![/bold green]\n"
        f"  >6-cand hubs damped: {n_gt6_sources:,} | n_gold rows updated: {len(updates):,} "
        f"(boosted: {n_boosted_rows:,})\n"
        f"  Curated v7 glosses: {n_gloss_updated} updated, {n_gloss_inserted} inserted"
    )


def verify_v7_store(dst_db: Path = DST_DB) -> None:
    """Verify top-6 rankings on all 9 truncation victims & inspect all 15 curated glosses."""
    store = CandidateStore(dst_db)
    try:
        console.print("\n[bold cyan]=== Top-6 Ranking Verification (9 Dev-Audit Victims) ===[/bold cyan]")
        for src, sent, targets in _VERIFY_VICTIMS:
            spans = [sp for sp in build_lattice(sent, PROFILE_STANDARD) if sp.source == src]
            if not spans:
                console.print(f"[red]MISS: could not isolate span for {src}[/red]")
                continue
            sp = spans[0]
            cands = store.candidates(sp, PROFILE_STANDARD)[:-1]
            ranked = sorted(cands, key=lambda c: (not c.allowed, -c.log_prior))
            rank_map = {c.form: idx + 1 for idx, c in enumerate(ranked)}
            top6_str = ", ".join(f"#{i + 1}:{c.form}({c.log_prior:.2f})" for i, c in enumerate(ranked[:6]))
            t_str = ", ".join(f"{t}=#{rank_map.get(t, -1)}" for t in targets)
            console.print(f"  [bold]{src:6s}[/bold] ({len(ranked):2d} cands) | targets: [{t_str}]")
            console.print(f"          top6: {top6_str}")

        console.print("\n[bold cyan]=== Curated v7 Gloss Verification (15 Targets) ===[/bold cyan]")
        conn = sqlite3.connect(f"file:{dst_db}?mode=ro", uri=True)
        try:
            for (src, form), expected in CURATED_V7_GLOSSES.items():
                row = conn.execute(
                    "SELECT n_gold, n_lex, gloss FROM cand WHERE source = ? AND form = ?",
                    (src, form),
                ).fetchone()
                ok = row is not None and row[2] == expected
                status = "[green]OK[/green]" if ok else "[red]MISMATCH[/red]"
                got = row[2] if row else "<MISSING>"
                ng = row[0] if row else -1
                console.print(f"  {status} ({src}, {form}) [n_gold={ng}]: {got}")
                if not ok:
                    raise AssertionError(f"Gloss mismatch for ({src}, {form}): {got!r} != {expected!r}")
        finally:
            conn.close()
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build candidate_store_v7.sqlite")
    parser.add_argument("--src", type=Path, default=SRC_DB)
    parser.add_argument("--dst", type=Path, default=DST_DB)
    parser.add_argument("--train", type=Path, default=TRAIN_JSONL)
    parser.add_argument("--gt6-power", type=float, default=0.4)
    parser.add_argument("--gt6-scale", type=float, default=5.0)
    args = parser.parse_args()

    build_v7_store(
        src_db=args.src,
        dst_db=args.dst,
        train_path=args.train,
        gt6_power=args.gt6_power,
        gt6_scale=args.gt6_scale,
    )
    verify_v7_store(args.dst)


if __name__ == "__main__":
    main()
