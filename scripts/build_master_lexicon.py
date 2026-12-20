#!/usr/bin/env python3
"""Build the unified Master Orthography Lexicon (SQLite + JSON) from local scholarly sources.

Fuses:
  1. 日本国語大辞典2 pre-extracted terms (`nikkoku2_okurigana_terms.tsv`):
     - 163k+ fully expanded modern_kana -> rekishi_kana mappings (canonical small yoon)
     - 21k+ modern_kanji_okuri -> historical_kanji_okuri mappings
  2. スーパー大辞林4 (`daijirin4_rekishi.jsonl`):
     - Cross-validation & additional un-elided historical kana mappings
  3. Google Mozc `variant_rule.txt` + 漢字源5 (`kanjigen5_variants.json`) + curated `kanji_tables.py`:
     - Complete 1-to-1 新字体 -> 正字 (旧字体 + 印刷標準字体) table
     - Complete 1-to-many merged shinjitai ambiguity sets
     - Complete many-to-1 reverse 正字 -> 新字 table

Outputs:
  data/processed/master_lexicon.sqlite
  data/processed/master_kanji_tables.json
"""

from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

from seiji_seikana.orthography.kanji_tables import (
    EXTRA_TRADITIONAL_VARIANTS_TO_SHIN,
    KAKIKAE_ENTRIES,
    SHIN_TO_SEI_AMBIGUOUS,
    SHIN_TO_SEI_UNAMBIGUOUS,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"

NIKKOKU_TSV = Path.home() / "Code" / "haitogai-deck" / "data" / "ref" / "nikkoku2_okurigana_terms.tsv"
MOZC_VARIANTS = Path.home() / "Code" / "mozc" / "src" / "data" / "single_kanji" / "variant_rule.txt"
KANJIGEN_JSON = PROC_DIR / "kanjigen5_variants.json"
DAIJIRIN_JSONL = PROC_DIR / "daijirin4_rekishi.jsonl"

_KEY_SPLIT_RE = re.compile(r"^([^【]+)(?:【([^】]+)】)?$")


def parse_mozc_variants(path: Path) -> dict[str, list[tuple[str, str]]]:
    """Parse Mozc variant_rule.txt into {section: [(target, original), ...]}."""
    sections: dict[str, list[tuple[str, str]]] = defaultdict(list)
    cur: str | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "\t" not in line:
            cur = line
            continue
        if cur:
            parts = line.split("\t")
            if len(parts) >= 2:
                sections[cur].append((parts[0].strip(), parts[1].strip()))
    return sections


def build_master_kanji_tables() -> dict:
    """Fuse curated tables + Mozc 旧字体/印刷標準字体 + Kanjigen5 into unified kanji maps."""
    shin_to_sei_1to1: dict[str, str] = dict(SHIN_TO_SEI_UNAMBIGUOUS)
    ambiguous: dict[str, list[str]] = {k: list(v) for k, v in SHIN_TO_SEI_AMBIGUOUS.items()}
    sei_to_shin: dict[str, str] = dict(EXTRA_TRADITIONAL_VARIANTS_TO_SHIN)

    # Track lexical 1-to-N keys that MUST NEVER be collapsed to 1-to-1
    protected_ambig = set(ambiguous.keys())
    # Classical/rare variants that are NOT standard Japanese 正字 in forward conversion
    # (kept in sei_to_shin reverse map only)
    skip_forward_variants = {"間", "線", "券", "煙", "研", "窓", "青", "飢", "藁", "叱"}

    # 1. Incorporate Google Mozc variant_rule.txt (旧字体 + 印刷標準字体)
    mozc_added = 0
    if MOZC_VARIANTS.exists():
        secs = parse_mozc_variants(MOZC_VARIANTS)
        # In Mozc: under 旧字体 and 印刷標準字体, format is <old/standard> \t <modern/simplified>
        for sec_name in ("旧字体", "印刷標準字体"):
            for trad, mod in secs.get(sec_name, []):
                if len(trad) != 1 or len(mod) != 1 or trad == mod:
                    continue
                # Ensure NFC-safe Unified CJK (skip CJK Compatibility Ideographs like 社/神 here;
                # those belong in KOUKI_IVS projection!)
                if unicodedata.normalize("NFC", trad) != trad:
                    continue
                if mod in protected_ambig:
                    if trad not in ambiguous[mod]:
                        ambiguous[mod].append(trad)
                    sei_to_shin.setdefault(trad, mod)
                    continue
                if mod in skip_forward_variants:
                    sei_to_shin.setdefault(trad, mod)
                    continue
                if mod not in shin_to_sei_1to1:
                    shin_to_sei_1to1[mod] = trad
                    mozc_added += 1
                sei_to_shin.setdefault(trad, mod)

    # 2. Incorporate Kanjigen5 explicit 旧字 (conservative: only single-char NFC-safe,
    #    preferring existing curated/Mozc entries on conflicts)
    kj_added = 0
    if KANJIGEN_JSON.exists():
        kj = json.loads(KANJIGEN_JSON.read_text(encoding="utf-8"))
        for mod, rels in kj.items():
            kyujis = [
                c
                for c in rels.get("旧字", [])
                if len(c) == 1 and c != mod and unicodedata.normalize("NFC", c) == c
            ]
            if not kyujis:
                continue
            if mod in protected_ambig:
                for c in kyujis:
                    if c not in ambiguous[mod]:
                        ambiguous[mod].append(c)
                    sei_to_shin.setdefault(c, mod)
            elif len(kyujis) == 1:
                trad = kyujis[0]
                if mod in skip_forward_variants:
                    sei_to_shin.setdefault(trad, mod)
                    continue
                if mod not in shin_to_sei_1to1:
                    shin_to_sei_1to1[mod] = trad
                    kj_added += 1
                sei_to_shin.setdefault(trad, mod)
            else:
                # Multiple 旧字 in kanjigen5 -> record in ambiguous if not already fixed 1-to-1
                if mod not in shin_to_sei_1to1:
                    ambiguous[mod] = kyujis
                for c in kyujis:
                    sei_to_shin.setdefault(c, mod)

    # Ensure every 1-to-1 and ambiguous entry is reflected in sei_to_shin
    for mod, trad in shin_to_sei_1to1.items():
        sei_to_shin[trad] = mod
    for mod, trads in ambiguous.items():
        for trad in trads:
            if trad != mod:
                sei_to_shin[trad] = mod

    # Remove any accidental identity
    shin_to_sei_1to1 = {k: v for k, v in shin_to_sei_1to1.items() if k != v}
    sei_to_shin = {k: v for k, v in sei_to_shin.items() if k != v}

    out = {
        "shin_to_sei_1to1": dict(sorted(shin_to_sei_1to1.items())),
        "shin_to_sei_ambiguous": dict(sorted(ambiguous.items())),
        "sei_to_shin": dict(sorted(sei_to_shin.items())),
        "kakikae": [
            {
                "modern": e.modern,
                "seiji": e.seiji,
                "tier": e.tier,
                "contextual": e.contextual,
                "note": e.note,
            }
            for e in KAKIKAE_ENTRIES
        ],
        "stats": {
            "shin_to_sei_1to1": len(shin_to_sei_1to1),
            "shin_to_sei_ambiguous": len(ambiguous),
            "sei_to_shin": len(sei_to_shin),
            "mozc_added": mozc_added,
            "kanjigen5_added": kj_added,
        },
    }
    out_path = PROC_DIR / "master_kanji_tables.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[kanji] 1to1={len(shin_to_sei_1to1)} (+{mozc_added} mozc, +{kj_added} kj5), "
          f"ambig={len(ambiguous)}, reverse={len(sei_to_shin)} -> {out_path}")
    return out


def build_lexicon_sqlite() -> None:
    t0 = time.time()
    db_path = PROC_DIR / "master_lexicon.sqlite"
    if db_path.exists():
        db_path.unlink()

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;

        -- Map modern kana reading -> historical kana candidates (with associated kanji headwords)
        CREATE TABLE kana_map (
            modern_kana TEXT NOT NULL,
            rekishi_kana TEXT NOT NULL,
            headwords TEXT NOT NULL,
            source TEXT NOT NULL,
            PRIMARY KEY (modern_kana, rekishi_kana, headwords)
        );

        -- Map modern kanji+okurigana surface -> historical kanji+okurigana surface
        CREATE TABLE surface_okuri (
            modern_surface TEXT NOT NULL,
            rekishi_surface TEXT NOT NULL,
            rekishi_reading TEXT NOT NULL,
            source TEXT NOT NULL,
            PRIMARY KEY (modern_surface, rekishi_surface)
        );

        CREATE INDEX idx_kana_modern ON kana_map(modern_kana);
        CREATE INDEX idx_kana_rekishi ON kana_map(rekishi_kana);
        CREATE INDEX idx_surf_modern ON surface_okuri(modern_surface);
        CREATE INDEX idx_surf_rekishi ON surface_okuri(rekishi_surface);
        """
    )

    # 1. Load nikkoku2_okurigana_terms.tsv
    #    Pass A: collect `old_kana` rows and `form`/`okuri` vs `old` rows per entry key
    kana_rows: list[tuple[str, str, str, str]] = []
    seen_kana: set[tuple[str, str, str]] = set()

    # Track modern forms & old forms per dictionary entry key to pair modern_surface -> rekishi_surface
    key_modern_okuri: dict[str, list[str]] = defaultdict(list)
    key_old_okuri: dict[str, list[tuple[str, str]]] = defaultdict(list)

    n_old_kana = 0
    n_old_surf = 0
    if NIKKOKU_TSV.exists():
        with NIKKOKU_TSV.open("r", encoding="utf-8") as f:
            header = next(f, None)
            assert header is not None
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                key, term, reading, kind = parts[0], parts[1], parts[2], parts[3]
                if kind == "old_kana":
                    m = _KEY_SPLIT_RE.match(key)
                    if not m:
                        continue
                    mod_kana = m.group(1).strip()
                    hws = m.group(2).strip() if m.group(2) else ""
                    rek = term.strip()
                    if mod_kana and rek and mod_kana != rek:
                        tup = (mod_kana, rek, hws)
                        if tup not in seen_kana:
                            seen_kana.add(tup)
                            kana_rows.append((mod_kana, rek, hws, "nikkoku2"))
                            n_old_kana += 1
                elif kind in ("okuri", "form"):
                    if term and any("\u3040" <= c <= "\u309F" for c in term) and any("\u4E00" <= c <= "\u9FFF" for c in term):
                        key_modern_okuri[key].append(term)
                elif kind == "old":
                    if term:
                        key_old_okuri[key].append((term, reading))

    # Pair modern_surface -> rekishi_surface within each nikkoku2 entry key when kanji skeletons match
    def kanji_skeleton(s: str) -> str:
        return "".join(c for c in s if "\u4E00" <= c <= "\u9FFF")

    surf_rows: list[tuple[str, str, str, str]] = []
    seen_surf: set[tuple[str, str]] = set()
    for key, olds in key_old_okuri.items():
        mods = key_modern_okuri.get(key, [])
        if not mods:
            continue
        mod_by_skel: dict[str, list[str]] = defaultdict(list)
        for ms in mods:
            sk = kanji_skeleton(ms)
            if sk:
                mod_by_skel[sk].append(ms)
        for old_s, old_r in olds:
            sk = kanji_skeleton(old_s)
            for ms in mod_by_skel.get(sk, []):
                if ms != old_s and (ms, old_s) not in seen_surf:
                    seen_surf.add((ms, old_s))
                    surf_rows.append((ms, old_s, old_r, "nikkoku2"))
                    n_old_surf += 1

    # 2. Add un-elided AND phonetically-verified em-dash-expanded entries from daijirin4_rekishi.jsonl
    _small_y = str.maketrans("ゃゅょぁぃぅぇぉっゎ", "やゆよあいうえおつわ")
    _hira_only = re.compile(r"^[ぁ-んー]+$")
    _a_to_o = str.maketrans("あかさたなはまやらわがざだばぱ", "おこそとのほもよろをごぞどぼぽ")
    _e_to_i = str.maketrans("えけせてねへめれげぜでべぺ", "いきしちにひみりぎじじびぴ")
    _ha_to_wa = str.maketrans("はひふへほ", "わいうえお")
    _i_fu_re = re.compile(r"([いきしちにひみりぎじびぴ])ふ")
    _a_uf_re = re.compile(r"([あかさたなはまやらわがざだばぱ])[うふ]")
    _e_uf_re = re.compile(r"([えけせてねへめれげぜでべぺ])[うふ]")

    def _pnorm(s: str, is_hist: bool, is_suffix: bool = False) -> str:
        s = s.translate(_small_y)
        if is_hist:
            s = s.replace("くわ", "か").replace("ぐわ", "が").replace("くゎ", "か").replace("ぐゎ", "が")
            s = s.replace("ゐ", "い").replace("ゑ", "え").replace("を", "お")
            s = s.replace("ぢ", "じ").replace("づ", "ず")
            s = _i_fu_re.sub(r"\1ゆう", s)
            s = _a_uf_re.sub(lambda m: m.group(1).translate(_a_to_o) + "う", s)
            s = _e_uf_re.sub(lambda m: m.group(1).translate(_e_to_i) + "よう", s)
            s = s.replace("おほ", "おお").replace("とほ", "とお").replace("こほ", "こお").replace("ほほ", "ほお")
            if is_suffix:
                s = s.translate(_ha_to_wa)
            elif len(s) > 1:
                s = s[0] + s[1:].translate(_ha_to_wa)
        else:
            s = s.replace("ぢ", "じ").replace("づ", "ず")
        return s

    def _expand_dash(mod_raw: str, rek_raw: str) -> tuple[str, str] | None:
        mod_c = mod_raw.replace("◦", "").replace("・", "")
        rek_c = rek_raw.replace("◦", "").replace("・", "")
        if not mod_c or not rek_c or not _hira_only.match(mod_c):
            return None
        if "—" not in rek_c:
            return (mod_c, rek_c) if mod_c != rek_c else None
        parts = rek_c.split("—")
        if len(parts) == 2:
            pre, suf = parts
            if pre and not suf:
                p_norm = _pnorm(pre, True, is_suffix=False)
                for k in range(max(1, len(pre) - 2), min(len(mod_c), len(pre) + 3)):
                    if _pnorm(mod_c[:k], False) == p_norm:
                        cand = pre + mod_c[k:]
                        return (mod_c, cand) if cand != mod_c else None
            elif suf and not pre:
                # Check both non-initial (suffix) and word-initial (e.g. —しほ) phonetic match
                s_norm_suf = _pnorm(suf, True, is_suffix=True)
                s_norm_ini = _pnorm(suf, True, is_suffix=False)
                for k in range(max(1, len(suf) - 2), min(len(mod_c), len(suf) + 3)):
                    tail_n = _pnorm(mod_c[len(mod_c) - k :], False)
                    if tail_n in (s_norm_suf, s_norm_ini):
                        cand = mod_c[: len(mod_c) - k] + suf
                        return (mod_c, cand) if cand != mod_c else None
        return None

    n_djr = 0
    if DAIJIRIN_JSONL.exists():
        with DAIJIRIN_JSONL.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                mod = row.get("modern_kana", "")
                rek = row.get("rekishi_kana", "")
                exp = _expand_dash(mod, rek)
                if exp is None:
                    continue
                mod_c, rek_c = exp
                hws = "・".join(row.get("hyokis", []))
                tup = (mod_c, rek_c, hws)
                if tup not in seen_kana:
                    seen_kana.add(tup)
                    kana_rows.append((mod_c, rek_c, hws, "daijirin4"))
                    n_djr += 1

    cur.executemany("INSERT OR IGNORE INTO kana_map VALUES (?, ?, ?, ?)", kana_rows)
    cur.executemany("INSERT OR IGNORE INTO surface_okuri VALUES (?, ?, ?, ?)", surf_rows)
    conn.commit()
    conn.close()

    dt = time.time() - t0
    print(
        f"[lexicon] Built {db_path} in {dt:.1f}s: "
        f"kana_map={len(kana_rows):,} (nikkoku2={n_old_kana:,}, daijirin4={n_djr:,}), "
        f"surface_okuri={len(surf_rows):,}"
    )


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    build_master_kanji_tables()
    build_lexicon_sqlite()


if __name__ == "__main__":
    main()
