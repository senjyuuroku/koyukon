#!/usr/bin/env python3
"""Index the local Aozora Bunko EPUB archive against the official extended catalog.

Identifies:
1. Every local EPUB mapped to its official `文字遣い種別` (旧字旧仮名 / 新字新仮名 / 新字旧仮名 / 旧字新仮名).
2. True parallel twin works (same author + normalized title present in BOTH 旧字旧仮名 and 新字新仮名).

Outputs:
  data/raw/aozora_catalog.csv
  data/processed/aozora_index.json
"""

from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

CATALOG_URL = "https://www.aozora.gr.jp/index_pages/list_person_all_extended_utf8.zip"
REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROC_DIR = REPO_ROOT / "data" / "processed"
EPUB_DIR = Path.home() / "MEGA" / "青空文庫"
AUDIT_JSON = Path.home() / "Code" / "aozora-epub" / "audit_result.json"


def download_catalog() -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RAW_DIR / "aozora_catalog.csv"
    if csv_path.exists() and csv_path.stat().st_size > 1_000_000:
        print(f"Using cached catalog: {csv_path}")
        return csv_path

    print(f"Downloading Aozora catalog from {CATALOG_URL} ...")
    req = urllib.request.Request(CATALOG_URL, headers={"User-Agent": "seiji-seikana/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        csv_names = [n for n in z.namelist() if n.endswith(".csv")]
        assert csv_names, f"No CSV inside catalog zip: {z.namelist()}"
        csv_bytes = z.read(csv_names[0])
    csv_path.write_bytes(csv_bytes)
    print(f"Saved {csv_path} ({len(csv_bytes):,} bytes)")
    return csv_path


def norm_key(s: str) -> str:
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"[\s　・\-―─‐「」『』（）()\[\]【】、。,.!！?？:：;；/／]+", "", s)
    return s.lower()


def parse_epub_filename(fn: str) -> tuple[str, str]:
    """Parse `[Author] Title.epub` -> (author, title)."""
    stem = fn[:-5] if fn.endswith(".epub") else fn
    m = re.match(r"^\[([^\]]+)\]\s*(.+)$", stem)
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return "", stem.strip()


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = download_catalog()

    # Load catalog rows indexed by work ID
    works: dict[str, dict[str, str]] = {}
    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            wid = row.get("作品ID", "").strip()
            if not wid:
                continue
            # Keep first occurrence (primary author)
            if wid not in works:
                author = (row.get("姓", "") + row.get("名", "")).strip()
                works[wid] = {
                    "wid": wid,
                    "title": row.get("作品名", "").strip(),
                    "subtitle": row.get("副題", "").strip(),
                    "author": author,
                    "ortho": row.get("文字遣い種別", "").strip(),
                    "ndc": row.get("分類番号", "").strip(),
                    "pub_date": row.get("公開日", "").strip(),
                    "source_book": row.get("底本名1", "").strip(),
                    "source_pub_year": row.get("底本初版発行年1", "").strip(),
                    "first_pub": row.get("初出", "").strip(),
                    "text_url": row.get("テキストファイルURL", "").strip(),
                    "copyright": row.get("作品著作権フラグ", "").strip(),
                }

    print(f"Catalog works loaded: {len(works):,}")
    print("Catalog orthography breakdown:", Counter(w["ortho"] for w in works.values()))

    # Index local EPUBs by normalized (author, title) and also check audit_result.json
    epubs = sorted(EPUB_DIR.glob("*.epub"))
    print(f"Local EPUBs found: {len(epubs):,}")

    # Build lookup from exact filename and normalized (author, title) -> list[epub_path]
    by_name: dict[str, Path] = {p.name: p for p in epubs}
    by_path: dict[str, Path] = {str(p): p for p in epubs}
    by_author_title: dict[tuple[str, str], list[Path]] = defaultdict(list)
    by_title: dict[str, list[Path]] = defaultdict(list)
    for p in epubs:
        auth, title = parse_epub_filename(p.name)
        by_author_title[(norm_key(auth), norm_key(title))].append(p)
        by_title[norm_key(title)].append(p)

    # Also inspect audit_result.json if it maps wid -> epub path
    wid_to_epub: dict[str, str] = {}
    if AUDIT_JSON.exists():
        ar = json.loads(AUDIT_JSON.read_text(encoding="utf-8"))
        matched = ar.get("matched_wids")
        if isinstance(matched, dict):
            for wid, val in matched.items():
                ep = None
                if isinstance(val, str):
                    ep = val
                elif isinstance(val, dict):
                    ep = val.get("epub") or val.get("path") or val.get("file")
                if ep:
                    ep_s = str(ep)
                    found = by_path.get(ep_s) or by_name.get(Path(ep_s).name)
                    if found:
                        wid_to_epub[str(wid)] = str(found)

    # Match catalog works to local EPUBs (normalize zero-padded wid e.g. '000099' -> '99')
    matched_records: list[dict[str, str]] = []
    for wid, w in works.items():
        wid_norm = str(int(wid)) if wid.isdigit() else wid
        epub_path = wid_to_epub.get(wid) or wid_to_epub.get(wid_norm)
        if not epub_path:
            na = norm_key(w["author"])
            nt = norm_key(w["title"])
            nt_sub = norm_key(w["title"] + w["subtitle"]) if w["subtitle"] else ""
            cands = by_author_title.get((na, nt)) or (by_author_title.get((na, nt_sub)) if nt_sub else None)
            if cands and len(cands) == 1:
                epub_path = str(cands[0])
        if epub_path:
            rec = dict(w)
            rec["epub_path"] = epub_path
            matched_records.append(rec)

    ortho_counts = Counter(r["ortho"] for r in matched_records)
    print(f"Matched catalog->local EPUBs: {len(matched_records):,}")
    print("Matched orthography breakdown:", ortho_counts)

    # Find true parallel twins: same (author, base_title) with BOTH 旧字旧仮名 and 新字新仮名!
    # Also check ALL catalog twins (even if one edition isn't matched by filename alone)
    from seiji_seikana.orthography.reverse import seiji_to_modern

    groups: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for r in matched_records:
        # Modernize title+author so 旧字 titles match 新字 titles (e.g. 羅生門, 學問のすゝめ vs 学問のすすめ)!
        mod_title = norm_key(seiji_to_modern(r["title"]))
        mod_author = norm_key(seiji_to_modern(r["author"]))
        groups[(mod_author, mod_title)].append(r)

    twins = []
    for (ma, mt), recs in groups.items():
        by_o = defaultdict(list)
        for r in recs:
            by_o[r["ortho"]].append(r)
        if by_o.get("旧字旧仮名") and by_o.get("新字新仮名"):
            twins.append(
                {
                    "author": recs[0]["author"],
                    "title": recs[0]["title"],
                    "kyuji": by_o["旧字旧仮名"],
                    "shinji": by_o["新字新仮名"],
                }
            )

    print(f"True parallel twin works (旧字旧仮名 + 新字新仮名 locally): {len(twins)}")
    for t in twins[:15]:
        print(f"  TWIN: [{t['author']}] {t['title']}")

    out_path = PROC_DIR / "aozora_index.json"
    out_path.write_text(
        json.dumps(
            {
                "total_catalog_works": len(works),
                "total_local_epubs": len(epubs),
                "matched_count": len(matched_records),
                "matched_ortho_counts": dict(ortho_counts),
                "twin_count": len(twins),
                "twins": twins,
                "works": matched_records,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
