#!/usr/bin/env python3
"""Extract authoritative historical-kana, seiji-kanji, and kakikae lexicons from local MDX dicts.

Sources (read-only):
  - スーパー大辞林［第四版］(daijirin4): ~260k entries with explicit `<span data-name="歴史仮名">`
    and `▼` non-Joyo / 書きかえ表記 markers.
  - 広辞苑［第七版］(kojien7): ~250k entries with `<sub>歴史仮名</sub>` and multi-orthography headwords.
  - 漢字源［改訂第五版］(kanjigen5): explicit `<bb>X</bb>旧字` and `<bb>X</bb>異体字` mappings.

Outputs:
  data/processed/daijirin4_rekishi.jsonl
  data/processed/kojien7_rekishi.jsonl
  data/processed/kanjigen5_variants.json
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from lxml import html as lxml_html
from readmdict import MDX

REPO_ROOT = Path(__file__).resolve().parents[1]
PROC_DIR = REPO_ROOT / "data" / "processed"
COLL = Path.home() / "Documents" / "Epistularum's Tidy MDX Collection [Version 2.0]"

DAIJIRIN_DIR = COLL / "01　国語" / "（三省堂）スーパー大辞林［第四版］"
KOJIEN_DIR = COLL / "01　国語" / "（岩波）広辞苑［第七版］"
KANJIGEN_DIR = COLL / "02　漢和" / "（学研）漢字源（改訂第五版）"

KATA_TO_HIRA = str.maketrans(
    "ァアィイゥウェエォオカガキギクグケゲコゴサザシジスズセゼソゾタダチヂッツヅテデトド"
    "ナニヌネノハバパヒビピフブプヘベペホボポマミムメモャヤュユョヨラリルレロヮワヰヱヲンヴヵヶ",
    "ぁあぃいぅうぇえぉおかがきぎくぐけげこごさざしじすずせぜそぞただちぢっつづてでとど"
    "なにぬねのはばぱひびぴふぶぷへべぺほぼぽまみむめもゃやゅゆょよらりるれろゎわゐゑをんゔゕゖ",
)


def find_mdx(folder: Path) -> Path:
    files = sorted(folder.glob("*.mdx"))
    assert len(files) == 1, f"Expected 1 mdx in {folder}, found {files}"
    return files[0]


def clean_kana(s: str) -> str:
    s = s.translate(KATA_TO_HIRA)
    return re.sub(r"[・‐\-‐\s\u00a0　（）()［］\[\]〔〕]", "", s)


def extract_daijirin4() -> dict[str, int]:
    t0 = time.time()
    mdx = MDX(str(find_mdx(DAIJIRIN_DIR)))
    out_path = PROC_DIR / "daijirin4_rekishi.jsonl"
    seen_ids: set[str] = set()
    n_total = 0
    n_rekishi = 0
    n_multi_ortho = 0

    with out_path.open("w", encoding="utf-8") as fout:
        for k, v in mdx.items():
            val = v.decode("utf-8", errors="ignore").strip()
            if val.startswith("@@@LINK="):
                continue
            if 'data-name="見出部"' not in val:
                continue
            n_total += 1
            try:
                doc = lxml_html.fromstring(val)
            except Exception:
                continue

            item_el = doc.xpath('.//span[@data-name="項目"]')
            item_id = item_el[0].get("id", "") if item_el else ""
            if item_id and item_id in seen_ids:
                continue
            if item_id:
                seen_ids.add(item_id)

            midashi_nodes = doc.xpath('.//span[@data-name="見出部"]')
            if not midashi_nodes:
                continue
            m = midashi_nodes[0]

            kana_nodes = m.xpath('.//span[@data-name="見出仮名"]')
            if not kana_nodes:
                continue
            modern_kana_raw = "".join(kana_nodes[0].itertext()).strip()
            modern_kana = clean_kana(modern_kana_raw)
            if not modern_kana:
                continue

            rek_nodes = m.xpath('.//span[@data-name="歴史仮名"]')
            rekishi_kana = clean_kana("".join(rek_nodes[0].itertext())) if rek_nodes else ""

            # Extract 標準表記 entries (strip <rt>▽</rt> / <rt>▼</rt> markers cleanly, record if ▼ present)
            hyokis: list[str] = []
            has_hyogai_marker = False
            for hnode in m.xpath('.//span[@data-name="標準表記"]'):
                # Remove <rt> text while noting ▼
                parts: list[str] = []
                for el in hnode.iter():
                    if el.tag == "rt":
                        if "▼" in (el.text or ""):
                            has_hyogai_marker = True
                        if el.tail:
                            parts.append(el.tail)
                        continue
                    if el.text:
                        parts.append(el.text)
                    if el is not hnode and el.tail:
                        parts.append(el.tail)
                hyoki = re.sub(r"[〈〉《》・\s\u00a0]", "", "".join(parts)).strip()
                if hyoki and hyoki not in hyokis:
                    hyokis.append(hyoki)

            if rekishi_kana or len(hyokis) >= 2:
                if rekishi_kana:
                    n_rekishi += 1
                if len(hyokis) >= 2:
                    n_multi_ortho += 1
                fout.write(
                    json.dumps(
                        {
                            "id": item_id,
                            "modern_kana_raw": modern_kana_raw,
                            "modern_kana": modern_kana,
                            "rekishi_kana": rekishi_kana,
                            "hyokis": hyokis,
                            "has_hyogai": has_hyogai_marker,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )

    dt = time.time() - t0
    print(f"[daijirin4] {n_total:,} entries in {dt:.1f}s -> {n_rekishi:,} rekishi_kana, {n_multi_ortho:,} multi_ortho")
    return {"total": n_total, "rekishi": n_rekishi, "multi_ortho": n_multi_ortho}


def extract_kanjigen5() -> dict[str, int]:
    t0 = time.time()
    mdx = MDX(str(find_mdx(KANJIGEN_DIR)))
    out_path = PROC_DIR / "kanjigen5_variants.json"

    records: dict[str, dict[str, list[str]]] = {}
    re_head = re.compile(r"<bbb>(.)</bbb>")
    re_rel = re.compile(r"<bb>(.)</bb>(旧字|異体字|俗字|本字|正字|古字|略字|新字)")

    for k, v in mdx.items():
        val = v.decode("utf-8", errors="ignore").strip()
        if val.startswith("@@@LINK="):
            continue
        m_head = re_head.search(val)
        if not m_head:
            continue
        ch = m_head.group(1)
        rels: dict[str, list[str]] = {}
        for m in re_rel.finditer(val):
            vch, rtype = m.group(1), m.group(2)
            if vch == ch:
                continue
            lst = rels.setdefault(rtype, [])
            if vch not in lst:
                lst.append(vch)
        if rels:
            records[ch] = rels

    out_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    n_kyuji = sum(1 for r in records.values() if "旧字" in r)
    dt = time.time() - t0
    print(f"[kanjigen5] {len(records):,} kanji with variants ({n_kyuji:,} with 旧字) in {dt:.1f}s -> {out_path}")
    return {"total_with_variants": len(records), "with_kyuji": n_kyuji}


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    extract_kanjigen5()
    extract_daijirin4()


if __name__ == "__main__":
    main()
