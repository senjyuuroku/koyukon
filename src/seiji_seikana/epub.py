"""Structure-preserving EPUB -> 正字・正仮名 converter.

Preserves EPUB packaging (`mimetype` stored first uncompressed), CSS, images,
fonts, `<ruby>` furigana (`<rt>`/`<rp>`), inline tags (`<a>`, `<span>`, `<em>`),
and vertical writing layouts while converting all prose in full paragraph context
via `HybridSeijiConverter.convert_segmented_batch`.
"""

from __future__ import annotations

import io
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lxml import etree

from seiji_seikana.orthography.profile import PROFILE_STANDARD, OrthographyProfile

_SKIP_TAGS = frozenset({"rt", "rp", "script", "style", "code", "pre", "svg", "math", "head"})
_BLOCK_TAGS = frozenset(
    {
        "address",
        "article",
        "aside",
        "blockquote",
        "body",
        "br",
        "caption",
        "dd",
        "div",
        "dl",
        "dt",
        "figcaption",
        "figure",
        "footer",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "header",
        "hr",
        "li",
        "main",
        "nav",
        "ol",
        "p",
        "section",
        "table",
        "tbody",
        "td",
        "tfoot",
        "th",
        "thead",
        "tr",
        "ul",
    }
)


def _local_name(tag: Any) -> str:
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1].lower()
    return tag.lower()


@dataclass
class _Slot:
    elem: Any
    attr: str  # "text" or "tail"
    text: str


@dataclass
class EpubConversionResult:
    epub_bytes: bytes
    n_documents: int
    n_paragraphs: int
    n_chars: int
    latency_ms: float


def _collect_xhtml_groups(root: Any) -> list[list[_Slot]]:
    """Collect paragraph-level stitched text slots from an XHTML tree, skipping <rt>/<rp>/<code>."""
    groups: list[list[_Slot]] = []
    cur: list[_Slot] = []

    def flush() -> None:
        nonlocal cur
        if cur and any(s.text.strip() for s in cur):
            groups.append(cur)
        cur = []

    def walk(node: Any) -> None:
        lname = _local_name(node.tag)
        if lname in _SKIP_TAGS:
            return
        is_block = lname in _BLOCK_TAGS
        if is_block:
            flush()
        if node.text:
            cur.append(_Slot(node, "text", node.text))
        for child in node:
            walk(child)
            if child.tail:
                cur.append(_Slot(child, "tail", child.tail))
        if is_block:
            flush()

    # Start from <body> if present, else walk root
    body = None
    for el in root.iter():
        if _local_name(el.tag) == "body":
            body = el
            break
    walk(body if body is not None else root)
    flush()
    return groups


def _convert_text_groups(
    groups: list[list[_Slot]],
    converter: Any,
    profile: OrthographyProfile,
    batch_size: int = 128,
) -> int:
    """Convert stitched text groups in batches and write converted strings back in place."""
    if not groups:
        return 0
    total_chars = 0
    for start in range(0, len(groups), batch_size):
        chunk = groups[start : start + batch_size]
        seg_lists = [[slot.text for slot in grp] for grp in chunk]
        total_chars += sum(len(s) for segs in seg_lists for s in segs)

        if hasattr(converter, "convert_segmented_batch"):
            converted = converter.convert_segmented_batch(seg_lists, profile)
        elif hasattr(converter, "convert_segmented"):
            converted = [converter.convert_segmented(segs, profile) for segs in seg_lists]
        else:
            converted = [
                [
                    converter.convert_text(s, profile).output if s.strip() else s
                    for s in segs
                ]
                for segs in seg_lists
            ]

        for grp, out_segs in zip(chunk, converted, strict=True):
            for slot, new_txt in zip(grp, out_segs, strict=True):
                setattr(slot.elem, slot.attr, new_txt)
    return total_chars


def _convert_xml_text_elements(
    root: Any,
    tag_names: set[str],
    converter: Any,
    profile: OrthographyProfile,
) -> int:
    """Convert plain-text metadata/TOC elements (e.g. OPF <dc:title>, NCX <text>)."""
    slots: list[_Slot] = []
    for el in root.iter():
        if _local_name(el.tag) in tag_names and el.text and el.text.strip():
            slots.append(_Slot(el, "text", el.text))
    if not slots:
        return 0
    return _convert_text_groups([[s] for s in slots], converter, profile)


def convert_epub_bytes(
    raw_bytes: bytes,
    converter: Any,
    profile: OrthographyProfile = PROFILE_STANDARD,
    *,
    batch_size: int = 128,
) -> EpubConversionResult:
    """Convert an EPUB byte stream to 正字・正仮名, returning a valid EPUB byte stream."""
    t0 = time.perf_counter()
    try:
        zin = zipfile.ZipFile(io.BytesIO(raw_bytes), "r")
    except zipfile.BadZipFile as e:
        raise ValueError("Invalid EPUB archive") from e

    out_buf = io.BytesIO()
    n_docs = 0
    n_paras = 0
    n_chars = 0
    xml_parser = etree.XMLParser(recover=True, remove_blank_text=False, resolve_entities=False)

    with zin, zipfile.ZipFile(out_buf, "w") as zout:
        infos = zin.infolist()

        # EPUB spec requires `mimetype` as the very first entry, stored uncompressed
        mimetype_info = next((inf for inf in infos if inf.filename == "mimetype"), None)
        if mimetype_info is not None:
            zout.writestr("mimetype", zin.read(mimetype_info), compress_type=zipfile.ZIP_STORED)

        for info in infos:
            name = info.filename
            if name == "mimetype":
                continue
            if info.is_dir():
                continue

            data = zin.read(info)
            low = name.lower()

            if not low.startswith("meta-inf/") and low.endswith((".xhtml", ".html", ".htm")):
                try:
                    root = etree.fromstring(data, parser=xml_parser)
                except etree.XMLSyntaxError:
                    zout.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)
                    continue
                groups = _collect_xhtml_groups(root)
                if groups:
                    n_docs += 1
                    n_paras += len(groups)
                    n_chars += _convert_text_groups(groups, converter, profile, batch_size=batch_size)
                has_decl = data.lstrip().startswith(b"<?xml")
                converted_bytes = etree.tostring(
                    root,
                    encoding="utf-8",
                    xml_declaration=has_decl,
                    method="xml",
                )
                zout.writestr(name, converted_bytes, compress_type=zipfile.ZIP_DEFLATED)

            elif low.endswith(".ncx"):
                try:
                    root = etree.fromstring(data, parser=xml_parser)
                    n_chars += _convert_xml_text_elements(root, {"text"}, converter, profile)
                    converted_bytes = etree.tostring(
                        root, encoding="utf-8", xml_declaration=True, method="xml"
                    )
                    zout.writestr(name, converted_bytes, compress_type=zipfile.ZIP_DEFLATED)
                except etree.XMLSyntaxError:
                    zout.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)

            elif low.endswith(".opf"):
                try:
                    root = etree.fromstring(data, parser=xml_parser)
                    n_chars += _convert_xml_text_elements(root, {"title"}, converter, profile)
                    converted_bytes = etree.tostring(
                        root, encoding="utf-8", xml_declaration=True, method="xml"
                    )
                    zout.writestr(name, converted_bytes, compress_type=zipfile.ZIP_DEFLATED)
                except etree.XMLSyntaxError:
                    zout.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)

            else:
                zout.writestr(name, data, compress_type=zipfile.ZIP_DEFLATED)

    return EpubConversionResult(
        epub_bytes=out_buf.getvalue(),
        n_documents=n_docs,
        n_paragraphs=n_paras,
        n_chars=n_chars,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


def convert_epub_file(
    src_path: Path,
    dst_path: Path,
    converter: Any,
    profile: OrthographyProfile = PROFILE_STANDARD,
    *,
    batch_size: int = 128,
) -> EpubConversionResult:
    """Convert an EPUB file on disk and write the converted EPUB to `dst_path`."""
    res = convert_epub_bytes(
        Path(src_path).read_bytes(),
        converter,
        profile,
        batch_size=batch_size,
    )
    Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
    Path(dst_path).write_bytes(res.epub_bytes)
    return res
