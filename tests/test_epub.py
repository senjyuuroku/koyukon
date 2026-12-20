"""Tests for structure-preserving EPUB -> 正字・正仮名 conversion."""

from __future__ import annotations

import io
import zipfile

import pytest
from lxml import etree

from seiji_seikana.epub import convert_epub_bytes
from seiji_seikana.models.hybrid import _project_replacements_to_segments, _spans_to_replacements
from seiji_seikana.orthography.profile import PROFILE_STANDARD, OrthographyProfile
from seiji_seikana.orthography.projections import apply_projections
from seiji_seikana.orthography.symbolic import build_lattice


class _SymbolicStubConverter:
    """Fast deterministic converter stub mirroring HybridSeijiConverter.convert_segmented_batch."""

    def convert_segmented_batch(
        self, groups: list[list[str]], profile: OrthographyProfile
    ) -> list[list[str]]:
        out_groups: list[list[str]] = []
        for segs in groups:
            joined = "".join(segs)
            spans = build_lattice(joined, profile)
            chosen = [sp.best for sp in spans]
            projected = apply_projections("".join(chosen), profile)
            repls = _spans_to_replacements(spans, chosen, profile, projected)
            seg_ranges: list[tuple[int, int]] = []
            pos = 0
            for s in segs:
                seg_ranges.append((pos, pos + len(s)))
                pos += len(s)
            out_groups.append(_project_replacements_to_segments(segs, seg_ranges, repls))
        return out_groups


def _make_sample_epub() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        zf.writestr(
            "META-INF/container.xml",
            b'<?xml version="1.0"?><container version="1.0"><rootfiles><rootfile full-path="OEBPS/content.opf"/></rootfiles></container>',
        )
        zf.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            "<dc:title>弁論大会の記録</dc:title>"
            "</metadata></package>".encode(),
        )
        zf.writestr(
            "OEBPS/toc.ncx",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/">'
            "<navMap><navPoint><navLabel><text>第一章 弁当と学校</text></navLabel></navPoint></navMap>"
            "</ncx>".encode(),
        )
        zf.writestr("OEBPS/style.css", b"body { writing-mode: vertical-rl; }")
        zf.writestr(
            "OEBPS/ch1.xhtml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml">'
            "<head><title>Chapter 1</title><link rel=\"stylesheet\" href=\"style.css\"/></head>"
            "<body>"
            "<p>彼女は<ruby>弁論<rt>べんろん</rt></ruby>大会で<a href=\"#n1\">弁当</a>を食べた。</p>"
            "<pre><code>学校</code></pre>"
            "</body></html>".encode(),
        )
    return buf.getvalue()


def test_convert_epub_preserves_structure_ruby_and_mimetype() -> None:
    raw = _make_sample_epub()
    res = convert_epub_bytes(raw, _SymbolicStubConverter(), PROFILE_STANDARD)
    assert res.n_documents == 1
    assert res.n_paragraphs == 1
    assert res.n_chars > 0

    with zipfile.ZipFile(io.BytesIO(res.epub_bytes), "r") as zf:
        infos = zf.infolist()
        # EPUB spec: mimetype must be first and stored uncompressed
        assert infos[0].filename == "mimetype"
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert zf.read("OEBPS/style.css") == b"body { writing-mode: vertical-rl; }"

        # Chapter XHTML stays valid XML, converts prose in context, preserves <rt> and <code>
        ch1 = etree.fromstring(zf.read("OEBPS/ch1.xhtml"))
        ns = {"x": "http://www.w3.org/1999/xhtml"}
        rt = ch1.xpath("//x:rt", namespaces=ns)[0]
        assert rt.text == "べんろん"
        ruby = ch1.xpath("//x:ruby", namespaces=ns)[0]
        assert ruby.text == "辯論"
        link = ch1.xpath("//x:a", namespaces=ns)[0]
        assert link.text == "辨當"
        code = ch1.xpath("//x:code", namespaces=ns)[0]
        assert code.text == "学校"  # code blocks untouched

        # OPF title & NCX TOC converted
        opf_text = zf.read("OEBPS/content.opf").decode("utf-8")
        assert "辯論大會の記錄" in opf_text
        ncx_text = zf.read("OEBPS/toc.ncx").decode("utf-8")
        assert "辨當と學校" in ncx_text


def test_convert_epub_rejects_invalid_zip() -> None:
    with pytest.raises(ValueError, match="Invalid EPUB"):
        convert_epub_bytes(b"not a zip file", _SymbolicStubConverter(), PROFILE_STANDARD)
