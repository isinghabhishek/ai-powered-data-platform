# Feature: ai-powered-data-platform, Property 2: PDF Text Extraction Preserves Paragraph Structure
# Validates: Requirements 2.1
"""Property-based tests for the PDF parser.

Verifies that extracted text contains all paragraphs in original order.

Since reportlab/fpdf2 are not in the project dependencies, we use a
minimal hand-crafted PDF template with known paragraph content and
supplement with hypothesis for text content variations.
"""

from __future__ import annotations

import struct
import zlib

from hypothesis import given, settings
from hypothesis import strategies as st

from processor.parsers.pdf_parser import parse_pdf


# ---------------------------------------------------------------------------
# Minimal PDF builder (no external deps)
# ---------------------------------------------------------------------------

def _build_minimal_pdf(paragraphs: list[str]) -> bytes:
    """Build a minimal but valid single-page PDF containing *paragraphs*.

    Each paragraph is placed on its own line using PDF text operators.
    The content stream is uncompressed for simplicity.
    """
    # Build the page content stream
    lines: list[str] = []
    lines.append("BT")
    lines.append("/F1 12 Tf")
    y = 750
    for para in paragraphs:
        # Escape special PDF string characters
        safe = para.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        lines.append(f"1 0 0 1 50 {y} Tm")
        lines.append(f"({safe}) Tj")
        y -= 30  # move down for next paragraph
    lines.append("ET")
    content = "\n".join(lines) + "\n"
    content_bytes = content.encode("latin-1", errors="replace")

    # Build PDF objects
    objects: list[bytes] = []

    # Object 1: Catalog
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")

    # Object 2: Pages
    objects.append(b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n")

    # Object 3: Page
    objects.append(
        b"3 0 obj\n"
        b"<< /Type /Page /Parent 2 0 R\n"
        b"   /MediaBox [0 0 612 792]\n"
        b"   /Contents 4 0 R\n"
        b"   /Resources << /Font << /F1 5 0 R >> >> >>\n"
        b"endobj\n"
    )

    # Object 4: Content stream
    stream_len = len(content_bytes)
    obj4 = (
        f"4 0 obj\n<< /Length {stream_len} >>\nstream\n".encode()
        + content_bytes
        + b"\nendstream\nendobj\n"
    )
    objects.append(obj4)

    # Object 5: Font
    objects.append(
        b"5 0 obj\n"
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n"
        b"endobj\n"
    )

    # Assemble PDF
    header = b"%PDF-1.4\n"
    body = b""
    offsets: list[int] = []
    pos = len(header)
    for obj in objects:
        offsets.append(pos)
        body += obj
        pos += len(obj)

    # Cross-reference table
    xref_offset = len(header) + len(body)
    xref = b"xref\n"
    xref += f"0 {len(objects) + 1}\n".encode()
    xref += b"0000000000 65535 f \n"
    for off in offsets:
        xref += f"{off:010d} 00000 n \n".encode()

    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_offset}\n%%EOF\n"
    ).encode()

    return header + body + xref + trailer


# ---------------------------------------------------------------------------
# Safe text strategy: printable ASCII, no PDF special chars
# ---------------------------------------------------------------------------

_safe_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?-_"

_paragraph_st = st.text(
    alphabet=_safe_chars,
    min_size=3,
    max_size=60,
).filter(lambda s: s.strip() != "")

_paragraphs_st = st.lists(_paragraph_st, min_size=1, max_size=6)


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

@given(paragraphs=_paragraphs_st)
@settings(max_examples=50)
def test_pdf_extraction_preserves_paragraph_order(paragraphs: list[str]) -> None:
    """Extracted text must contain all paragraphs in original order.

    **Validates: Requirements 2.1**
    """
    pdf_bytes = _build_minimal_pdf(paragraphs)
    extracted = parse_pdf(pdf_bytes)

    # Every paragraph must appear in the extracted text
    for para in paragraphs:
        assert para.strip() in extracted, (
            f"Paragraph {para!r} not found in extracted text"
        )

    # Paragraphs must appear in original order — search forward from last match
    # to handle duplicate paragraph text correctly
    search_from = 0
    for para in paragraphs:
        pos = extracted.find(para.strip(), search_from)
        assert pos != -1, f"Paragraph {para!r} not found after position {search_from}"
        search_from = pos + len(para.strip())


@given(paragraphs=_paragraphs_st)
@settings(max_examples=50)
def test_pdf_extraction_returns_string(paragraphs: list[str]) -> None:
    """parse_pdf must always return a str for valid PDFs."""
    pdf_bytes = _build_minimal_pdf(paragraphs)
    result = parse_pdf(pdf_bytes)
    assert isinstance(result, str)
