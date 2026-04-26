"""PDF text extractor using pdfplumber.

Extracts all text from a PDF byte payload, preserving paragraph boundaries
(double newline between paragraphs / pages).
"""

from __future__ import annotations

import io

import pdfplumber

from processor.parsers.base import ParseError


def parse_pdf(raw_bytes: bytes) -> str:
    """Extract text from *raw_bytes* (a PDF file).

    Paragraphs are separated by double newlines.  Raises :class:`ParseError`
    if the bytes are not a valid / readable PDF.
    """
    if not raw_bytes:
        raise ParseError("PDF bytes are empty")

    try:
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            if not pdf.pages:
                raise ParseError("PDF contains no pages")

            paragraphs: list[str] = []
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    # Split on double newlines to honour paragraph boundaries
                    # already present in the extracted text; otherwise treat
                    # the whole page text as one paragraph.
                    page_paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
                    paragraphs.extend(page_paragraphs)

            return "\n\n".join(paragraphs)
    except ParseError:
        raise
    except Exception as exc:
        raise ParseError(f"Failed to parse PDF: {exc}") from exc
