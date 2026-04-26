"""Token-aware text chunker for the Document Processor.

Uses ``tiktoken`` to split text into fixed-size windows with overlap,
producing ``Chunk`` dataclass instances ready for downstream publishing.
"""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken


@dataclass
class Chunk:
    """A single token-bounded text segment extracted from a document."""

    document_id: str
    chunk_index: int       # zero-based, sequential
    source_type: str       # "pdf" | "email" | "log"
    text: str
    token_count: int


def chunk_text(
    text: str,
    document_id: str,
    source_type: str,
    max_tokens: int = 512,
    overlap_tokens: int = 50,
    encoding_name: str = "cl100k_base",
) -> list[Chunk]:
    """Split *text* into overlapping token windows.

    Parameters
    ----------
    text:
        Raw text to split.
    document_id:
        Identifier of the originating document.
    source_type:
        One of ``"pdf"``, ``"email"``, or ``"log"``.
    max_tokens:
        Maximum number of tokens per chunk (inclusive).
    overlap_tokens:
        Number of tokens shared between consecutive chunks.
    encoding_name:
        ``tiktoken`` encoding to use (default ``cl100k_base``).

    Returns
    -------
    list[Chunk]
        Ordered list of chunks; empty if *text* produces zero tokens.
    """
    if not text:
        return []

    encoding = tiktoken.get_encoding(encoding_name)
    tokens: list[int] = encoding.encode(text)

    if not tokens:
        return []

    step = max_tokens - overlap_tokens
    if step <= 0:
        raise ValueError(
            f"overlap_tokens ({overlap_tokens}) must be less than max_tokens ({max_tokens})"
        )

    chunks: list[Chunk] = []
    start = 0
    index = 0

    while start < len(tokens):
        end = min(start + max_tokens, len(tokens))
        window = tokens[start:end]
        chunk_text_str = encoding.decode(window)
        chunks.append(
            Chunk(
                document_id=document_id,
                chunk_index=index,
                source_type=source_type,
                text=chunk_text_str,
                token_count=len(window),
            )
        )
        index += 1
        if end == len(tokens):
            break
        start += step

    return chunks
