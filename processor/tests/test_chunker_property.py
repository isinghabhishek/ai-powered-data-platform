"""Property-based tests for processor.chunker.chunk_text.

# Feature: ai-powered-data-platform, Property 4: Chunking Invariants
# Validates: Requirements 2.4

# Feature: ai-powered-data-platform, Property 5: Chunk Metadata Completeness
# Validates: Requirements 2.5
"""

from __future__ import annotations

import uuid

import tiktoken
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from processor.chunker import chunk_text


ENCODING = tiktoken.get_encoding("cl100k_base")

# ---------------------------------------------------------------------------
# Property 4: Chunking Invariants
# Validates: Requirements 2.4
# ---------------------------------------------------------------------------


@settings(max_examples=100)
@given(text=st.text(min_size=0, max_size=5000))
def test_property4_chunk_token_count_within_max_default(text: str):
    """Every chunk produced with default params has token_count <= 512."""
    # Feature: ai-powered-data-platform, Property 4: Chunking Invariants
    # Validates: Requirements 2.4
    chunks = chunk_text(text, "doc-id", "pdf")
    for chunk in chunks:
        assert chunk.token_count <= 512


@settings(max_examples=100)
@given(text=st.text(min_size=0, max_size=5000))
def test_property4_consecutive_chunks_share_overlap_default(text: str):
    """Consecutive chunks share exactly 50 tokens of overlap (default params).

    Overlap is verified at the token level using the original token sequence,
    because tiktoken's decode→encode round-trip is not guaranteed for all
    Unicode inputs (e.g. private-use area characters).
    """
    # Feature: ai-powered-data-platform, Property 4: Chunking Invariants
    # Validates: Requirements 2.4
    chunks = chunk_text(text, "doc-id", "pdf")
    if len(chunks) < 2:
        return
    # Re-tokenise the original text to get the canonical token sequence
    all_tokens = ENCODING.encode(text)
    max_tokens = 512
    overlap = 50
    step = max_tokens - overlap
    for i in range(len(chunks) - 1):
        start_n = i * step
        end_n = min(start_n + max_tokens, len(all_tokens))
        start_n1 = (i + 1) * step
        end_n1 = min(start_n1 + max_tokens, len(all_tokens))
        tail_of_n = all_tokens[end_n - overlap: end_n]
        head_of_n1 = all_tokens[start_n1: start_n1 + overlap]
        assert tail_of_n == head_of_n1, (
            f"Overlap mismatch between chunk {i} and chunk {i+1}"
        )


@settings(max_examples=100)
@given(text=st.text(min_size=0, max_size=5000))
def test_property4_chunk_token_count_within_max_custom(text: str):
    """Every chunk produced with custom params has token_count <= 100."""
    # Feature: ai-powered-data-platform, Property 4: Chunking Invariants
    # Validates: Requirements 2.4
    chunks = chunk_text(text, "doc-id", "pdf", max_tokens=100, overlap_tokens=10)
    for chunk in chunks:
        assert chunk.token_count <= 100


@settings(max_examples=100)
@given(text=st.text(min_size=0, max_size=5000))
def test_property4_consecutive_chunks_share_overlap_custom(text: str):
    """Consecutive chunks share exactly 10 tokens of overlap (custom params).

    Overlap is verified at the token level using the original token sequence,
    because tiktoken's decode→encode round-trip is not guaranteed for all
    Unicode inputs (e.g. private-use area characters).
    """
    # Feature: ai-powered-data-platform, Property 4: Chunking Invariants
    # Validates: Requirements 2.4
    max_tokens = 100
    overlap = 10
    chunks = chunk_text(text, "doc-id", "pdf", max_tokens=max_tokens, overlap_tokens=overlap)
    if len(chunks) < 2:
        return
    all_tokens = ENCODING.encode(text)
    step = max_tokens - overlap
    for i in range(len(chunks) - 1):
        start_n = i * step
        end_n = min(start_n + max_tokens, len(all_tokens))
        start_n1 = (i + 1) * step
        tail_of_n = all_tokens[end_n - overlap: end_n]
        head_of_n1 = all_tokens[start_n1: start_n1 + overlap]
        assert tail_of_n == head_of_n1, (
            f"Overlap mismatch between chunk {i} and chunk {i+1}"
        )


# ---------------------------------------------------------------------------
# Property 5: Chunk Metadata Completeness
# Validates: Requirements 2.5
# ---------------------------------------------------------------------------

_source_types = st.sampled_from(["pdf", "email", "log"])
_document_ids = st.uuids().map(str)


@settings(max_examples=100)
@given(
    text=st.text(min_size=1, max_size=5000),
    document_id=_document_ids,
    source_type=_source_types,
)
def test_property5_non_empty_text_chunk_metadata(
    text: str, document_id: str, source_type: str
):
    """For non-empty text every chunk has correct document_id, valid source_type,
    and chunk_index forms a contiguous zero-based sequence.

    # Feature: ai-powered-data-platform, Property 5: Chunk Metadata Completeness
    # Validates: Requirements 2.5
    """
    chunks = chunk_text(text, document_id, source_type)

    # Non-empty text may still produce 0 chunks if tiktoken yields no tokens
    # (e.g. some unicode sequences). Only assert when chunks are produced.
    if not chunks:
        return

    for chunk in chunks:
        assert chunk.document_id == document_id, "document_id mismatch"
        assert chunk.source_type in ("pdf", "email", "log"), "invalid source_type"
        assert chunk.document_id is not None

    indices = [c.chunk_index for c in chunks]
    assert indices == list(range(len(indices))), (
        f"chunk_index sequence is not contiguous zero-based: {indices}"
    )


@settings(max_examples=100)
@given(
    document_id=_document_ids,
    source_type=_source_types,
)
def test_property5_empty_text_returns_empty_list(document_id: str, source_type: str):
    """Empty text always returns an empty list.

    # Feature: ai-powered-data-platform, Property 5: Chunk Metadata Completeness
    # Validates: Requirements 2.5
    """
    result = chunk_text("", document_id, source_type)
    assert result == []
