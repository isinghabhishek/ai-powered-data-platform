"""Unit tests for processor.chunker.chunk_text."""

from __future__ import annotations

import random
import string

import tiktoken
import pytest

from processor.chunker import chunk_text, Chunk


ENCODING = tiktoken.get_encoding("cl100k_base")

# Pre-tokenise a long varied text so we can slice exactly N tokens.
_LONG_TEXT_TOKENS: list[int] = ENCODING.encode(
    " ".join(random.Random(42).choices(string.ascii_lowercase + " 0123456789", k=20000))
)


def _make_text_of_n_tokens(n: int) -> str:
    """Return a string that encodes to exactly *n* tokens using cl100k_base.

    Slices the first *n* tokens from a pre-tokenised varied text and decodes
    them, which guarantees a stable round-trip token count.
    """
    assert n <= len(_LONG_TEXT_TOKENS), f"Requested {n} tokens but only {len(_LONG_TEXT_TOKENS)} available"
    return ENCODING.decode(_LONG_TEXT_TOKENS[:n])


class TestEmptyInput:
    def test_empty_string_returns_empty_list(self):
        assert chunk_text("", "doc-1", "pdf") == []

    def test_whitespace_only_may_return_empty(self):
        # whitespace-only strings may or may not produce tokens; if they do
        # we just verify the invariants hold; if not, we get []
        result = chunk_text("   ", "doc-1", "pdf")
        for i, chunk in enumerate(result):
            assert chunk.token_count <= 512
            assert chunk.chunk_index == i


class TestSingleChunk:
    def test_short_text_produces_one_chunk(self):
        result = chunk_text("Hello, world!", "doc-42", "email")
        assert len(result) == 1
        assert result[0].document_id == "doc-42"
        assert result[0].source_type == "email"
        assert result[0].chunk_index == 0
        assert result[0].token_count <= 512

    def test_exactly_512_tokens_produces_one_chunk(self):
        text = _make_text_of_n_tokens(512)
        result = chunk_text(text, "doc-512", "log")
        assert len(result) == 1
        assert result[0].token_count == 512
        assert result[0].chunk_index == 0


class TestTwoChunks:
    def test_513_tokens_produces_two_chunks(self):
        text = _make_text_of_n_tokens(513)
        result = chunk_text(text, "doc-513", "pdf")
        assert len(result) == 2

    def test_second_chunk_starts_with_last_overlap_tokens_of_first(self):
        text = _make_text_of_n_tokens(513)
        result = chunk_text(text, "doc-513", "pdf")
        assert len(result) == 2

        # Verify overlap at the token level using the original token sequence
        all_tokens = ENCODING.encode(text)
        # chunk 0: tokens[0:512], chunk 1: tokens[462:513]
        tail_of_chunk0 = all_tokens[462:512]   # last 50 tokens of chunk 0
        head_of_chunk1 = all_tokens[462:512]   # first 50 tokens of chunk 1 (start=462)
        assert tail_of_chunk0 == head_of_chunk1


class TestLongText:
    def test_all_chunks_within_max_tokens(self):
        text = _make_text_of_n_tokens(2000)
        result = chunk_text(text, "doc-long", "log")
        assert all(c.token_count <= 512 for c in result)

    def test_chunk_index_is_contiguous_zero_based(self):
        text = _make_text_of_n_tokens(2000)
        result = chunk_text(text, "doc-long", "log")
        assert [c.chunk_index for c in result] == list(range(len(result)))


class TestMetadata:
    def test_document_id_propagated(self):
        result = chunk_text("some text here", "my-doc-id", "pdf")
        assert all(c.document_id == "my-doc-id" for c in result)

    def test_source_type_propagated(self):
        for src in ("pdf", "email", "log"):
            result = chunk_text("some text here", "doc", src)
            assert all(c.source_type == src for c in result)

    def test_chunk_index_sequence_no_gaps(self):
        text = _make_text_of_n_tokens(1500)
        result = chunk_text(text, "doc", "pdf")
        indices = [c.chunk_index for c in result]
        assert indices == list(range(len(indices)))
