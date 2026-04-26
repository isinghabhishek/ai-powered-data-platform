"""Unit tests for the Vector Store adapter using InMemoryVectorStore."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from shared.models import ChunkRecord
from shared.vector_store import ChunkResult, SearchFilters
from shared.tests.test_vector_store_property import InMemoryVectorStore

DIM = 4
_BASE_DT = datetime(2024, 6, 1, tzinfo=timezone.utc)


def _vec(val: float, dim: int = DIM) -> list[float]:
    return [val] * dim


def _chunk(
    document_id: str = "doc-1",
    chunk_index: int = 0,
    source_type: str = "pdf",
    ingested_at: datetime = _BASE_DT,
    chunk_text: str = "hello world",
    embedding: list[float] | None = None,
) -> ChunkRecord:
    return ChunkRecord(
        document_id=document_id,
        chunk_index=chunk_index,
        source_type=source_type,
        ingested_at=ingested_at,
        chunk_text=chunk_text,
        embedding_vector=embedding if embedding is not None else _vec(0.5),
    )


def test_upsert_and_get_by_chunk_key():
    store = InMemoryVectorStore()
    c = _chunk(document_id="doc-1", chunk_index=0, chunk_text="hello", embedding=_vec(0.1))
    store.upsert(c)
    result = store.get_by_chunk_key("doc-1", 0)
    assert result is not None
    assert result.document_id == "doc-1"
    assert result.chunk_index == 0
    assert result.source_type == "pdf"
    assert result.chunk_text == "hello"
    assert result.embedding_vector == _vec(0.1)


def test_upsert_updates_existing_chunk():
    store = InMemoryVectorStore()
    store.upsert(_chunk(document_id="doc-1", chunk_index=0, chunk_text="original", embedding=_vec(0.1)))
    store.upsert(_chunk(document_id="doc-1", chunk_index=0, chunk_text="updated", embedding=_vec(0.9)))
    result = store.get_by_chunk_key("doc-1", 0)
    assert result is not None
    assert result.chunk_text == "updated"
    assert result.embedding_vector == _vec(0.9)


def test_similarity_search_returns_top_k():
    store = InMemoryVectorStore()
    for i in range(10):
        store.upsert(_chunk(document_id="doc-1", chunk_index=i, embedding=_vec(float(i) / 10)))
    results = store.similarity_search(_vec(1.0), top_k=3)
    assert len(results) == 3


def test_similarity_search_ordered_by_score():
    store = InMemoryVectorStore()
    for i in range(5):
        store.upsert(_chunk(document_id="doc-1", chunk_index=i, embedding=_vec(float(i) / 4)))
    results = store.similarity_search(_vec(1.0), top_k=5)
    scores = [r.similarity_score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_similarity_search_filter_by_source_type():
    store = InMemoryVectorStore()
    for i in range(3):
        store.upsert(_chunk(document_id="doc-pdf", chunk_index=i, source_type="pdf", embedding=_vec(0.5)))
    for i in range(3):
        store.upsert(_chunk(document_id="doc-email", chunk_index=i, source_type="email", embedding=_vec(0.5)))
    results = store.similarity_search(_vec(1.0), top_k=10, filters=SearchFilters(source_type="pdf"))
    assert len(results) > 0
    assert all(r.source_type == "pdf" for r in results)


def test_similarity_search_filter_by_date_range():
    store = InMemoryVectorStore()
    dt_jan = datetime(2024, 1, 15, tzinfo=timezone.utc)
    dt_mar = datetime(2024, 3, 15, tzinfo=timezone.utc)
    dt_jun = datetime(2024, 6, 15, tzinfo=timezone.utc)
    store.upsert(_chunk(document_id="doc-1", chunk_index=0, ingested_at=dt_jan, embedding=_vec(0.5)))
    store.upsert(_chunk(document_id="doc-1", chunk_index=1, ingested_at=dt_mar, embedding=_vec(0.5)))
    store.upsert(_chunk(document_id="doc-1", chunk_index=2, ingested_at=dt_jun, embedding=_vec(0.5)))
    results = store.similarity_search(
        _vec(1.0), top_k=10,
        filters=SearchFilters(
            date_from=datetime(2024, 2, 1, tzinfo=timezone.utc),
            date_to=datetime(2024, 5, 1, tzinfo=timezone.utc),
        ),
    )
    assert len(results) == 1
    assert results[0].ingested_at == dt_mar


def test_delete_removes_all_chunks_for_document():
    store = InMemoryVectorStore()
    for i in range(3):
        store.upsert(_chunk(document_id="doc-A", chunk_index=i, embedding=_vec(0.5)))
    for i in range(2):
        store.upsert(_chunk(document_id="doc-B", chunk_index=i, embedding=_vec(0.5)))
    store.delete_by_document_id("doc-A")
    for i in range(3):
        assert store.get_by_chunk_key("doc-A", i) is None
    remaining = store.similarity_search(_vec(1.0), top_k=10)
    assert len([r for r in remaining if r.document_id == "doc-B"]) == 2


def test_delete_returns_correct_count():
    store = InMemoryVectorStore()
    for i in range(4):
        store.upsert(_chunk(document_id="doc-X", chunk_index=i, embedding=_vec(0.5)))
    count = store.delete_by_document_id("doc-X")
    assert count == 4


def test_get_by_chunk_key_returns_none_for_missing():
    store = InMemoryVectorStore()
    assert store.get_by_chunk_key("nonexistent-doc", 99) is None


def test_similarity_search_empty_store_returns_empty():
    store = InMemoryVectorStore()
    assert store.similarity_search(_vec(1.0), top_k=5) == []
