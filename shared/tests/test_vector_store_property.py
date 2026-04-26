"""
Property-based tests for the Vector Store adapter.

# Feature: ai-powered-data-platform, Property 8: Similarity Search Returns Correctly Ranked Results
# Validates: Requirements 4.2, 4.4, 5.1

# Feature: ai-powered-data-platform, Property 9: Document Deletion Removes All Embeddings
# Validates: Requirements 4.5
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Optional

from hypothesis import given, settings
from hypothesis import strategies as st

from shared.models import ChunkRecord
from shared.vector_store import ChunkResult, SearchFilters, VectorStoreAdapter


# ---------------------------------------------------------------------------
# In-memory implementation used for testing (no real database required)
# ---------------------------------------------------------------------------

def _cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity between two vectors; returns 0.0 for zero vectors."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryVectorStore(VectorStoreAdapter):
    """Pure-Python in-memory implementation of VectorStoreAdapter for testing."""

    def __init__(self) -> None:
        self._store: dict[tuple[str, int], ChunkRecord] = {}

    def upsert(self, chunk: ChunkRecord) -> None:
        self._store[(chunk.document_id, chunk.chunk_index)] = chunk

    def similarity_search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: Optional[SearchFilters] = None,
    ) -> list[ChunkResult]:
        results = []
        for chunk in self._store.values():
            if filters is not None:
                if filters.source_type is not None and chunk.source_type != filters.source_type:
                    continue
                if filters.date_from is not None:
                    chunk_dt = chunk.ingested_at
                    date_from = filters.date_from
                    if chunk_dt.tzinfo is None and date_from.tzinfo is not None:
                        chunk_dt = chunk_dt.replace(tzinfo=timezone.utc)
                    elif chunk_dt.tzinfo is not None and date_from.tzinfo is None:
                        date_from = date_from.replace(tzinfo=timezone.utc)
                    if chunk_dt < date_from:
                        continue
                if filters.date_to is not None:
                    chunk_dt = chunk.ingested_at
                    date_to = filters.date_to
                    if chunk_dt.tzinfo is None and date_to.tzinfo is not None:
                        chunk_dt = chunk_dt.replace(tzinfo=timezone.utc)
                    elif chunk_dt.tzinfo is not None and date_to.tzinfo is None:
                        date_to = date_to.replace(tzinfo=timezone.utc)
                    if chunk_dt > date_to:
                        continue

            score = _cosine_similarity(query_vector, chunk.embedding_vector)
            results.append(
                ChunkResult(
                    document_id=chunk.document_id,
                    chunk_index=chunk.chunk_index,
                    source_type=chunk.source_type,
                    ingested_at=chunk.ingested_at,
                    chunk_text=chunk.chunk_text,
                    similarity_score=score,
                )
            )

        results.sort(key=lambda r: r.similarity_score, reverse=True)
        return results[:top_k]

    def delete_by_document_id(self, document_id: str) -> int:
        keys_to_delete = [k for k in self._store if k[0] == document_id]
        for k in keys_to_delete:
            del self._store[k]
        return len(keys_to_delete)

    def get_by_chunk_key(self, document_id: str, chunk_index: int) -> Optional[ChunkRecord]:
        return self._store.get((document_id, chunk_index))


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

DIM = 8  # small dimension for fast tests

_vector_st = st.lists(
    st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
    min_size=DIM, max_size=DIM,
)
_source_type_st = st.sampled_from(["pdf", "email", "log"])
_datetime_st = st.datetimes(
    min_value=datetime(2020, 1, 1),
    max_value=datetime(2030, 12, 31),
    timezones=st.just(timezone.utc),
)


def _make_chunk(
    document_id: str,
    chunk_index: int,
    source_type: str,
    ingested_at: datetime,
    embedding: list[float],
) -> ChunkRecord:
    return ChunkRecord(
        document_id=document_id,
        chunk_index=chunk_index,
        source_type=source_type,
        ingested_at=ingested_at,
        chunk_text=f"text-{document_id}-{chunk_index}",
        embedding_vector=embedding,
    )


# ---------------------------------------------------------------------------
# Property 8: Similarity Search Returns Correctly Ranked Results
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    chunks_data=st.lists(
        st.tuples(
            st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"))),
            st.integers(min_value=0, max_value=9),
            _source_type_st,
            _datetime_st,
            _vector_st,
        ),
        min_size=1,
        max_size=20,
    ),
    query_vector=_vector_st,
    top_k=st.integers(min_value=1, max_value=10),
)
def test_property_8_similarity_search_ranked_results(chunks_data, query_vector, top_k):
    """
    # Feature: ai-powered-data-platform, Property 8: Similarity Search Returns Correctly Ranked Results
    # Validates: Requirements 4.2, 4.4, 5.1
    """
    store = InMemoryVectorStore()
    for doc_id, chunk_idx, src_type, ingested_at, embedding in chunks_data:
        store.upsert(_make_chunk(doc_id, chunk_idx, src_type, ingested_at, embedding))

    results = store.similarity_search(query_vector, top_k)

    assert len(results) <= top_k
    scores = [r.similarity_score for r in results]
    assert scores == sorted(scores, reverse=True), (
        f"Results not sorted by descending similarity: {scores}"
    )


@settings(max_examples=100)
@given(
    chunks_data=st.lists(
        st.tuples(
            st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"))),
            st.integers(min_value=0, max_value=9),
            _source_type_st,
            _datetime_st,
            _vector_st,
        ),
        min_size=2,
        max_size=20,
    ),
    query_vector=_vector_st,
    top_k=st.integers(min_value=1, max_value=10),
    filter_source=_source_type_st,
)
def test_property_8_similarity_search_filter_predicates(chunks_data, query_vector, top_k, filter_source):
    """
    # Feature: ai-powered-data-platform, Property 8: Similarity Search Returns Correctly Ranked Results
    # Validates: Requirements 4.2, 4.4, 5.1
    """
    store = InMemoryVectorStore()
    for doc_id, chunk_idx, src_type, ingested_at, embedding in chunks_data:
        store.upsert(_make_chunk(doc_id, chunk_idx, src_type, ingested_at, embedding))

    results = store.similarity_search(query_vector, top_k, filters=SearchFilters(source_type=filter_source))

    for r in results:
        assert r.source_type == filter_source
    scores = [r.similarity_score for r in results]
    assert scores == sorted(scores, reverse=True)


# ---------------------------------------------------------------------------
# Property 9: Document Deletion Removes All Embeddings
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    doc_id=st.text(min_size=1, max_size=30, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"))),
    num_chunks=st.integers(min_value=1, max_value=10),
    other_chunks_data=st.lists(
        st.tuples(
            st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd"))),
            st.integers(min_value=0, max_value=9),
            _source_type_st,
            _datetime_st,
            _vector_st,
        ),
        min_size=0,
        max_size=10,
    ),
    query_vector=_vector_st,
)
def test_property_9_deletion_removes_all_embeddings(doc_id, num_chunks, other_chunks_data, query_vector):
    """
    # Feature: ai-powered-data-platform, Property 9: Document Deletion Removes All Embeddings
    # Validates: Requirements 4.5
    """
    store = InMemoryVectorStore()
    base_dt = datetime(2024, 1, 1, tzinfo=timezone.utc)

    for i in range(num_chunks):
        store.upsert(_make_chunk(doc_id, i, "pdf", base_dt, [float(i % 2)] * DIM))

    for other_doc_id, chunk_idx, src_type, ingested_at, embedding in other_chunks_data:
        store.upsert(_make_chunk("other_" + other_doc_id, chunk_idx, src_type, ingested_at, embedding))

    deleted_count = store.delete_by_document_id(doc_id)
    assert deleted_count == num_chunks

    for i in range(num_chunks):
        assert store.get_by_chunk_key(doc_id, i) is None

    results = store.similarity_search(query_vector, top_k=100)
    for r in results:
        assert r.document_id != doc_id
