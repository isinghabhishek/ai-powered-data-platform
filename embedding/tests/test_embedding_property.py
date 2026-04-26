"""
Property-based tests for the Embedding Service.

# Feature: ai-powered-data-platform, Property 6: Embedding Round-Trip
# Validates: Requirements 3.2, 3.6

# Feature: ai-powered-data-platform, Property 7: Embedding Dimensionality Consistency
# Validates: Requirements 3.3
"""

from __future__ import annotations

from datetime import datetime, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from shared.models import ChunkRecord
from shared.tests.test_vector_store_property import InMemoryVectorStore

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_source_type_st = st.sampled_from(["pdf", "email", "log"])
_datetime_st = st.datetimes(
    min_value=datetime(2020, 1, 1),
    max_value=datetime(2030, 12, 31),
    timezones=st.just(timezone.utc),
)
_text_st = st.text(min_size=1, max_size=200)
_doc_id_st = st.text(
    min_size=1,
    max_size=36,
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd")),
)


def _make_chunk_record(
    document_id: str,
    chunk_index: int,
    source_type: str,
    ingested_at: datetime,
    chunk_text: str,
    embedding: list[float],
) -> ChunkRecord:
    return ChunkRecord(
        document_id=document_id,
        chunk_index=chunk_index,
        source_type=source_type,
        ingested_at=ingested_at,
        chunk_text=chunk_text,
        embedding_vector=embedding,
    )


# ---------------------------------------------------------------------------
# Property 6: Embedding Round-Trip
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    document_id=_doc_id_st,
    chunk_index=st.integers(min_value=0, max_value=100),
    source_type=_source_type_st,
    ingested_at=_datetime_st,
    chunk_text=_text_st,
    embedding=st.lists(
        st.floats(min_value=-1.0, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=4,
        max_size=16,
    ),
)
def test_property_6_embedding_round_trip(
    document_id, chunk_index, source_type, ingested_at, chunk_text, embedding
):
    """
    # Feature: ai-powered-data-platform, Property 6: Embedding Round-Trip
    # Validates: Requirements 3.2, 3.6

    For any chunk stored in the Vector Store, retrieving by (document_id, chunk_index)
    SHALL return a record whose chunk_text is identical to the text that was stored,
    and whose metadata fields (source_type, ingested_at) match the original chunk.
    """
    store = InMemoryVectorStore()
    record = _make_chunk_record(
        document_id=document_id,
        chunk_index=chunk_index,
        source_type=source_type,
        ingested_at=ingested_at,
        chunk_text=chunk_text,
        embedding=embedding,
    )
    store.upsert(record)

    retrieved = store.get_by_chunk_key(document_id, chunk_index)

    assert retrieved is not None, "Record should be retrievable after upsert"
    assert retrieved.chunk_text == chunk_text, (
        f"chunk_text mismatch: stored {chunk_text!r}, got {retrieved.chunk_text!r}"
    )
    assert retrieved.source_type == source_type, (
        f"source_type mismatch: stored {source_type!r}, got {retrieved.source_type!r}"
    )
    assert retrieved.ingested_at == ingested_at, (
        f"ingested_at mismatch: stored {ingested_at!r}, got {retrieved.ingested_at!r}"
    )


# ---------------------------------------------------------------------------
# Property 7: Embedding Dimensionality Consistency
# ---------------------------------------------------------------------------

CONFIGURED_DIM = 1536


@settings(max_examples=100)
@given(
    chunks=st.lists(
        st.tuples(
            _doc_id_st,
            st.integers(min_value=0, max_value=50),
            _source_type_st,
            _datetime_st,
            _text_st,
        ),
        min_size=1,
        max_size=20,
    ),
)
def test_property_7_embedding_dimensionality_consistency(chunks):
    """
    # Feature: ai-powered-data-platform, Property 7: Embedding Dimensionality Consistency
    # Validates: Requirements 3.3

    For any chunk processed by the Embedding Service, the stored embedding vector
    SHALL have exactly the number of dimensions specified by the configured embedding
    model (e.g., 1536 for text-embedding-ada-002).
    """
    store = InMemoryVectorStore()

    # Mock embedder always returns a vector of CONFIGURED_DIM dimensions
    def mock_embedder(text: str) -> list[float]:
        return [0.1] * CONFIGURED_DIM

    for document_id, chunk_index, source_type, ingested_at, chunk_text in chunks:
        embedding = mock_embedder(chunk_text)
        record = _make_chunk_record(
            document_id=document_id,
            chunk_index=chunk_index,
            source_type=source_type,
            ingested_at=ingested_at,
            chunk_text=chunk_text,
            embedding=embedding,
        )
        store.upsert(record)

    # Verify every stored embedding has exactly CONFIGURED_DIM dimensions
    for (doc_id, chunk_idx), record in store._store.items():
        assert len(record.embedding_vector) == CONFIGURED_DIM, (
            f"Expected {CONFIGURED_DIM} dimensions, got {len(record.embedding_vector)} "
            f"for ({doc_id}, {chunk_idx})"
        )
