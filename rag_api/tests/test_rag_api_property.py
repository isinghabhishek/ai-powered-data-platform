"""
Property-based tests for the RAG API.

# Feature: ai-powered-data-platform, Property 10: RAG Response Always Includes Source References
# Validates: Requirements 5.3

# Feature: ai-powered-data-platform, Property 11: No Hallucination on Empty Retrieval
# Validates: Requirements 5.5
"""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from rag_api.app import create_app
from shared.models import ChunkRecord
from shared.tests.test_vector_store_property import InMemoryVectorStore

_DIM = 4
_BASE_DT = datetime(2024, 1, 1, tzinfo=timezone.utc)

_source_type_st = st.sampled_from(["pdf", "email", "log"])
_doc_id_st = st.text(min_size=1, max_size=20, alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd")))
_vector_st = st.lists(st.floats(min_value=0.1, max_value=1.0, allow_nan=False, allow_infinity=False), min_size=_DIM, max_size=_DIM)
_text_st = st.text(min_size=1, max_size=100)


def _make_app(store, threshold=0.0):
    """Create a RAG API app with a mock LLM that returns a fixed answer."""
    def embedder_fn(text):
        return [1.0] * _DIM

    def llm_fn(query, chunks):
        return f"Answer based on {len(chunks)} chunks."

    return create_app(
        vector_store=store,
        embedder_fn=embedder_fn,
        llm_fn=llm_fn,
        similarity_threshold=threshold,
        top_k=5,
    )


# ---------------------------------------------------------------------------
# Property 10: RAG Response Always Includes Source References
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    chunks_data=st.lists(
        st.tuples(_doc_id_st, st.integers(min_value=0, max_value=9), _source_type_st, _text_st, _vector_st),
        min_size=1,
        max_size=10,
    ),
    query=_text_st,
)
def test_property_10_rag_response_includes_source_references(chunks_data, query):
    """
    # Feature: ai-powered-data-platform, Property 10: RAG Response Always Includes Source References
    # Validates: Requirements 5.3

    For any query that returns at least one relevant chunk, every sources entry
    SHALL contain non-null document_id, chunk_index, and source_type.
    """
    store = InMemoryVectorStore()
    for doc_id, chunk_idx, src_type, text, embedding in chunks_data:
        store.upsert(ChunkRecord(
            document_id=doc_id,
            chunk_index=chunk_idx,
            source_type=src_type,
            ingested_at=_BASE_DT,
            chunk_text=text,
            embedding_vector=embedding,
        ))

    app = _make_app(store, threshold=0.0)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post("/query", json={"query": query})

    assert resp.status_code == 200
    body = resp.json()

    if body.get("answer") is not None:
        # Has relevant chunks — every source must have required fields
        for source in body["sources"]:
            assert source.get("document_id") is not None
            assert source.get("chunk_index") is not None
            assert source.get("source_type") is not None


# ---------------------------------------------------------------------------
# Property 11: No Hallucination on Empty Retrieval
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(query=_text_st)
def test_property_11_no_hallucination_on_empty_retrieval(query):
    """
    # Feature: ai-powered-data-platform, Property 11: No Hallucination on Empty Retrieval
    # Validates: Requirements 5.5

    When the Vector Store returns zero chunks above the similarity threshold,
    the RAG API SHALL return answer=null and a non-empty message.
    """
    # Empty store — no chunks at all
    store = InMemoryVectorStore()

    # Set threshold to 1.0 so even if store had chunks, none would pass
    app = _make_app(store, threshold=1.0)
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post("/query", json={"query": query})

    assert resp.status_code == 200
    body = resp.json()
    assert body.get("answer") is None, "answer must be null when no relevant chunks found"
    assert body.get("message") is not None and body["message"] != "", "message must be non-empty"
    assert body.get("sources") == [], "sources must be empty"
