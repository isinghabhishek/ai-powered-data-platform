"""Unit tests for the RAG API."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from rag_api.app import LLMUnavailableError, create_app
from shared.models import ChunkRecord
from shared.tests.test_vector_store_property import InMemoryVectorStore

_DIM = 4
_BASE_DT = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _chunk(doc_id="doc-1", idx=0, src="pdf", text="hello", embedding=None):
    return ChunkRecord(
        document_id=doc_id,
        chunk_index=idx,
        source_type=src,
        ingested_at=_BASE_DT,
        chunk_text=text,
        embedding_vector=embedding or [1.0] * _DIM,
    )


def _make_app(store=None, embedder_fn=None, llm_fn=None, threshold=0.0, top_k=5):
    store = store or InMemoryVectorStore()
    embedder_fn = embedder_fn or (lambda t: [1.0] * _DIM)
    llm_fn = llm_fn or (lambda q, c: "synthesized answer")
    return create_app(store, embedder_fn, llm_fn, similarity_threshold=threshold, top_k=top_k)


class TestQueryEndpoint:

    def test_successful_query_returns_200_with_answer(self):
        store = InMemoryVectorStore()
        store.upsert(_chunk())
        client = TestClient(_make_app(store), raise_server_exceptions=False)
        resp = client.post("/query", json={"query": "what is this?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"] == "synthesized answer"
        assert len(body["sources"]) > 0

    def test_sources_contain_required_fields(self):
        store = InMemoryVectorStore()
        store.upsert(_chunk(doc_id="d1", idx=0, src="pdf"))
        client = TestClient(_make_app(store), raise_server_exceptions=False)
        resp = client.post("/query", json={"query": "test"})
        body = resp.json()
        for src in body["sources"]:
            assert "document_id" in src
            assert "chunk_index" in src
            assert "source_type" in src

    def test_no_relevant_chunks_returns_null_answer(self):
        store = InMemoryVectorStore()
        # threshold=1.0 means nothing passes
        client = TestClient(_make_app(store, threshold=1.0), raise_server_exceptions=False)
        resp = client.post("/query", json={"query": "anything"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"] is None
        assert body["sources"] == []
        assert body["message"] != ""

    def test_llm_unavailable_returns_503(self):
        store = InMemoryVectorStore()
        store.upsert(_chunk())

        def bad_llm(q, c):
            raise LLMUnavailableError("down")

        client = TestClient(_make_app(store, llm_fn=bad_llm), raise_server_exceptions=False)
        resp = client.post("/query", json={"query": "test"})
        assert resp.status_code == 503
        assert "unavailable" in resp.json()["error"].lower()

    def test_embedder_unavailable_returns_503(self):
        store = InMemoryVectorStore()

        def bad_embedder(t):
            raise LLMUnavailableError("down")

        client = TestClient(_make_app(store, embedder_fn=bad_embedder), raise_server_exceptions=False)
        resp = client.post("/query", json={"query": "test"})
        assert resp.status_code == 503

    def test_vector_store_unavailable_returns_503(self):
        mock_store = MagicMock()
        mock_store.similarity_search.side_effect = Exception("DB down")
        client = TestClient(_make_app(store=mock_store), raise_server_exceptions=False)
        resp = client.post("/query", json={"query": "test"})
        assert resp.status_code == 503

    def test_missing_query_field_returns_400(self):
        client = TestClient(_make_app(), raise_server_exceptions=False)
        resp = client.post("/query", json={"top_k": 3})
        assert resp.status_code == 400

    def test_response_contains_query_id(self):
        store = InMemoryVectorStore()
        store.upsert(_chunk())
        client = TestClient(_make_app(store), raise_server_exceptions=False)
        resp = client.post("/query", json={"query": "test"})
        assert "query_id" in resp.json()

    def test_top_k_respected(self):
        store = InMemoryVectorStore()
        for i in range(10):
            store.upsert(_chunk(doc_id="doc-1", idx=i))
        client = TestClient(_make_app(store, top_k=3), raise_server_exceptions=False)
        resp = client.post("/query", json={"query": "test"})
        body = resp.json()
        assert len(body["sources"]) <= 3

    def test_llm_called_with_context_chunks(self):
        store = InMemoryVectorStore()
        store.upsert(_chunk(text="relevant content"))
        captured = {}

        def capturing_llm(query, chunks):
            captured["query"] = query
            captured["chunks"] = chunks
            return "answer"

        client = TestClient(_make_app(store, llm_fn=capturing_llm), raise_server_exceptions=False)
        client.post("/query", json={"query": "my question"})
        assert captured.get("query") == "my question"
        assert len(captured.get("chunks", [])) > 0
