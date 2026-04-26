"""Unit tests for the Embedding Service.

All tests use mocks — no real Kafka, no real DB, no real LLM.
"""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, call, patch

import pytest

from embedding.embedder import EmbeddingError, generate_embedding
from embedding.service import _EMBEDDING_COUNTER, process_chunk
from shared.models import ChunkRecord
from shared.tests.test_vector_store_property import InMemoryVectorStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_chunk_msg(
    document_id: str = "doc-1",
    chunk_index: int = 0,
    source_type: str = "pdf",
    text: str = "hello world",
    token_count: int = 2,
    total_chunks: int = 1,
) -> dict:
    return {
        "document_id": document_id,
        "chunk_index": chunk_index,
        "source_type": source_type,
        "text": text,
        "token_count": token_count,
        "created_at": datetime(2024, 1, 1, tzinfo=timezone.utc).isoformat(),
        "total_chunks": total_chunks,
    }


def _make_deps(embedder_fn=None):
    """Return a dict of mock dependencies for process_chunk."""
    vector_store = InMemoryVectorStore()
    meta_client = MagicMock()
    publisher = MagicMock()
    logger = MagicMock()
    chunk_counts: dict = {}
    return {
        "embedder_fn": embedder_fn or (lambda text: [0.1] * 4),
        "vector_store": vector_store,
        "meta_client": meta_client,
        "publisher": publisher,
        "logger": logger,
        "chunk_counts": chunk_counts,
    }


# ---------------------------------------------------------------------------
# 1. Successful embedding stored in vector store
# ---------------------------------------------------------------------------

def test_successful_chunk_embedding_stored():
    """Mock embedder returns [0.1]*4; assert vector_store.upsert called with correct ChunkRecord."""
    deps = _make_deps(embedder_fn=lambda text: [0.1] * 4)
    msg = _make_chunk_msg()

    process_chunk(chunk_msg=msg, **deps)

    retrieved = deps["vector_store"].get_by_chunk_key("doc-1", 0)
    assert retrieved is not None
    assert retrieved.chunk_text == "hello world"
    assert retrieved.embedding_vector == [0.1] * 4
    assert retrieved.document_id == "doc-1"
    assert retrieved.chunk_index == 0
    assert retrieved.source_type == "pdf"


# ---------------------------------------------------------------------------
# 2. EmbeddingError routes to DLQ
# ---------------------------------------------------------------------------

def test_embedding_error_routes_to_dlq():
    """Mock embedder raises EmbeddingError; assert DLQ publish called."""
    def bad_embedder(text):
        raise EmbeddingError("API down")

    deps = _make_deps(embedder_fn=bad_embedder)
    msg = _make_chunk_msg()

    process_chunk(chunk_msg=msg, **deps)

    deps["publisher"].publish.assert_called_once()
    call_kwargs = deps["publisher"].publish.call_args
    assert call_kwargs.kwargs["topic"] == "dead-letter-queue" or call_kwargs.args[0] == "dead-letter-queue"


# ---------------------------------------------------------------------------
# 3. EmbeddingError does NOT update status to "embedded"
# ---------------------------------------------------------------------------

def test_embedding_error_updates_status_to_failed():
    """Mock embedder raises EmbeddingError; assert meta_client.update_status NOT called with 'embedded'."""
    def bad_embedder(text):
        raise EmbeddingError("API down")

    deps = _make_deps(embedder_fn=bad_embedder)
    msg = _make_chunk_msg()

    process_chunk(chunk_msg=msg, **deps)

    for c in deps["meta_client"].update_status.call_args_list:
        args = c.args
        kwargs = c.kwargs
        status_arg = args[1] if len(args) > 1 else kwargs.get("status")
        assert status_arg != "embedded", "update_status should not be called with 'embedded' on failure"


# ---------------------------------------------------------------------------
# 4. Prometheus counter incremented on success
# ---------------------------------------------------------------------------

def test_prometheus_counter_incremented_on_success():
    """Assert embedding_chunks_total{status='success'} incremented."""
    deps = _make_deps()
    msg = _make_chunk_msg()

    before = _EMBEDDING_COUNTER.labels(status="success")._value.get()
    process_chunk(chunk_msg=msg, **deps)
    after = _EMBEDDING_COUNTER.labels(status="success")._value.get()

    assert after == before + 1


# ---------------------------------------------------------------------------
# 5. Prometheus counter incremented on failure
# ---------------------------------------------------------------------------

def test_prometheus_counter_incremented_on_failure():
    """Mock embedder raises EmbeddingError; assert embedding_chunks_total{status='failure'} incremented."""
    def bad_embedder(text):
        raise EmbeddingError("API down")

    deps = _make_deps(embedder_fn=bad_embedder)
    msg = _make_chunk_msg()

    before = _EMBEDDING_COUNTER.labels(status="failure")._value.get()
    process_chunk(chunk_msg=msg, **deps)
    after = _EMBEDDING_COUNTER.labels(status="failure")._value.get()

    assert after == before + 1


# ---------------------------------------------------------------------------
# 6. generate_embedding retries 3 times then raises EmbeddingError
# ---------------------------------------------------------------------------

def test_generate_embedding_retries_3_times():
    """Mock openai to raise exception; assert called 3 times, EmbeddingError raised."""
    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = Exception("network error")

    mock_openai_module = MagicMock()
    mock_openai_module.OpenAI.return_value = mock_client

    with patch.dict("sys.modules", {"openai": mock_openai_module}):
        with pytest.raises(EmbeddingError):
            generate_embedding(
                text="hello",
                model="text-embedding-ada-002",
                api_key="test-key",
                max_retries=3,
                initial_backoff_s=0.0,
            )

    assert mock_client.embeddings.create.call_count == 3


# ---------------------------------------------------------------------------
# 7. generate_embedding succeeds on second attempt
# ---------------------------------------------------------------------------

def test_generate_embedding_succeeds_on_second_attempt():
    """Mock openai to fail once then succeed; assert result returned."""
    mock_response = MagicMock()
    mock_response.data = [MagicMock(embedding=[0.5, 0.6, 0.7])]

    mock_client = MagicMock()
    mock_client.embeddings.create.side_effect = [
        Exception("transient error"),
        mock_response,
    ]

    mock_openai_module = MagicMock()
    mock_openai_module.OpenAI.return_value = mock_client

    with patch.dict("sys.modules", {"openai": mock_openai_module}):
        result = generate_embedding(
            text="hello",
            model="text-embedding-ada-002",
            api_key="test-key",
            max_retries=3,
            initial_backoff_s=0.0,
        )

    assert result == [0.5, 0.6, 0.7]
    assert mock_client.embeddings.create.call_count == 2
