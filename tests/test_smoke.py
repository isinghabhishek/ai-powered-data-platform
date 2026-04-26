"""End-to-end smoke tests for the AI-Powered Data Platform.

These tests verify the full pipeline using in-memory stubs — no real Kafka,
no real database, no real LLM. They confirm:

1. Full pipeline: ingest → process → embed → query
2. REST endpoints accept JSON and return JSON
3. Metadata retention policy constant is >= 90 days
4. Prometheus metrics endpoint is mounted
5. Alerting rule YAML is correctly configured
6. HNSW index is defined in the pgvector schema
"""

from __future__ import annotations

import base64
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from embedding.service import process_chunk
from ingestion.app import create_app as create_ingestion_app
from ingestion.kafka_publisher import KafkaPublisher
from ingestion.metadata_client import MetadataClient
from metadata.app import create_app as create_metadata_app
from metadata.tests.test_metadata_property import InMemoryMetadataClient
from processor.spark_job import process_document
from rag_api.app import create_app as create_rag_app
from shared.config import PlatformConfig
from shared.logging import get_logger
from shared.models import ChunkRecord, DocumentMetadata
from shared.tests.test_vector_store_property import InMemoryVectorStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_config() -> PlatformConfig:
    return PlatformConfig(
        embedding_model="text-embedding-ada-002",
        vector_store_url="postgresql://localhost/vec",
        kafka_bootstrap_servers="localhost:9092",
        metadata_db_url="postgresql://localhost/meta",
        llm_api_key="test-key",
    )


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _make_log_bytes() -> bytes:
    return b"2024-01-15T10:30:00Z INFO Application started\n2024-01-15T10:30:01Z ERROR Something failed\n"


# ---------------------------------------------------------------------------
# 1. Full pipeline smoke test (in-memory)
# ---------------------------------------------------------------------------

class TestFullPipelineSmoke:

    def test_ingest_process_embed_query_pipeline(self):
        """Full pipeline: ingest → process → embed → query using in-memory stubs."""
        config = _make_config()
        vector_store = InMemoryVectorStore()
        meta_store = InMemoryMetadataClient()
        logger = get_logger("smoke-test")
        chunk_counts: dict = {}

        # Step 1: Simulate ingestion — build a raw document message
        document_id = str(uuid.uuid4())
        log_bytes = _make_log_bytes()
        raw_msg = {
            "document_id": document_id,
            "source_type": "log",
            "ingested_at": datetime.now(tz=timezone.utc).isoformat(),
            "payload": _b64(log_bytes),
        }

        # Insert initial metadata
        meta_store.insert_document(DocumentMetadata(
            document_id=document_id,
            source_type="log",
            ingested_at=datetime.now(tz=timezone.utc),
            status="ingested",
        ))

        # Step 2: Process document (parse + chunk + publish)
        published_chunks = []

        mock_publisher = MagicMock(spec=KafkaPublisher)
        mock_publisher.publish.side_effect = lambda topic, key, value_dict: (
            published_chunks.append(value_dict) if topic == "chunks" else None
        )
        mock_meta = MagicMock(spec=MetadataClient)
        mock_meta.update_status.side_effect = lambda doc_id, status, **kw: meta_store.update_status(doc_id, status, **kw)

        process_document(raw_msg, mock_publisher, mock_meta, config, logger)

        assert len(published_chunks) > 0, "No chunks were published"

        # Step 3: Embed each chunk into the vector store
        dim = 4
        for chunk_msg in published_chunks:
            chunk_msg["total_chunks"] = len(published_chunks)
            process_chunk(
                chunk_msg=chunk_msg,
                embedder_fn=lambda text: [0.8] * dim,
                vector_store=vector_store,
                meta_client=mock_meta,
                publisher=mock_publisher,
                logger=logger,
                chunk_counts=chunk_counts,
            )

        # Verify embeddings are stored
        results = vector_store.similarity_search([1.0] * dim, top_k=10)
        assert len(results) > 0, "No embeddings found in vector store"

        # Step 4: Query via RAG API
        app = create_rag_app(
            vector_store=vector_store,
            embedder_fn=lambda text: [1.0] * dim,
            llm_fn=lambda q, c: f"Answer based on {len(c)} chunks",
            similarity_threshold=0.0,
            top_k=5,
        )
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post("/query", json={"query": "what happened?"})

        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"] is not None
        assert len(body["sources"]) > 0


# ---------------------------------------------------------------------------
# 2. REST endpoints accept and return JSON
# ---------------------------------------------------------------------------

class TestRestEndpointsJson:

    def test_ingest_endpoint_accepts_and_returns_json(self):
        config = _make_config()
        app = create_ingestion_app(config)
        with patch.object(KafkaPublisher, "from_bootstrap_servers", return_value=MagicMock()), \
             patch.object(MetadataClient, "from_dsn", return_value=MagicMock()):
            client = TestClient(app, raise_server_exceptions=False)
            resp = client.post(
                "/ingest",
                data={"source_type": "log"},
                files={"file": ("test.log", io.BytesIO(b"2024-01-01T00:00:00Z INFO test"), "text/plain")},
            )
        assert resp.headers["content-type"].startswith("application/json")
        assert resp.status_code == 202
        body = resp.json()
        assert "document_id" in body

    def test_metadata_endpoint_accepts_and_returns_json(self):
        store = InMemoryMetadataClient()
        doc_id = str(uuid.uuid4())
        store.insert_document(DocumentMetadata(
            document_id=doc_id,
            source_type="pdf",
            ingested_at=datetime.now(tz=timezone.utc),
            status="ingested",
        ))
        app = create_metadata_app(store)
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.get(f"/documents/{doc_id}/status")
        assert resp.headers["content-type"].startswith("application/json")
        assert resp.status_code == 200

    def test_rag_query_endpoint_accepts_and_returns_json(self):
        store = InMemoryVectorStore()
        app = create_rag_app(
            vector_store=store,
            embedder_fn=lambda t: [1.0] * 4,
            llm_fn=lambda q, c: "answer",
            similarity_threshold=1.0,
        )
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.post("/query", json={"query": "test"})
        assert resp.headers["content-type"].startswith("application/json")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# 3. Metadata retention >= 90 days
# ---------------------------------------------------------------------------

class TestMetadataRetention:

    def test_retention_constant_is_at_least_90_days(self):
        """The delete_old_documents default retention must be >= 90 days."""
        import inspect
        from ingestion.metadata_client import MetadataClient
        sig = inspect.signature(MetadataClient.delete_old_documents)
        default = sig.parameters["retention_days"].default
        assert default >= 90, f"Retention must be >= 90 days, got {default}"


# ---------------------------------------------------------------------------
# 4. Prometheus /metrics endpoint is mounted on ingestion and RAG apps
# ---------------------------------------------------------------------------

class TestMetricsEndpoint:

    def test_rag_api_metrics_endpoint_exists(self):
        store = InMemoryVectorStore()
        app = create_rag_app(
            vector_store=store,
            embedder_fn=lambda t: [1.0] * 4,
            llm_fn=lambda q, c: "answer",
        )
        client = TestClient(app, raise_server_exceptions=False)
        resp = client.get("/metrics")
        assert resp.status_code == 200
        assert "rag_query_duration_seconds" in resp.text


# ---------------------------------------------------------------------------
# 5. Alerting rule YAML is correctly configured
# ---------------------------------------------------------------------------

class TestAlertingRuleConfiguration:

    def test_alerting_rule_yaml_exists_and_valid(self):
        import yaml
        rules_path = Path("shared/alerting/prometheus_rules.yml")
        assert rules_path.exists()
        parsed = yaml.safe_load(rules_path.read_text())
        assert "groups" in parsed
        rules = parsed["groups"][0]["rules"]
        assert len(rules) > 0
        rule = rules[0]
        assert "expr" in rule
        assert "dlq_messages_total" in rule["expr"]
        assert "0.05" in rule["expr"]


# ---------------------------------------------------------------------------
# 6. pgvector schema defines HNSW index
# ---------------------------------------------------------------------------

class TestPgVectorSchema:

    def test_pgvector_schema_defines_hnsw_index(self):
        """The pgvector adapter schema must define an HNSW index."""
        from shared.vector_store_pgvector import PgVectorAdapter
        import inspect
        source = inspect.getsource(PgVectorAdapter._ensure_schema)
        assert "hnsw" in source.lower(), "HNSW index not found in _ensure_schema"
        assert "vector_cosine_ops" in source, "cosine ops not found in HNSW index definition"
