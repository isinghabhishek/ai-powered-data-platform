"""Property test for Document ID Uniqueness and Source-Type Tagging (Task 2.1).

# Feature: ai-powered-data-platform, Property 1: Document ID Uniqueness and Source-Type Tagging

**Property 1: Document ID Uniqueness and Source-Type Tagging**
**Validates: Requirements 1.4**

For any batch of documents submitted to the Ingestion Service, every published
Kafka message SHALL have a non-empty ``document_id`` that is unique across the
batch, and a ``source_type`` field that matches the submitted document type.
"""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from ingestion.app import create_app
from ingestion.kafka_publisher import KafkaPublisher
from ingestion.metadata_client import MetadataClient
from shared.config import PlatformConfig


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


_VALID_SOURCE_TYPES = ["pdf", "email", "log"]


# ---------------------------------------------------------------------------
# Property 1: Document ID Uniqueness and Source-Type Tagging
# ---------------------------------------------------------------------------

@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(
    payloads=st.lists(
        st.tuples(
            st.binary(min_size=1, max_size=1024),
            st.sampled_from(_VALID_SOURCE_TYPES),
        ),
        min_size=1,
        max_size=20,
    )
)
def test_document_id_uniqueness_and_source_type_tagging(payloads):
    """Every published Kafka message has a unique non-empty document_id and
    a source_type matching the submitted document type.

    # Feature: ai-powered-data-platform, Property 1: Document ID Uniqueness and Source-Type Tagging
    """
    config = _make_config()
    app = create_app(config)

    captured_publishes: list[dict] = []

    def fake_publish(topic, key, value_dict):
        captured_publishes.append({"key": key, "value": value_dict})

    mock_publisher = MagicMock(spec=KafkaPublisher)
    mock_publisher.publish.side_effect = fake_publish
    mock_meta = MagicMock(spec=MetadataClient)
    mock_meta.insert_document.return_value = None

    with patch.object(KafkaPublisher, "from_bootstrap_servers", return_value=mock_publisher), \
         patch.object(MetadataClient, "from_dsn", return_value=mock_meta):
        client = TestClient(app, raise_server_exceptions=False)

        responses = []
        for raw_bytes, source_type in payloads:
            resp = client.post(
                "/ingest",
                data={"source_type": source_type},
                files={"file": ("doc", io.BytesIO(raw_bytes), "application/octet-stream")},
            )
            responses.append((resp, source_type))

    # All requests should succeed
    for resp, source_type in responses:
        assert resp.status_code == 202, f"Expected 202, got {resp.status_code}: {resp.text}"

    # Collect all published messages
    assert len(captured_publishes) == len(payloads), (
        f"Expected {len(payloads)} published messages, got {len(captured_publishes)}"
    )

    # Property: every document_id is non-empty
    document_ids = []
    for i, (publish, (_, expected_source_type)) in enumerate(zip(captured_publishes, payloads)):
        msg = publish["value"]
        doc_id = msg.get("document_id", "")
        assert doc_id, f"Message {i} has empty document_id"
        document_ids.append(doc_id)

        # Property: source_type matches the submitted type
        assert msg["source_type"] == expected_source_type, (
            f"Message {i}: expected source_type={expected_source_type!r}, "
            f"got {msg['source_type']!r}"
        )

    # Property: all document_ids are unique across the batch
    assert len(document_ids) == len(set(document_ids)), (
        f"Duplicate document_ids found: {document_ids}"
    )
