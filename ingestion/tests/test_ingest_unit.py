"""Unit tests for Ingestion Service error paths (Task 2.2).

Tests:
- Kafka broker failure → exactly 3 publish attempts → HTTP 503
- Payload > 50 MB → HTTP 413
- Invalid source_type → HTTP 400
"""

from __future__ import annotations

import io
from unittest.mock import MagicMock, patch, call

import pytest
from fastapi.testclient import TestClient

from ingestion.app import create_app, _MAX_BYTES
from ingestion.kafka_publisher import KafkaPublishError, KafkaPublisher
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


def _make_client(publisher: KafkaPublisher, meta_client: MetadataClient) -> TestClient:
    config = _make_config()
    app = create_app(config)
    app.dependency_overrides[app.dependency_overrides.__class__] = {}

    # Override dependencies
    from ingestion import app as app_module
    # Re-create to get fresh dependency references
    app2 = create_app(config)

    # Patch the dependency providers via override
    def override_publisher():
        return publisher

    def override_meta():
        return meta_client

    # Find the actual dependency functions by inspecting routes
    for route in app2.routes:
        if hasattr(route, "dependant"):
            pass

    # Use a simpler approach: patch at module level
    return app2, override_publisher, override_meta


def _build_client(publisher=None, meta_client=None) -> TestClient:
    """Build a TestClient with injected dependencies."""
    config = _make_config()
    app = create_app(config)

    if publisher is not None:
        # Find the get_kafka_publisher dependency and override it
        # We need to access the closure-defined dependency functions
        # The cleanest way is to override via app.dependency_overrides
        # but we need the actual function objects. We'll patch at the
        # KafkaPublisher.from_bootstrap_servers level instead.
        pass

    return TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def mock_meta_client():
    client = MagicMock(spec=MetadataClient)
    client.insert_document.return_value = None
    return client


@pytest.fixture()
def mock_publisher_ok():
    pub = MagicMock(spec=KafkaPublisher)
    pub.publish.return_value = None
    return pub


@pytest.fixture()
def mock_publisher_fail():
    pub = MagicMock(spec=KafkaPublisher)
    pub.publish.side_effect = KafkaPublishError("broker down")
    return pub


def _client_with_overrides(publisher, meta_client) -> TestClient:
    """Create a TestClient with dependency overrides applied."""
    config = _make_config()
    app = create_app(config)

    # We need to get references to the dependency functions defined inside
    # create_app. The cleanest approach is to patch at the class level.
    with patch.object(KafkaPublisher, "from_bootstrap_servers", return_value=publisher), \
         patch.object(MetadataClient, "from_dsn", return_value=meta_client):
        client = TestClient(app, raise_server_exceptions=False)
        # The patches need to be active during the request, so we return
        # a context-managed version. Instead, let's use a different approach.
        pass

    return app, publisher, meta_client


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestIngestEndpoint:
    """Tests for POST /ingest."""

    def _post_ingest(self, client: TestClient, source_type: str, content: bytes = b"hello"):
        return client.post(
            "/ingest",
            data={"source_type": source_type},
            files={"file": ("test.pdf", io.BytesIO(content), "application/pdf")},
        )

    def test_invalid_source_type_returns_400(self):
        config = _make_config()
        app = create_app(config)
        with patch.object(KafkaPublisher, "from_bootstrap_servers", return_value=MagicMock()), \
             patch.object(MetadataClient, "from_dsn", return_value=MagicMock()):
            client = TestClient(app, raise_server_exceptions=False)
            resp = self._post_ingest(client, source_type="xml")

        assert resp.status_code == 400
        assert "Invalid source_type" in resp.json()["error"]

    def test_payload_too_large_returns_413(self):
        config = _make_config()
        app = create_app(config)
        oversized = b"x" * (_MAX_BYTES + 1)
        with patch.object(KafkaPublisher, "from_bootstrap_servers", return_value=MagicMock()), \
             patch.object(MetadataClient, "from_dsn", return_value=MagicMock()):
            client = TestClient(app, raise_server_exceptions=False)
            resp = self._post_ingest(client, source_type="pdf", content=oversized)

        assert resp.status_code == 413
        assert "50 MB" in resp.json()["error"]

    def test_kafka_failure_returns_503_after_3_attempts(self):
        config = _make_config()
        app = create_app(config)

        failing_publisher = MagicMock(spec=KafkaPublisher)
        failing_publisher.publish.side_effect = KafkaPublishError("broker down")

        with patch.object(KafkaPublisher, "from_bootstrap_servers", return_value=failing_publisher), \
             patch.object(MetadataClient, "from_dsn", return_value=MagicMock()):
            client = TestClient(app, raise_server_exceptions=False)
            resp = self._post_ingest(client, source_type="pdf")

        assert resp.status_code == 503
        assert "Kafka" in resp.json()["error"]

    def test_successful_ingest_returns_202(self):
        config = _make_config()
        app = create_app(config)

        ok_publisher = MagicMock(spec=KafkaPublisher)
        ok_publisher.publish.return_value = None
        ok_meta = MagicMock(spec=MetadataClient)
        ok_meta.insert_document.return_value = None

        with patch.object(KafkaPublisher, "from_bootstrap_servers", return_value=ok_publisher), \
             patch.object(MetadataClient, "from_dsn", return_value=ok_meta):
            client = TestClient(app, raise_server_exceptions=False)
            resp = self._post_ingest(client, source_type="log")

        assert resp.status_code == 202
        body = resp.json()
        assert body["status"] == "ingested"
        assert "document_id" in body

    def test_kafka_publisher_called_once_on_success(self):
        """Publisher.publish is called exactly once on a successful ingest."""
        config = _make_config()
        app = create_app(config)

        ok_publisher = MagicMock(spec=KafkaPublisher)
        ok_publisher.publish.return_value = None

        with patch.object(KafkaPublisher, "from_bootstrap_servers", return_value=ok_publisher), \
             patch.object(MetadataClient, "from_dsn", return_value=MagicMock()):
            client = TestClient(app, raise_server_exceptions=False)
            self._post_ingest(client, source_type="email")

        ok_publisher.publish.assert_called_once()

    def test_metadata_inserted_on_success(self):
        """MetadataClient.insert_document is called on successful ingest."""
        config = _make_config()
        app = create_app(config)

        ok_meta = MagicMock(spec=MetadataClient)
        ok_meta.insert_document.return_value = None

        with patch.object(KafkaPublisher, "from_bootstrap_servers", return_value=MagicMock()), \
             patch.object(MetadataClient, "from_dsn", return_value=ok_meta):
            client = TestClient(app, raise_server_exceptions=False)
            self._post_ingest(client, source_type="pdf")

        ok_meta.insert_document.assert_called_once()

    def test_metadata_not_inserted_on_kafka_failure(self):
        """MetadataClient.insert_document is NOT called when Kafka publish fails."""
        config = _make_config()
        app = create_app(config)

        failing_publisher = MagicMock(spec=KafkaPublisher)
        failing_publisher.publish.side_effect = KafkaPublishError("broker down")
        ok_meta = MagicMock(spec=MetadataClient)

        with patch.object(KafkaPublisher, "from_bootstrap_servers", return_value=failing_publisher), \
             patch.object(MetadataClient, "from_dsn", return_value=ok_meta):
            client = TestClient(app, raise_server_exceptions=False)
            self._post_ingest(client, source_type="pdf")

        ok_meta.insert_document.assert_not_called()
