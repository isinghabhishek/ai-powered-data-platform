"""Unit tests for the Metadata Service."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from metadata.app import create_app
from metadata.tests.test_metadata_property import InMemoryMetadataClient
from shared.models import DocumentMetadata

_BASE_DT = datetime(2024, 6, 1, tzinfo=timezone.utc)


def _make_client(docs: list[DocumentMetadata] | None = None) -> TestClient:
    store = InMemoryMetadataClient()
    for doc in (docs or []):
        store.insert_document(doc)
    return TestClient(create_app(store), raise_server_exceptions=False)


def _doc(
    document_id: str = "doc-1",
    source_type: str = "pdf",
    status: str = "ingested",
    chunk_count: int | None = None,
    failure_reason: str | None = None,
    failure_stage: str | None = None,
) -> DocumentMetadata:
    return DocumentMetadata(
        document_id=document_id,
        source_type=source_type,
        ingested_at=_BASE_DT,
        status=status,
        chunk_count=chunk_count,
        failure_reason=failure_reason,
        failure_stage=failure_stage,
    )


class TestGetDocumentStatus:

    def test_returns_200_for_existing_document(self):
        client = _make_client([_doc()])
        resp = client.get("/documents/doc-1/status")
        assert resp.status_code == 200

    def test_returns_404_for_missing_document(self):
        client = _make_client()
        resp = client.get("/documents/nonexistent/status")
        assert resp.status_code == 404
        assert "not found" in resp.json()["error"].lower()

    def test_response_contains_correct_document_id(self):
        client = _make_client([_doc(document_id="my-doc-123")])
        body = client.get("/documents/my-doc-123/status").json()
        assert body["document_id"] == "my-doc-123"

    def test_response_contains_correct_source_type(self):
        for src in ("pdf", "email", "log"):
            client = _make_client([_doc(document_id="d", source_type=src)])
            body = client.get("/documents/d/status").json()
            assert body["source_type"] == src

    def test_response_contains_correct_status(self):
        for status in ("ingested", "parsed", "embedded", "failed"):
            client = _make_client([_doc(document_id="d", status=status)])
            body = client.get("/documents/d/status").json()
            assert body["status"] == status

    def test_response_contains_chunk_count(self):
        client = _make_client([_doc(chunk_count=42)])
        body = client.get("/documents/doc-1/status").json()
        assert body["chunk_count"] == 42

    def test_failed_document_has_failure_fields(self):
        client = _make_client([_doc(
            status="failed",
            failure_reason="corrupt PDF",
            failure_stage="parsing",
        )])
        body = client.get("/documents/doc-1/status").json()
        assert body["failure_reason"] == "corrupt PDF"
        assert body["failure_stage"] == "parsing"

    def test_ingested_at_is_iso8601_string(self):
        client = _make_client([_doc()])
        body = client.get("/documents/doc-1/status").json()
        assert isinstance(body["ingested_at"], str)
        # Should be parseable as ISO-8601
        datetime.fromisoformat(body["ingested_at"])

    def test_response_is_json(self):
        client = _make_client([_doc()])
        resp = client.get("/documents/doc-1/status")
        assert resp.headers["content-type"].startswith("application/json")
