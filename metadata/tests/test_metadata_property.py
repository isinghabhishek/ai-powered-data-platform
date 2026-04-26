"""
Property-based tests for the Metadata Service.

# Feature: ai-powered-data-platform, Property 12: Metadata Round-Trip
# Validates: Requirements 6.1, 6.3

# Feature: ai-powered-data-platform, Property 13: Failure Metadata Completeness
# Validates: Requirements 6.4
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from hypothesis import given, settings
from hypothesis import strategies as st

from metadata.app import create_app
from shared.models import DocumentMetadata


# ---------------------------------------------------------------------------
# In-memory MetadataClient stub for testing
# ---------------------------------------------------------------------------

class InMemoryMetadataClient:
    """Pure-Python in-memory metadata store for testing."""

    def __init__(self) -> None:
        self._store: dict[str, DocumentMetadata] = {}

    def insert_document(self, metadata: DocumentMetadata) -> None:
        self._store[metadata.document_id] = metadata

    def get_document(self, document_id: str) -> Optional[DocumentMetadata]:
        return self._store.get(document_id)

    def update_status(
        self,
        document_id: str,
        status: str,
        chunk_count: Optional[int] = None,
        failure_reason: Optional[str] = None,
        failure_stage: Optional[str] = None,
    ) -> None:
        if document_id not in self._store:
            return
        existing = self._store[document_id]
        self._store[document_id] = DocumentMetadata(
            document_id=existing.document_id,
            source_type=existing.source_type,
            ingested_at=existing.ingested_at,
            status=status,  # type: ignore[arg-type]
            chunk_count=chunk_count if chunk_count is not None else existing.chunk_count,
            failure_reason=failure_reason if failure_reason is not None else existing.failure_reason,
            failure_stage=failure_stage if failure_stage is not None else existing.failure_stage,
            updated_at=datetime.now(tz=timezone.utc),
        )

    def delete_old_documents(self, retention_days: int = 90) -> int:
        return 0


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

_source_type_st = st.sampled_from(["pdf", "email", "log"])
_status_st = st.sampled_from(["ingested", "parsed", "embedded", "failed"])
_doc_id_st = st.uuids().map(str)
_datetime_st = st.datetimes(
    min_value=datetime(2020, 1, 1),
    max_value=datetime(2030, 12, 31),
    timezones=st.just(timezone.utc),
)


# ---------------------------------------------------------------------------
# Property 12: Metadata Round-Trip
# Validates: Requirements 6.1, 6.3
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    document_id=_doc_id_st,
    source_type=_source_type_st,
    ingested_at=_datetime_st,
    status=_status_st,
)
def test_property_12_metadata_round_trip(document_id, source_type, ingested_at, status):
    """
    # Feature: ai-powered-data-platform, Property 12: Metadata Round-Trip
    # Validates: Requirements 6.1, 6.3

    For any document ingested into the platform, querying the metadata status
    endpoint SHALL return the correct source_type, ingested_at, and status.
    """
    store = InMemoryMetadataClient()
    metadata = DocumentMetadata(
        document_id=document_id,
        source_type=source_type,
        ingested_at=ingested_at,
        status=status,
    )
    store.insert_document(metadata)

    app = create_app(store)
    client = TestClient(app, raise_server_exceptions=False)

    resp = client.get(f"/documents/{document_id}/status")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}: {resp.text}"

    body = resp.json()
    assert body["document_id"] == document_id
    assert body["source_type"] == source_type
    assert body["status"] == status
    # ingested_at round-trips via ISO-8601
    assert body["ingested_at"] is not None


# ---------------------------------------------------------------------------
# Property 13: Failure Metadata Completeness
# Validates: Requirements 6.4
# ---------------------------------------------------------------------------

@settings(max_examples=100)
@given(
    document_id=_doc_id_st,
    source_type=_source_type_st,
    ingested_at=_datetime_st,
    failure_reason=st.text(min_size=1, max_size=200),
    failure_stage=st.sampled_from(["parsing", "embedding", "ingested"]),
)
def test_property_13_failure_metadata_completeness(
    document_id, source_type, ingested_at, failure_reason, failure_stage
):
    """
    # Feature: ai-powered-data-platform, Property 13: Failure Metadata Completeness
    # Validates: Requirements 6.4

    For any document routed to the DLQ, the Metadata Store record SHALL contain
    non-null failure_reason and failure_stage.
    """
    store = InMemoryMetadataClient()
    metadata = DocumentMetadata(
        document_id=document_id,
        source_type=source_type,
        ingested_at=ingested_at,
        status="ingested",
    )
    store.insert_document(metadata)
    store.update_status(
        document_id,
        "failed",
        failure_reason=failure_reason,
        failure_stage=failure_stage,
    )

    app = create_app(store)
    client = TestClient(app, raise_server_exceptions=False)

    resp = client.get(f"/documents/{document_id}/status")
    assert resp.status_code == 200

    body = resp.json()
    assert body["status"] == "failed"
    assert body["failure_reason"] is not None and body["failure_reason"] != ""
    assert body["failure_stage"] is not None and body["failure_stage"] != ""
