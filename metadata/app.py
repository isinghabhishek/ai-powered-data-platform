"""Metadata Service — FastAPI application.

Exposes ``GET /documents/{document_id}/status`` which returns the current
processing status and metadata for a given document.

Use ``create_app(meta_client)`` to obtain a configured ``FastAPI`` instance
so the app can be tested without a real database.
"""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from ingestion.metadata_client import MetadataClient
from shared.models import DocumentMetadata


def create_app(meta_client: MetadataClient) -> FastAPI:
    """Application factory — returns a configured FastAPI instance."""

    app = FastAPI(title="Metadata Service")

    @app.get("/documents/{document_id}/status")
    def get_document_status(document_id: str) -> JSONResponse:
        """Return the current processing status and metadata for a document."""
        record = meta_client.get_document(document_id)
        if record is None:
            return JSONResponse(
                status_code=404,
                content={"error": f"Document '{document_id}' not found"},
            )
        return JSONResponse(
            status_code=200,
            content={
                "document_id": record.document_id,
                "source_type": record.source_type,
                "ingested_at": record.ingested_at.isoformat() if record.ingested_at else None,
                "status": record.status,
                "chunk_count": record.chunk_count,
                "failure_reason": record.failure_reason,
                "failure_stage": record.failure_stage,
                "updated_at": record.updated_at.isoformat() if record.updated_at else None,
            },
        )

    return app
