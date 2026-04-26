"""Ingestion Service — FastAPI application.

Exposes ``POST /ingest`` which accepts multipart/form-data, validates the
payload, publishes to Kafka, writes initial metadata, and returns HTTP 202.

Use ``create_app(config)`` to obtain a configured ``FastAPI`` instance.
Kafka publisher and metadata client are injected via FastAPI ``Depends``
so they can be replaced with test doubles in unit tests.
"""

from __future__ import annotations

import base64
import uuid
from datetime import datetime, timezone
from typing import Annotated, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from prometheus_client import Counter, make_asgi_app

from shared.config import PlatformConfig
from shared.logging import get_logger
from shared.models import DocumentMetadata, KafkaRawDocument, SourceType
from ingestion.kafka_publisher import KafkaPublishError, KafkaPublisher
from ingestion.metadata_client import MetadataClient

# ---------------------------------------------------------------------------
# Prometheus metrics
# ---------------------------------------------------------------------------
_ingestion_counter = Counter(
    "ingestion_documents_total",
    "Total documents received by the Ingestion Service",
    ["source_type"],
)

# ---------------------------------------------------------------------------
# Valid source types
# ---------------------------------------------------------------------------
_VALID_SOURCE_TYPES = {"pdf", "email", "log"}
_MAX_BYTES = 50 * 1024 * 1024  # 50 MB


def create_app(config: PlatformConfig) -> FastAPI:
    """Application factory — returns a configured FastAPI instance."""

    app = FastAPI(title="Ingestion Service")
    logger = get_logger("ingestion")

    # ------------------------------------------------------------------
    # Dependency providers (can be overridden in tests via app.dependency_overrides)
    # ------------------------------------------------------------------

    def get_kafka_publisher() -> KafkaPublisher:
        return KafkaPublisher.from_bootstrap_servers(config.kafka_bootstrap_servers)

    def get_metadata_client() -> MetadataClient:
        return MetadataClient.from_dsn(config.metadata_db_url)

    # ------------------------------------------------------------------
    # Mount Prometheus /metrics endpoint
    # ------------------------------------------------------------------
    metrics_app = make_asgi_app()
    app.mount("/metrics", metrics_app)

    # ------------------------------------------------------------------
    # POST /ingest
    # ------------------------------------------------------------------

    @app.post("/ingest", status_code=202)
    async def ingest(
        source_type: Annotated[str, Form()],
        file: Annotated[Optional[UploadFile], File()] = None,
        payload: Annotated[Optional[str], Form()] = None,
        publisher: KafkaPublisher = Depends(get_kafka_publisher),
        meta_client: MetadataClient = Depends(get_metadata_client),
    ) -> JSONResponse:
        # --- Validate source_type ---
        if source_type not in _VALID_SOURCE_TYPES:
            return JSONResponse(
                status_code=400,
                content={"error": "Invalid source_type. Must be one of: pdf, email, log"},
            )

        # --- Read raw bytes ---
        if file is not None:
            raw_bytes = await file.read()
        elif payload is not None:
            raw_bytes = payload.encode()
        else:
            return JSONResponse(
                status_code=400,
                content={"error": "Either 'file' or 'payload' must be provided"},
            )

        # --- Validate size ---
        if len(raw_bytes) > _MAX_BYTES:
            return JSONResponse(
                status_code=413,
                content={"error": "Document exceeds 50 MB limit"},
            )

        # --- Build message ---
        document_id = str(uuid.uuid4())
        now = datetime.now(tz=timezone.utc)

        kafka_msg = KafkaRawDocument(
            document_id=document_id,
            source_type=source_type,  # type: ignore[arg-type]
            ingested_at=now,
            payload=base64.b64encode(raw_bytes).decode(),
        )

        # --- Publish to Kafka (with retry) ---
        try:
            publisher.publish(
                topic="raw-documents",
                key=document_id,
                value_dict=kafka_msg.model_dump(mode="json"),
            )
        except KafkaPublishError:
            logger.emit(
                document_id=document_id,
                stage="ingested",
                outcome="failure",
                error="Kafka unavailable after 3 retries",
            )
            return JSONResponse(
                status_code=503,
                content={"error": "Kafka unavailable after 3 retries"},
            )

        # --- Write initial metadata ---
        metadata = DocumentMetadata(
            document_id=document_id,
            source_type=source_type,  # type: ignore[arg-type]
            ingested_at=now,
            status="ingested",
        )
        meta_client.insert_document(metadata)

        # --- Metrics + structured log ---
        _ingestion_counter.labels(source_type=source_type).inc()
        logger.emit(
            document_id=document_id,
            stage="ingested",
            outcome="success",
        )

        return JSONResponse(
            status_code=202,
            content={"document_id": document_id, "status": "ingested"},
        )

    return app
