"""Shared Pydantic data models used across all pipeline services.

These models define the canonical shapes for Kafka messages, database records,
and inter-service data transfer objects.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


SourceType = Literal["pdf", "email", "log"]
PipelineStatus = Literal["ingested", "parsed", "embedded", "failed"]
PipelineStage = Literal["ingested", "parsed", "chunked", "embedded", "failed", "parsing", "embedding"]


class KafkaRawDocument(BaseModel):
    """Message published to the ``raw-documents`` Kafka topic."""

    document_id: str = Field(..., description="UUID assigned by the Ingestion Service")
    source_type: SourceType
    ingested_at: datetime
    payload: str = Field(..., description="Base64-encoded raw document bytes")


class KafkaChunk(BaseModel):
    """Message published to the ``chunks`` Kafka topic."""

    document_id: str
    chunk_index: int = Field(..., ge=0)
    source_type: SourceType
    text: str
    token_count: int = Field(..., ge=1)
    created_at: datetime


class ChunkRecord(BaseModel):
    """Record written to the Vector Store by the Embedding Service."""

    document_id: str
    chunk_index: int = Field(..., ge=0)
    source_type: SourceType
    ingested_at: datetime
    chunk_text: str
    embedding_vector: list[float] = Field(default_factory=list)


class DocumentMetadata(BaseModel):
    """Row in the ``documents`` table of the Metadata Store."""

    document_id: str
    source_type: SourceType
    ingested_at: datetime
    status: PipelineStatus = "ingested"
    chunk_count: Optional[int] = None
    failure_reason: Optional[str] = None
    failure_stage: Optional[str] = None
    updated_at: Optional[datetime] = None


class DLQEnvelope(BaseModel):
    """Wrapper for messages routed to the ``dead-letter-queue`` Kafka topic."""

    original_message: dict[str, Any]
    error_type: str
    error_message: str
    stage: PipelineStage
    failed_at: datetime
    attempt_count: int = 1
