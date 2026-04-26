"""Dead-Letter Queue router for the Document Processor.

Builds a :class:`~shared.models.DLQEnvelope` and publishes it to the
``dead-letter-queue`` Kafka topic via a :class:`~ingestion.kafka_publisher.KafkaPublisher`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from shared.models import DLQEnvelope, PipelineStage
from ingestion.kafka_publisher import KafkaPublisher

DLQ_TOPIC = "dead-letter-queue"


def route_to_dlq(
    publisher: KafkaPublisher,
    document_id: str,
    source_type: str,
    original_message: dict[str, Any],
    error_type: str,
    error_message: str,
    stage: PipelineStage,
) -> None:
    """Build a :class:`DLQEnvelope` and publish it to the DLQ topic.

    Parameters
    ----------
    publisher:
        A :class:`~ingestion.kafka_publisher.KafkaPublisher` instance.
    document_id:
        The UUID of the document that failed processing.
    source_type:
        The source type of the document (``pdf``, ``email``, or ``log``).
    original_message:
        The original Kafka message dict that could not be processed.
    error_type:
        Short error class name (e.g. ``"ParseError"``).
    error_message:
        Human-readable description of the failure.
    stage:
        The pipeline stage at which the failure occurred.
    """
    envelope = DLQEnvelope(
        original_message=original_message,
        error_type=error_type,
        error_message=error_message,
        stage=stage,
        failed_at=datetime.now(tz=timezone.utc),
        attempt_count=1,
    )
    publisher.publish(
        topic=DLQ_TOPIC,
        key=document_id,
        value_dict=envelope.model_dump(mode="json"),
    )
