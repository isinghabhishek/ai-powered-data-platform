"""Embedding Service — processes chunk messages end-to-end.

The ``process_chunk`` function is pure Python with no Kafka imports at the
top level, making it fully testable without a running Kafka broker.

``run_service`` wires up a real Kafka consumer and drives the processing loop.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable

from prometheus_client import Counter

from embedding.embedder import EmbeddingError
from processor.dlq_router import route_to_dlq
from shared.models import ChunkRecord

_EMBEDDING_COUNTER = Counter(
    "embedding_chunks_total",
    "Total chunks processed by the Embedding Service",
    ["status"],
)


def process_chunk(
    chunk_msg: dict,
    embedder_fn: Callable[[str], list[float]],
    vector_store,          # VectorStoreAdapter
    meta_client,           # MetadataClient
    publisher,             # KafkaPublisher (for DLQ)
    logger,                # StructuredLogger
    chunk_counts: dict,    # {document_id: {"total": int, "done": int}} — mutable, shared state
) -> None:
    """Process a single chunk message end-to-end."""
    document_id: str = chunk_msg["document_id"]
    chunk_index: int = chunk_msg["chunk_index"]
    source_type: str = chunk_msg["source_type"]
    text: str = chunk_msg["text"]
    created_at = chunk_msg.get("created_at", datetime.now(tz=timezone.utc))

    if isinstance(created_at, str):
        from datetime import datetime as _dt
        created_at = _dt.fromisoformat(created_at)

    # --- Generate embedding ---
    try:
        embedding_vector = embedder_fn(text)
    except EmbeddingError as exc:
        _EMBEDDING_COUNTER.labels(status="failure").inc()
        route_to_dlq(
            publisher=publisher,
            document_id=document_id,
            source_type=source_type,
            original_message=chunk_msg,
            error_type=type(exc).__name__,
            error_message=str(exc),
            stage="embedding",
        )
        logger.emit(
            document_id=document_id,
            chunk_index=chunk_index,
            stage="embedded",
            outcome="failure",
            error=str(exc),
        )
        return

    # --- Build ChunkRecord and upsert into Vector Store ---
    chunk_record = ChunkRecord(
        document_id=document_id,
        chunk_index=chunk_index,
        source_type=source_type,
        ingested_at=created_at,
        chunk_text=text,
        embedding_vector=embedding_vector,
    )

    try:
        vector_store.upsert(chunk_record)
    except Exception as exc:  # noqa: BLE001 — first retry
        try:
            vector_store.upsert(chunk_record)
        except Exception as exc2:  # noqa: BLE001 — route to DLQ
            _EMBEDDING_COUNTER.labels(status="failure").inc()
            route_to_dlq(
                publisher=publisher,
                document_id=document_id,
                source_type=source_type,
                original_message=chunk_msg,
                error_type=type(exc2).__name__,
                error_message=str(exc2),
                stage="embedding",
            )
            logger.emit(
                document_id=document_id,
                chunk_index=chunk_index,
                stage="embedded",
                outcome="failure",
                error=str(exc2),
            )
            return

    # --- Track per-document chunk completion ---
    if document_id not in chunk_counts:
        chunk_counts[document_id] = {"total": chunk_msg.get("total_chunks", 1), "done": 0}
    chunk_counts[document_id]["done"] += 1

    if chunk_counts[document_id]["done"] >= chunk_counts[document_id]["total"]:
        meta_client.update_status(document_id, "embedded")

    _EMBEDDING_COUNTER.labels(status="success").inc()
    logger.emit(
        document_id=document_id,
        chunk_index=chunk_index,
        stage="embedded",
        outcome="success",
    )


def run_service(config) -> None:  # config: PlatformConfig
    """Start the Kafka consumer loop for the Embedding Service."""
    from confluent_kafka import Consumer  # lazy import — keeps module testable

    from embedding.embedder import generate_embedding
    from ingestion.kafka_publisher import KafkaPublisher
    from ingestion.metadata_client import MetadataClient
    from shared.config import PlatformConfig
    from shared.logging import get_logger
    from shared.vector_store import get_vector_store

    logger = get_logger("embedding")
    vector_store = get_vector_store(config.vector_store_backend, config.vector_store_url)
    meta_client = MetadataClient.from_dsn(config.metadata_db_url)

    from confluent_kafka import Producer
    producer = Producer({"bootstrap.servers": config.kafka_bootstrap_servers})
    publisher = KafkaPublisher(producer)

    def embedder_fn(text: str) -> list[float]:
        return generate_embedding(
            text=text,
            model=config.embedding_model,
            api_key=config.llm_api_key,
        )

    consumer = Consumer(
        {
            "bootstrap.servers": config.kafka_bootstrap_servers,
            "group.id": "embedding-service",
            "auto.offset.reset": "earliest",
        }
    )
    consumer.subscribe(["chunks"])

    chunk_counts: dict = {}

    try:
        while True:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                logger.emit(
                    document_id="unknown",
                    stage="embedded",
                    outcome="failure",
                    error=str(msg.error()),
                )
                continue

            import json
            chunk_msg = json.loads(msg.value().decode())
            process_chunk(
                chunk_msg=chunk_msg,
                embedder_fn=embedder_fn,
                vector_store=vector_store,
                meta_client=meta_client,
                publisher=publisher,
                logger=logger,
                chunk_counts=chunk_counts,
            )
    finally:
        consumer.close()
