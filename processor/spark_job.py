"""PySpark Structured Streaming job for the Document Processor.

Consumes JSON messages from the ``raw-documents`` Kafka topic, parses each
document, chunks the extracted text, and publishes chunks to the ``chunks``
Kafka topic.  Unparseable documents are routed to the ``dead-letter-queue``.

Design note
-----------
``process_document`` is a **pure Python** function with no Spark imports so it
can be unit-tested without a Spark installation.  The Spark wiring
(``run_streaming_job`` / ``run_batch_job``) imports PySpark lazily inside the
function body.
"""

from __future__ import annotations

import base64
import json
import os
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from prometheus_client import Counter

from ingestion.kafka_publisher import KafkaPublisher
from ingestion.metadata_client import MetadataClient
from processor.chunker import chunk_text
from processor.dlq_router import route_to_dlq
from processor.parsers.base import ParseError
from processor.parsers.email_parser import parse_email
from processor.parsers.log_parser import parse_log
from processor.parsers.pdf_parser import parse_pdf
from shared.config import PlatformConfig
from shared.logging import StructuredLogger
from shared.models import KafkaChunk

if TYPE_CHECKING:
    pass

# ---------------------------------------------------------------------------
# Prometheus counter
# ---------------------------------------------------------------------------

_PROCESSING_COUNTER = Counter(
    "processing_documents_total",
    "Total documents processed by the Document Processor",
    ["source_type", "status"],
)

# ---------------------------------------------------------------------------
# Topic constants
# ---------------------------------------------------------------------------

CHUNKS_TOPIC = "chunks"
DLQ_TOPIC = "dead-letter-queue"
RAW_DOCUMENTS_TOPIC = "raw-documents"


# ---------------------------------------------------------------------------
# Core processing logic (pure Python — no Spark)
# ---------------------------------------------------------------------------


def process_document(
    raw_msg: dict,
    publisher: KafkaPublisher,
    meta_client: MetadataClient,
    config: PlatformConfig,
    logger: StructuredLogger,
) -> None:
    """Process a single raw document message end-to-end.

    Parameters
    ----------
    raw_msg:
        A dict matching the ``KafkaRawDocument`` schema:
        ``{document_id, source_type, ingested_at, payload}``.
    publisher:
        Kafka publisher used to write chunks and DLQ messages.
    meta_client:
        Metadata Store client for status updates.
    config:
        Platform configuration (chunk_size, chunk_overlap, …).
    logger:
        Structured JSON logger.
    """
    document_id: str = raw_msg.get("document_id", "")
    source_type: str = raw_msg.get("source_type", "")
    payload_b64: str = raw_msg.get("payload", "")

    try:
        # 1. Decode payload from base64
        raw_bytes = base64.b64decode(payload_b64)

        # 2. Dispatch to the appropriate parser
        if source_type == "pdf":
            text = parse_pdf(raw_bytes)

        elif source_type == "email":
            parsed = parse_email(raw_bytes)
            text = (
                f"Subject: {parsed['subject']}\n"
                f"From: {parsed['sender']}\n"
                f"To: {parsed['recipient']}\n"
                f"\n"
                f"{parsed['body']}"
            )

        elif source_type == "log":
            records = parse_log(raw_bytes)
            text = "\n".join(
                f"{r['timestamp']} {r['severity']} {r['message']}" for r in records
            )

        else:
            raise ParseError(f"Unsupported source_type: {source_type!r}")

        # 3. Chunk the extracted text
        chunks = chunk_text(
            text,
            document_id=document_id,
            source_type=source_type,
            max_tokens=config.chunk_size,
            overlap_tokens=config.chunk_overlap,
        )

        # 4. Publish each chunk to the chunks topic
        now = datetime.now(tz=timezone.utc)
        for chunk in chunks:
            kafka_chunk = KafkaChunk(
                document_id=chunk.document_id,
                chunk_index=chunk.chunk_index,
                source_type=chunk.source_type,  # type: ignore[arg-type]
                text=chunk.text,
                token_count=chunk.token_count,
                created_at=now,
            )
            publisher.publish(
                topic=CHUNKS_TOPIC,
                key=document_id,
                value_dict=kafka_chunk.model_dump(mode="json"),
            )

        # 5. Update metadata status to "parsed"
        meta_client.update_status(
            document_id,
            "parsed",
            chunk_count=len(chunks),
        )

        # 7. Prometheus counter — success
        _PROCESSING_COUNTER.labels(source_type=source_type, status="success").inc()

        # 8. Structured log entry
        logger.emit(
            document_id=document_id,
            stage="parsed",
            outcome="success",
            source_type=source_type,
            chunk_count=len(chunks),
        )

    except ParseError as exc:
        # 6. Route to DLQ and record failure in metadata
        route_to_dlq(
            publisher=publisher,
            document_id=document_id,
            source_type=source_type,
            original_message=raw_msg,
            error_type=type(exc).__name__,
            error_message=str(exc),
            stage="parsing",
        )
        meta_client.update_status(
            document_id,
            "failed",
            failure_reason=str(exc),
            failure_stage="parsing",
        )

        # 7. Prometheus counter — failure
        _PROCESSING_COUNTER.labels(source_type=source_type, status="failure").inc()

        # 8. Structured log entry
        logger.emit(
            document_id=document_id,
            stage="failed",
            outcome="failure",
            error=str(exc),
            source_type=source_type,
        )


# ---------------------------------------------------------------------------
# Spark wiring (lazy imports — not needed for unit tests)
# ---------------------------------------------------------------------------


def create_spark_session(app_name: str = "DocumentProcessor"):
    """Create and return a configured SparkSession."""
    from pyspark.sql import SparkSession  # noqa: PLC0415

    return (
        SparkSession.builder.appName(app_name)
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )


def run_streaming_job(config: PlatformConfig) -> None:
    """Start the Structured Streaming job (blocking).

    Reads JSON messages from the ``raw-documents`` Kafka topic and processes
    each micro-batch via ``process_document``.
    """
    from pyspark.sql import functions as F  # noqa: PLC0415
    from pyspark.sql.types import StringType  # noqa: PLC0415

    spark = create_spark_session()
    publisher = KafkaPublisher.from_bootstrap_servers(config.kafka_bootstrap_servers)
    meta_client = MetadataClient.from_dsn(config.metadata_db_url)
    logger = StructuredLogger(service="processor")

    raw_stream = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", config.kafka_bootstrap_servers)
        .option("subscribe", RAW_DOCUMENTS_TOPIC)
        .option("startingOffsets", "latest")
        .load()
    )

    def process_batch(batch_df, batch_id):  # noqa: ANN001
        rows = batch_df.select(
            F.col("value").cast(StringType())
        ).collect()
        for row in rows:
            try:
                msg = json.loads(row["value"])
            except (json.JSONDecodeError, TypeError):
                continue
            process_document(msg, publisher, meta_client, config, logger)

    query = (
        raw_stream.writeStream.foreachBatch(process_batch)
        .option("checkpointLocation", "/tmp/spark-checkpoints/document-processor")
        .start()
    )
    query.awaitTermination()


def run_batch_job(config: PlatformConfig, input_path: str) -> None:
    """Run a one-shot batch job reading from a file path (for scheduled runs).

    Parameters
    ----------
    config:
        Platform configuration.
    input_path:
        Path to a directory or file containing newline-delimited JSON records
        matching the ``KafkaRawDocument`` schema.
    """
    from pyspark.sql import functions as F  # noqa: PLC0415
    from pyspark.sql.types import StringType  # noqa: PLC0415

    spark = create_spark_session()
    publisher = KafkaPublisher.from_bootstrap_servers(config.kafka_bootstrap_servers)
    meta_client = MetadataClient.from_dsn(config.metadata_db_url)
    logger = StructuredLogger(service="processor")

    batch_df = spark.read.text(input_path)
    rows = batch_df.select(F.col("value").cast(StringType())).collect()
    for row in rows:
        try:
            msg = json.loads(row["value"])
        except (json.JSONDecodeError, TypeError):
            continue
        process_document(msg, publisher, meta_client, config, logger)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point: reads ``PROCESSOR_MODE`` and dispatches accordingly."""
    config = PlatformConfig.from_env()
    mode = os.environ.get("PROCESSOR_MODE", "streaming").lower()
    if mode == "batch":
        input_path = os.environ.get("BATCH_INPUT_PATH", "/data/raw-documents")
        run_batch_job(config, input_path)
    else:
        run_streaming_job(config)


if __name__ == "__main__":
    main()
