"""Centralised Prometheus metric definitions for the AI-Powered Data Platform.

All services import their counters/histograms from here so metric names and
label sets are consistent across the codebase.

Uses a lazy singleton pattern to avoid duplicate registration errors when
multiple modules are imported in the same process.
"""

from __future__ import annotations

from prometheus_client import Counter, Histogram, REGISTRY


def _get_or_create_counter(name: str, documentation: str, labelnames: list) -> Counter:
    """Return existing counter if already registered, otherwise create it."""
    try:
        return Counter(name, documentation, labelnames)
    except ValueError:
        # Already registered — retrieve from registry
        return REGISTRY._names_to_collectors.get(name) or REGISTRY._names_to_collectors.get(name + "_total")  # type: ignore[return-value]


def _get_or_create_histogram(name: str, documentation: str, buckets: list) -> Histogram:
    """Return existing histogram if already registered, otherwise create it."""
    try:
        return Histogram(name, documentation, buckets=buckets)
    except ValueError:
        return REGISTRY._names_to_collectors.get(name)  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Ingestion Service
# ---------------------------------------------------------------------------

ingestion_documents_total = _get_or_create_counter(
    "ingestion_documents_total",
    "Total documents received by the Ingestion Service",
    ["source_type"],
)

# ---------------------------------------------------------------------------
# Document Processor
# ---------------------------------------------------------------------------

processing_documents_total = _get_or_create_counter(
    "processing_documents_total",
    "Total documents processed by the Document Processor",
    ["source_type", "status"],
)

# ---------------------------------------------------------------------------
# Embedding Service
# ---------------------------------------------------------------------------

embedding_chunks_total = _get_or_create_counter(
    "embedding_chunks_total",
    "Total chunks processed by the Embedding Service",
    ["status"],
)

# Dead-letter queue messages per stage
dlq_messages_total = _get_or_create_counter(
    "dlq_messages_total",
    "Total messages routed to the Dead Letter Queue",
    ["stage"],
)

# ---------------------------------------------------------------------------
# RAG API
# ---------------------------------------------------------------------------

rag_query_duration_seconds = _get_or_create_histogram(
    "rag_query_duration_seconds",
    "RAG API query end-to-end latency in seconds",
    [0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0],
)
