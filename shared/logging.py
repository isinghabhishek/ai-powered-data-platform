"""JSON structured-log emitter for the AI-Powered Data Platform.

Every log record matches the schema defined in §2.7 of the design document:
  {timestamp, service, document_id, chunk_index, stage, outcome, error}

Usage::

    from shared.logging import get_logger

    log = get_logger("ingestion")
    log.emit(document_id="abc-123", stage="ingested", outcome="success")
    log.emit(document_id="abc-123", stage="failed", outcome="failure",
             error="Kafka unavailable")
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Literal, Optional


Outcome = Literal["success", "failure"]


class StructuredLogger:
    """Emits JSON log records to *stderr* (or a supplied stream)."""

    def __init__(self, service: str, stream=None) -> None:
        self.service = service
        self._stream = stream or sys.stderr

    def emit(
        self,
        *,
        document_id: str,
        stage: str,
        outcome: Outcome,
        chunk_index: Optional[int] = None,
        error: Optional[str] = None,
        **extra,
    ) -> str:
        """Build and write a JSON log record; returns the serialised string."""
        record: dict = {
            "timestamp": datetime.now(tz=timezone.utc).isoformat(),
            "service": self.service,
            "document_id": document_id,
            "chunk_index": chunk_index,
            "stage": stage,
            "outcome": outcome,
            "error": error,
        }
        record.update(extra)
        line = json.dumps(record, default=str)
        print(line, file=self._stream, flush=True)
        return line


def get_logger(service: str, stream=None) -> StructuredLogger:
    """Return a ``StructuredLogger`` for the given service name."""
    return StructuredLogger(service=service, stream=stream)
