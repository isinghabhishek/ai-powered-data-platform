# Feature: ai-powered-data-platform, Property 14: Structured Log Format
"""Property-based tests for the JSON structured-log emitter.

**Validates: Requirements 7.5**

Generates random processing events and asserts every emitted log entry is valid
JSON containing non-null ``timestamp``, ``service``, ``document_id``, ``stage``,
and ``outcome`` fields.
"""

from __future__ import annotations

import io
import json
import uuid

import pytest
from hypothesis import given, settings, HealthCheck
from hypothesis import strategies as st

from shared.logging import StructuredLogger, get_logger

# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------

_SERVICES = ["ingestion", "processor", "embedding", "rag_api"]
_STAGES = ["ingested", "parsed", "chunked", "embedded", "failed"]
_OUTCOMES = ["success", "failure"]

service_st = st.sampled_from(_SERVICES)
stage_st = st.sampled_from(_STAGES)
outcome_st = st.sampled_from(_OUTCOMES)
document_id_st = st.uuids().map(str)
chunk_index_st = st.one_of(st.none(), st.integers(min_value=0, max_value=9999))
error_st = st.one_of(st.none(), st.text(min_size=1, max_size=200))


# ---------------------------------------------------------------------------
# Property 14 — every emitted record is valid JSON with required fields
# ---------------------------------------------------------------------------

@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(
    service=service_st,
    document_id=document_id_st,
    stage=stage_st,
    outcome=outcome_st,
    chunk_index=chunk_index_st,
    error=error_st,
)
def test_log_entry_is_valid_json_with_required_fields(
    service, document_id, stage, outcome, chunk_index, error
):
    """Every emitted log entry must be valid JSON with required non-null fields."""
    buf = io.StringIO()
    logger = StructuredLogger(service=service, stream=buf)

    line = logger.emit(
        document_id=document_id,
        stage=stage,
        outcome=outcome,
        chunk_index=chunk_index,
        error=error,
    )

    # Must be valid JSON
    record = json.loads(line)

    # Required non-null fields
    assert record.get("timestamp") is not None, "timestamp must be non-null"
    assert record.get("service") is not None, "service must be non-null"
    assert record.get("document_id") is not None, "document_id must be non-null"
    assert record.get("stage") is not None, "stage must be non-null"
    assert record.get("outcome") is not None, "outcome must be non-null"

    # Values must match inputs
    assert record["service"] == service
    assert record["document_id"] == document_id
    assert record["stage"] == stage
    assert record["outcome"] == outcome


@settings(max_examples=100, suppress_health_check=[HealthCheck.too_slow])
@given(
    events=st.lists(
        st.fixed_dictionaries({
            "document_id": document_id_st,
            "stage": stage_st,
            "outcome": outcome_st,
        }),
        min_size=1,
        max_size=20,
    )
)
def test_multiple_log_entries_each_valid_json(events):
    """Each of multiple emitted records must independently be valid JSON."""
    buf = io.StringIO()
    logger = StructuredLogger(service="ingestion", stream=buf)

    for evt in events:
        line = logger.emit(**evt)
        record = json.loads(line)
        assert "timestamp" in record
        assert record["outcome"] in {"success", "failure"}


def test_get_logger_returns_structured_logger():
    logger = get_logger("ingestion")
    assert isinstance(logger, StructuredLogger)
    assert logger.service == "ingestion"
