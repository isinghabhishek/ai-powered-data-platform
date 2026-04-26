"""Unit tests for processor.spark_job.process_document.

No real Spark, Kafka, or database is used — all external dependencies are
mocked via unittest.mock.
"""

from __future__ import annotations

import base64
import io
import json
from unittest.mock import MagicMock, call, patch

import pytest

from processor.parsers.base import ParseError
from processor.spark_job import process_document, CHUNKS_TOPIC, DLQ_TOPIC
from shared.config import PlatformConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config() -> PlatformConfig:
    return PlatformConfig(
        embedding_model="text-embedding-ada-002",
        vector_store_url="postgresql://localhost/vec",
        kafka_bootstrap_servers="localhost:9092",
        metadata_db_url="postgresql://localhost/meta",
        llm_api_key="test-key",
        chunk_size=512,
        chunk_overlap=50,
    )


def _make_mocks():
    publisher = MagicMock()
    meta_client = MagicMock()
    logger = MagicMock()
    return publisher, meta_client, logger


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def _make_pdf_bytes() -> bytes:
    """Create a minimal valid PDF in memory using reportlab or a raw PDF stub."""
    # Minimal valid PDF that pdfplumber can open and extract text from
    try:
        from reportlab.pdfgen import canvas  # type: ignore

        buf = io.BytesIO()
        c = canvas.Canvas(buf)
        c.drawString(72, 720, "Hello World paragraph one")
        c.save()
        return buf.getvalue()
    except ImportError:
        pass

    # Fallback: hand-crafted minimal PDF with one page and text stream
    pdf = b"""%PDF-1.4
1 0 obj<</Type/Catalog/Pages 2 0 R>>endobj
2 0 obj<</Type/Pages/Kids[3 0 R]/Count 1>>endobj
3 0 obj<</Type/Page/MediaBox[0 0 612 792]/Parent 2 0 R/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>endobj
4 0 obj<</Length 44>>
stream
BT /F1 12 Tf 72 720 Td (Hello World) Tj ET
endstream
endobj
5 0 obj<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>endobj
xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000058 00000 n 
0000000115 00000 n 
0000000266 00000 n 
0000000360 00000 n 
trailer<</Size 6/Root 1 0 R>>
startxref
441
%%EOF"""
    return pdf


def _make_email_bytes() -> bytes:
    return (
        b"From: alice@example.com\r\n"
        b"To: bob@example.com\r\n"
        b"Subject: Test Subject\r\n"
        b"\r\n"
        b"Hello, this is the email body."
    )


def _make_log_bytes() -> bytes:
    return (
        b"2024-01-15T10:30:00Z INFO Application started\n"
        b"2024-01-15T10:30:01Z ERROR Something went wrong\n"
    )


# ---------------------------------------------------------------------------
# Test 1: PDF document parsed and chunks published
# ---------------------------------------------------------------------------


class TestPdfDocumentParsedAndChunksPublished:
    def test_pdf_document_parsed_and_chunks_published(self):
        """Mock publisher and meta_client; assert publish called per chunk to
        chunks topic and update_status called with 'parsed'."""
        publisher, meta_client, logger = _make_mocks()
        config = _make_config()

        pdf_bytes = _make_pdf_bytes()
        raw_msg = {
            "document_id": "doc-pdf-001",
            "source_type": "pdf",
            "ingested_at": "2024-01-15T10:00:00Z",
            "payload": _b64(pdf_bytes),
        }

        with patch("processor.spark_job.parse_pdf", return_value="Paragraph one\n\nParagraph two") as mock_parse:
            process_document(raw_msg, publisher, meta_client, config, logger)

        mock_parse.assert_called_once()

        # All publish calls should go to the chunks topic
        for c in publisher.publish.call_args_list:
            assert c.kwargs.get("topic") == CHUNKS_TOPIC or c.args[0] == CHUNKS_TOPIC

        # update_status called with "parsed"
        meta_client.update_status.assert_called_once()
        call_args = meta_client.update_status.call_args
        assert call_args.args[0] == "doc-pdf-001"
        assert call_args.args[1] == "parsed"
        assert call_args.kwargs.get("chunk_count") is not None


# ---------------------------------------------------------------------------
# Test 2: Email document parsed and chunks published
# ---------------------------------------------------------------------------


class TestEmailDocumentParsedAndChunksPublished:
    def test_email_document_parsed_and_chunks_published(self):
        """Same as PDF test but for email source_type."""
        publisher, meta_client, logger = _make_mocks()
        config = _make_config()

        email_bytes = _make_email_bytes()
        raw_msg = {
            "document_id": "doc-email-001",
            "source_type": "email",
            "ingested_at": "2024-01-15T10:00:00Z",
            "payload": _b64(email_bytes),
        }

        process_document(raw_msg, publisher, meta_client, config, logger)

        # At least one chunk published to chunks topic
        assert publisher.publish.call_count >= 1
        for c in publisher.publish.call_args_list:
            topic = c.args[0] if c.args else c.kwargs.get("topic")
            assert topic == CHUNKS_TOPIC

        # update_status called with "parsed"
        meta_client.update_status.assert_called_once()
        call_args = meta_client.update_status.call_args
        assert call_args.args[1] == "parsed"


# ---------------------------------------------------------------------------
# Test 3: Log document parsed and chunks published
# ---------------------------------------------------------------------------


class TestLogDocumentParsedAndChunksPublished:
    def test_log_document_parsed_and_chunks_published(self):
        """Same as PDF test but for log source_type."""
        publisher, meta_client, logger = _make_mocks()
        config = _make_config()

        log_bytes = _make_log_bytes()
        raw_msg = {
            "document_id": "doc-log-001",
            "source_type": "log",
            "ingested_at": "2024-01-15T10:00:00Z",
            "payload": _b64(log_bytes),
        }

        process_document(raw_msg, publisher, meta_client, config, logger)

        assert publisher.publish.call_count >= 1
        for c in publisher.publish.call_args_list:
            topic = c.args[0] if c.args else c.kwargs.get("topic")
            assert topic == CHUNKS_TOPIC

        meta_client.update_status.assert_called_once()
        call_args = meta_client.update_status.call_args
        assert call_args.args[1] == "parsed"


# ---------------------------------------------------------------------------
# Test 4: Corrupt PDF routes to DLQ
# ---------------------------------------------------------------------------


class TestCorruptPdfRoutesToDlq:
    def test_corrupt_pdf_routes_to_dlq(self):
        """Mock parse_pdf to raise ParseError; assert DLQ routing and
        update_status called with 'failed'."""
        publisher, meta_client, logger = _make_mocks()
        config = _make_config()

        raw_msg = {
            "document_id": "doc-corrupt-001",
            "source_type": "pdf",
            "ingested_at": "2024-01-15T10:00:00Z",
            "payload": _b64(b"not a real pdf"),
        }

        with patch("processor.spark_job.parse_pdf", side_effect=ParseError("corrupt PDF")):
            process_document(raw_msg, publisher, meta_client, config, logger)

        # DLQ publish should have been called
        assert publisher.publish.call_count >= 1
        dlq_calls = [
            c for c in publisher.publish.call_args_list
            if (c.args[0] if c.args else c.kwargs.get("topic")) == DLQ_TOPIC
        ]
        assert len(dlq_calls) >= 1

        # update_status called with "failed"
        meta_client.update_status.assert_called_once()
        call_args = meta_client.update_status.call_args
        assert call_args.args[1] == "failed"
        assert call_args.kwargs.get("failure_reason") is not None
        assert call_args.kwargs.get("failure_stage") == "parsing"


# ---------------------------------------------------------------------------
# Test 5: Unsupported source_type routes to DLQ
# ---------------------------------------------------------------------------


class TestUnsupportedSourceTypeRoutesToDlq:
    def test_unsupported_source_type_routes_to_dlq(self):
        """Pass source_type='xml'; assert DLQ routing."""
        publisher, meta_client, logger = _make_mocks()
        config = _make_config()

        raw_msg = {
            "document_id": "doc-xml-001",
            "source_type": "xml",
            "ingested_at": "2024-01-15T10:00:00Z",
            "payload": _b64(b"<root><item>data</item></root>"),
        }

        process_document(raw_msg, publisher, meta_client, config, logger)

        dlq_calls = [
            c for c in publisher.publish.call_args_list
            if (c.args[0] if c.args else c.kwargs.get("topic")) == DLQ_TOPIC
        ]
        assert len(dlq_calls) >= 1

        meta_client.update_status.assert_called_once()
        call_args = meta_client.update_status.call_args
        assert call_args.args[1] == "failed"


# ---------------------------------------------------------------------------
# Test 6: Chunk count recorded in metadata
# ---------------------------------------------------------------------------


class TestChunkCountRecordedInMetadata:
    def test_chunk_count_recorded_in_metadata(self):
        """Assert update_status called with the correct chunk_count."""
        publisher, meta_client, logger = _make_mocks()
        config = _make_config()

        # Use a log with a known number of lines so we can predict chunk count
        log_bytes = (
            b"2024-01-15T10:30:00Z INFO Line one\n"
            b"2024-01-15T10:30:01Z INFO Line two\n"
            b"2024-01-15T10:30:02Z INFO Line three\n"
        )
        raw_msg = {
            "document_id": "doc-log-count",
            "source_type": "log",
            "ingested_at": "2024-01-15T10:00:00Z",
            "payload": _b64(log_bytes),
        }

        with patch("processor.spark_job.chunk_text") as mock_chunk:
            # Return 3 fake chunks
            fake_chunks = []
            for i in range(3):
                c = MagicMock()
                c.document_id = "doc-log-count"
                c.chunk_index = i
                c.source_type = "log"
                c.text = f"chunk {i}"
                c.token_count = 10
                fake_chunks.append(c)
            mock_chunk.return_value = fake_chunks

            process_document(raw_msg, publisher, meta_client, config, logger)

        call_args = meta_client.update_status.call_args
        assert call_args.kwargs.get("chunk_count") == 3


# ---------------------------------------------------------------------------
# Test 7: Prometheus counter incremented
# ---------------------------------------------------------------------------


class TestPrometheusCounterIncremented:
    def test_prometheus_counter_incremented(self):
        """Assert the processing_documents_total counter is incremented for
        the correct source_type."""
        from prometheus_client import REGISTRY

        publisher, meta_client, logger = _make_mocks()
        config = _make_config()

        log_bytes = b"2024-01-15T10:30:00Z INFO Test message\n"
        raw_msg = {
            "document_id": "doc-counter-test",
            "source_type": "log",
            "ingested_at": "2024-01-15T10:00:00Z",
            "payload": _b64(log_bytes),
        }

        # Read counter value before
        from processor.spark_job import _PROCESSING_COUNTER

        before = _PROCESSING_COUNTER.labels(source_type="log", status="success")._value.get()

        process_document(raw_msg, publisher, meta_client, config, logger)

        after = _PROCESSING_COUNTER.labels(source_type="log", status="success")._value.get()
        assert after == before + 1
