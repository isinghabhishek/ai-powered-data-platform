"""Unit tests for Document Processor parsers — error paths and edge cases."""

from __future__ import annotations

import pytest

from processor.parsers.base import ParseError
from processor.parsers.pdf_parser import parse_pdf
from processor.parsers.email_parser import parse_email
from processor.parsers.log_parser import parse_log


# ---------------------------------------------------------------------------
# PDF parser
# ---------------------------------------------------------------------------

class TestPdfParser:
    def test_corrupt_bytes_raises_parse_error(self):
        """Corrupt / non-PDF bytes must raise ParseError."""
        with pytest.raises(ParseError):
            parse_pdf(b"this is not a pdf")

    def test_random_binary_raises_parse_error(self):
        """Random binary data must raise ParseError."""
        with pytest.raises(ParseError):
            parse_pdf(bytes(range(256)) * 10)

    def test_empty_bytes_raises_parse_error(self):
        """Empty bytes must raise ParseError."""
        with pytest.raises(ParseError):
            parse_pdf(b"")


# ---------------------------------------------------------------------------
# Email parser
# ---------------------------------------------------------------------------

class TestEmailParser:
    def _make_email(
        self,
        subject: str = "Hello",
        sender: str = "alice@example.com",
        recipient: str = "bob@example.com",
        body: str = "Test body",
    ) -> bytes:
        return (
            f"From: {sender}\r\n"
            f"To: {recipient}\r\n"
            f"Subject: {subject}\r\n"
            f"\r\n"
            f"{body}"
        ).encode()

    def test_valid_email_returns_all_fields(self):
        raw = self._make_email()
        result = parse_email(raw)
        assert result["subject"] == "Hello"
        assert "alice@example.com" in result["sender"]
        assert "bob@example.com" in result["recipient"]
        assert result["body"] == "Test body"

    def test_missing_subject_returns_empty_string(self):
        """Missing Subject header → subject field is '' not None."""
        raw = b"From: alice@example.com\r\nTo: bob@example.com\r\n\r\nBody text"
        result = parse_email(raw)
        assert result["subject"] == ""
        assert result["subject"] is not None

    def test_missing_sender_returns_empty_string(self):
        """Missing From header → sender field is '' not None."""
        raw = b"To: bob@example.com\r\nSubject: Hi\r\n\r\nBody text"
        result = parse_email(raw)
        assert result["sender"] == ""
        assert result["sender"] is not None

    def test_empty_bytes_raises_parse_error(self):
        with pytest.raises(ParseError):
            parse_email(b"")

    def test_result_keys_present(self):
        raw = self._make_email()
        result = parse_email(raw)
        assert set(result.keys()) == {"subject", "sender", "recipient", "body"}

    def test_all_values_are_strings(self):
        raw = self._make_email()
        result = parse_email(raw)
        for key, val in result.items():
            assert isinstance(val, str), f"{key} should be str, got {type(val)}"


# ---------------------------------------------------------------------------
# Log parser
# ---------------------------------------------------------------------------

class TestLogParser:
    def test_iso_z_format(self):
        line = b"2024-01-15T10:30:00Z INFO Some message here"
        records = parse_log(line)
        assert len(records) == 1
        assert records[0]["timestamp"] == "2024-01-15T10:30:00Z"
        assert records[0]["severity"] == "INFO"
        assert records[0]["message"] == "Some message here"

    def test_bracketed_format(self):
        line = b"[2024-01-15 10:30:00] ERROR Something failed"
        records = parse_log(line)
        assert len(records) == 1
        assert records[0]["timestamp"] == "2024-01-15 10:30:00"
        assert records[0]["severity"] == "ERROR"
        assert records[0]["message"] == "Something failed"

    def test_comma_ms_format(self):
        line = b"2024-01-15 10:30:00,123 WARNING Watch out"
        records = parse_log(line)
        assert len(records) == 1
        assert records[0]["timestamp"] == "2024-01-15 10:30:00,123"
        assert records[0]["severity"] == "WARNING"
        assert records[0]["message"] == "Watch out"

    def test_unknown_format_line(self):
        """Lines that don't match any pattern → severity=UNKNOWN, full line as message."""
        line = b"this is not a log line at all"
        records = parse_log(line)
        assert len(records) == 1
        assert records[0]["severity"] == "UNKNOWN"
        assert records[0]["timestamp"] == ""
        assert records[0]["message"] == "this is not a log line at all"

    def test_empty_bytes_returns_empty_list(self):
        """Empty log bytes → returns empty list."""
        assert parse_log(b"") == []

    def test_blank_lines_skipped(self):
        raw = b"2024-01-15T10:30:00Z INFO msg1\n\n\n2024-01-15T10:30:01Z INFO msg2\n"
        records = parse_log(raw)
        assert len(records) == 2

    def test_non_utf8_raises_parse_error(self):
        """Non-UTF-8 bytes must raise ParseError."""
        with pytest.raises(ParseError):
            parse_log(b"\xff\xfe invalid utf-8 \x80\x81")

    def test_multiple_lines(self):
        raw = (
            b"2024-01-15T10:30:00Z INFO First\n"
            b"[2024-01-15 10:30:01] ERROR Second\n"
            b"2024-01-15 10:30:02,000 WARNING Third\n"
        )
        records = parse_log(raw)
        assert len(records) == 3
        assert [r["severity"] for r in records] == ["INFO", "ERROR", "WARNING"]
