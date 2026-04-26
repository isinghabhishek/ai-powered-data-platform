# Feature: ai-powered-data-platform, Property 3: Structured Document Parsing Extracts All Required Fields
# Validates: Requirements 2.3
"""Property-based tests for the log parser.

For any valid log line in a supported format, the parsed output SHALL
contain non-null timestamp, severity, and message fields.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from processor.parsers.log_parser import parse_log


# ---------------------------------------------------------------------------
# Generators for each supported log format
# ---------------------------------------------------------------------------

_SEVERITIES = ["INFO", "ERROR", "WARNING", "DEBUG", "CRITICAL", "NOTICE"]

_severity_st = st.sampled_from(_SEVERITIES)

# Safe message text: printable ASCII letters, digits, spaces, punctuation — no non-ASCII whitespace
_message_st = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters="._-:/()[]{}! ",
    ),
    min_size=1,
    max_size=200,
).filter(lambda s: s.strip() != "")

# Date/time components
_year_st = st.integers(min_value=2000, max_value=2099).map(str)
_month_st = st.integers(min_value=1, max_value=12).map(lambda m: f"{m:02d}")
_day_st = st.integers(min_value=1, max_value=28).map(lambda d: f"{d:02d}")
_hour_st = st.integers(min_value=0, max_value=23).map(lambda h: f"{h:02d}")
_min_st = st.integers(min_value=0, max_value=59).map(lambda m: f"{m:02d}")
_sec_st = st.integers(min_value=0, max_value=59).map(lambda s: f"{s:02d}")
_ms_st = st.integers(min_value=0, max_value=999).map(lambda ms: f"{ms:03d}")


@st.composite
def iso_z_line(draw) -> tuple[str, str, str, str]:
    """Generate a line in format: 2024-01-15T10:30:00Z LEVEL message"""
    ts = f"{draw(_year_st)}-{draw(_month_st)}-{draw(_day_st)}T{draw(_hour_st)}:{draw(_min_st)}:{draw(_sec_st)}Z"
    sev = draw(_severity_st)
    msg = draw(_message_st)
    return ts, sev, msg, f"{ts} {sev} {msg}"


@st.composite
def bracketed_line(draw) -> tuple[str, str, str, str]:
    """Generate a line in format: [2024-01-15 10:30:00] LEVEL message"""
    ts = f"{draw(_year_st)}-{draw(_month_st)}-{draw(_day_st)} {draw(_hour_st)}:{draw(_min_st)}:{draw(_sec_st)}"
    sev = draw(_severity_st)
    msg = draw(_message_st)
    return ts, sev, msg, f"[{ts}] {sev} {msg}"


@st.composite
def comma_ms_line(draw) -> tuple[str, str, str, str]:
    """Generate a line in format: 2024-01-15 10:30:00,123 LEVEL message"""
    ts = f"{draw(_year_st)}-{draw(_month_st)}-{draw(_day_st)} {draw(_hour_st)}:{draw(_min_st)}:{draw(_sec_st)},{draw(_ms_st)}"
    sev = draw(_severity_st)
    msg = draw(_message_st)
    return ts, sev, msg, f"{ts} {sev} {msg}"


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

@given(entry=iso_z_line())
@settings(max_examples=100)
def test_iso_z_format_all_fields_non_null(entry) -> None:
    """ISO-Z log lines must produce non-null timestamp, severity, message."""
    expected_ts, expected_sev, expected_msg, line = entry
    records = parse_log(line.encode("utf-8"))
    assert len(records) == 1
    rec = records[0]
    assert rec["timestamp"] is not None and rec["timestamp"] != ""
    assert rec["severity"] is not None and rec["severity"] != ""
    assert rec["message"] is not None and rec["message"] != ""
    assert rec["timestamp"] == expected_ts
    assert rec["severity"] == expected_sev
    assert rec["message"] == expected_msg


@given(entry=bracketed_line())
@settings(max_examples=100)
def test_bracketed_format_all_fields_non_null(entry) -> None:
    """Bracketed log lines must produce non-null timestamp, severity, message."""
    expected_ts, expected_sev, expected_msg, line = entry
    records = parse_log(line.encode("utf-8"))
    assert len(records) == 1
    rec = records[0]
    assert rec["timestamp"] is not None and rec["timestamp"] != ""
    assert rec["severity"] is not None and rec["severity"] != ""
    assert rec["message"] is not None and rec["message"] != ""
    assert rec["timestamp"] == expected_ts
    assert rec["severity"] == expected_sev
    assert rec["message"] == expected_msg


@given(entry=comma_ms_line())
@settings(max_examples=100)
def test_comma_ms_format_all_fields_non_null(entry) -> None:
    """Comma-millisecond log lines must produce non-null timestamp, severity, message."""
    expected_ts, expected_sev, expected_msg, line = entry
    records = parse_log(line.encode("utf-8"))
    assert len(records) == 1
    rec = records[0]
    assert rec["timestamp"] is not None and rec["timestamp"] != ""
    assert rec["severity"] is not None and rec["severity"] != ""
    assert rec["message"] is not None and rec["message"] != ""
    assert rec["timestamp"] == expected_ts
    assert rec["severity"] == expected_sev
    assert rec["message"] == expected_msg


@given(
    lines=st.lists(
        st.one_of(iso_z_line(), bracketed_line(), comma_ms_line()),
        min_size=1,
        max_size=20,
    )
)
@settings(max_examples=100)
def test_multi_line_log_all_records_have_required_fields(lines) -> None:
    """Every record in a multi-line log must have non-null required fields."""
    raw = "\n".join(line for _, _, _, line in lines).encode("utf-8")
    records = parse_log(raw)
    assert len(records) == len(lines)
    for rec in records:
        assert "timestamp" in rec
        assert "severity" in rec
        assert "message" in rec
        assert rec["timestamp"] is not None
        assert rec["severity"] is not None
        assert rec["message"] is not None
