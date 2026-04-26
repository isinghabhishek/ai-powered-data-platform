"""Log-line parser.

Supports three common log formats:
  1. ISO-8601 with Z suffix:  ``2024-01-15T10:30:00Z INFO Some message``
  2. Bracketed datetime:      ``[2024-01-15 10:30:00] ERROR Something failed``
  3. Comma-milliseconds:      ``2024-01-15 10:30:00,123 WARNING Watch out``

Lines that do not match any pattern are returned with severity="UNKNOWN",
timestamp="", and the full line as message.  Blank lines are skipped.
"""

from __future__ import annotations

import re

from processor.parsers.base import ParseError


# Pattern 1: 2024-01-15T10:30:00Z LEVEL message
_RE_ISO_Z = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z)\s+(\w+)\s+(.+)$"
)

# Pattern 2: [2024-01-15 10:30:00] LEVEL message
_RE_BRACKETED = re.compile(
    r"^\[(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:[.,]\d+)?)\]\s+(\w+)\s+(.+)$"
)

# Pattern 3: 2024-01-15 10:30:00,123 LEVEL message
_RE_COMMA_MS = re.compile(
    r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}[.,]\d+)\s+(\w+)\s+(.+)$"
)

_PATTERNS = [_RE_ISO_Z, _RE_BRACKETED, _RE_COMMA_MS]


def _parse_line(line: str) -> dict:
    for pattern in _PATTERNS:
        m = pattern.match(line)
        if m:
            return {
                "timestamp": m.group(1),
                "severity": m.group(2),
                "message": m.group(3),
            }
    return {"timestamp": "", "severity": "UNKNOWN", "message": line}


def parse_log(raw_bytes: bytes) -> list[dict]:
    """Parse *raw_bytes* as a UTF-8 log file.

    Returns a list of records, one per non-blank line::

        [{"timestamp": str, "severity": str, "message": str}, ...]

    Raises :class:`ParseError` if *raw_bytes* cannot be decoded as UTF-8.
    """
    try:
        text = raw_bytes.decode("utf-8")
    except (UnicodeDecodeError, AttributeError) as exc:
        raise ParseError(f"Log bytes are not valid UTF-8: {exc}") from exc

    records: list[dict] = []
    for line in text.splitlines():
        # Only strip ASCII whitespace (space, tab, CR) — preserve non-ASCII chars
        stripped = line.strip(" \t\r")
        if stripped:
            records.append(_parse_line(stripped))
    return records
