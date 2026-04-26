# Feature: ai-powered-data-platform, Property 3: Structured Document Parsing Extracts All Required Fields
# Validates: Requirements 2.2
"""Property-based tests for the email parser.

For any valid email message, the parsed output SHALL contain non-null
subject, sender, recipient, and body fields matching the originals.
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st

from processor.parsers.email_parser import parse_email


# Generate printable ASCII text that is safe for email headers (no newlines)
_header_text = st.text(
    alphabet=st.characters(
        whitelist_categories=("Lu", "Ll", "Nd"),
        whitelist_characters=" _-.",
    ),
    min_size=0,
    max_size=80,
)

_body_text = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Ll", "Nd", "Zs")),
    min_size=0,
    max_size=500,
)

_email_address = st.builds(
    lambda user, domain: f"{user}@{domain}.com",
    user=st.text(alphabet="abcdefghijklmnopqrstuvwxyz0123456789", min_size=1, max_size=20),
    domain=st.text(alphabet="abcdefghijklmnopqrstuvwxyz", min_size=2, max_size=10),
)


def _build_raw_email(subject: str, sender: str, recipient: str, body: str) -> bytes:
    return (
        f"From: {sender}\r\n"
        f"To: {recipient}\r\n"
        f"Subject: {subject}\r\n"
        f"\r\n"
        f"{body}"
    ).encode("utf-8")


@given(
    subject=_header_text,
    sender=_email_address,
    recipient=_email_address,
    body=_body_text,
)
@settings(max_examples=100)
def test_email_parser_all_fields_non_null(
    subject: str, sender: str, recipient: str, body: str
) -> None:
    """Parsed output must contain non-null subject, sender, recipient, body."""
    raw = _build_raw_email(subject, sender, recipient, body)
    result = parse_email(raw)

    # All four keys must be present
    assert "subject" in result
    assert "sender" in result
    assert "recipient" in result
    assert "body" in result

    # All values must be strings (not None)
    for key in ("subject", "sender", "recipient", "body"):
        assert result[key] is not None, f"{key} must not be None"
        assert isinstance(result[key], str), f"{key} must be a str"


@given(
    subject=_header_text,
    sender=_email_address,
    recipient=_email_address,
    body=_body_text,
)
@settings(max_examples=100)
def test_email_parser_fields_match_originals(
    subject: str, sender: str, recipient: str, body: str
) -> None:
    """Parsed fields must match the values that were put into the email."""
    raw = _build_raw_email(subject, sender, recipient, body)
    result = parse_email(raw)

    # Subject must match (strip whitespace — email module may strip leading/trailing spaces)
    assert result["subject"].strip() == subject.strip()

    # Sender / recipient addresses must be present in the parsed field
    assert sender in result["sender"]
    assert recipient in result["recipient"]

    # Body must match (strip trailing whitespace added by email module)
    assert result["body"].strip() == body.strip()
