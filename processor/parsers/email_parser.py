"""Email parser using Python's stdlib ``email`` module.

Returns a dict with keys: subject, sender, recipient, body.
All values are non-null strings (empty string used as fallback).
"""

from __future__ import annotations

import email
import email.policy
from email.message import EmailMessage

from processor.parsers.base import ParseError


def parse_email(raw_bytes: bytes) -> dict:
    """Parse *raw_bytes* as an RFC 2822 email message.

    Returns::

        {
            "subject":   str,
            "sender":    str,
            "recipient": str,
            "body":      str,
        }

    Raises :class:`ParseError` if the message cannot be parsed at all.
    """
    if not raw_bytes:
        raise ParseError("Email bytes are empty")

    try:
        msg: EmailMessage = email.message_from_bytes(
            raw_bytes, policy=email.policy.default
        )
    except Exception as exc:
        raise ParseError(f"Failed to parse email: {exc}") from exc

    subject: str = msg.get("Subject", "") or ""
    sender: str = msg.get("From", "") or ""
    recipient: str = msg.get("To", "") or ""

    body: str = ""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain":
                payload = part.get_payload(decode=True)
                if payload:
                    charset = part.get_content_charset() or "utf-8"
                    body = payload.decode(charset, errors="replace")
                    break
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            charset = msg.get_content_charset() or "utf-8"
            body = payload.decode(charset, errors="replace")
        elif isinstance(msg.get_payload(), str):
            body = msg.get_payload() or ""

    return {
        "subject": subject,
        "sender": sender,
        "recipient": recipient,
        "body": body,
    }
