"""PII detection, masking and redaction helpers (KVKK/GDPR).

The prototype keeps a deterministic regex masker with explicit labels. Callers
that need a raw value for business logic should keep a PII Vault reference
instead of storing the value in logs, prompts or audit records.
"""

from __future__ import annotations

import re
from typing import Any

PII_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "EMAIL",
        re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    ),
    (
        "IBAN",
        re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b", re.I),
    ),
    (
        "CARD",
        re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"),
    ),
    (
        "NATIONAL_ID",
        re.compile(r"(?<!\d)[1-9]\d{10}(?!\d)"),
    ),
    (
        "PHONE",
        re.compile(
            r"(?<!\w)(?:(?:\+|00)\d{1,3}[\s.-]?)(?:\d{2,4}[\s.-]?){3,4}\d{2,4}(?!\w)"
            r"|(?<!\w)(?:\(\d{2,4}\)[\s.-]?|\d{3,4}[\s.-])\d{3,4}[\s.-]\d{2,4}(?!\w)"
        ),
    ),
    (
        "IPV4",
        re.compile(r"(?<!\d)(?:\d{1,3}\.){3}\d{1,3}(?!\d)"),
    ),
)


def mask_pii(text: str) -> str:
    """Replace recognizable PII with typed placeholders."""
    masked = text
    for label, pattern in PII_PATTERNS:
        masked = pattern.sub(f"[{label}]", masked)
    return masked


def contains_pii(text: str) -> bool:
    """Return True when masking changes the text."""
    return mask_pii(text) != text


def mask_pii_obj(value: Any) -> Any:
    """Recursively mask PII in JSON-like structures before logging/auditing."""
    if isinstance(value, str):
        return mask_pii(value)
    if isinstance(value, dict):
        return {key: mask_pii_obj(item) for key, item in value.items()}
    if isinstance(value, list):
        return [mask_pii_obj(item) for item in value]
    if isinstance(value, tuple):
        return tuple(mask_pii_obj(item) for item in value)
    return value
