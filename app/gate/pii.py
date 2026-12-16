"""Local personal-identifier patterns (architecture §6.5).

Runs on the raw question before logging, embedding, or any model call.
"""

from __future__ import annotations

import re

# PAN: five letters, four digits, one letter — whole token.
_PAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}\d{4}[A-Za-z](?![A-Za-z0-9])")

# Aadhaar: 12 digits in groups of four, optional single space or hyphen.
_AADHAAR_RE = re.compile(
    r"(?<!\d)\d{4}(?:[ -]?\d{4}){2}(?!\d)"
)

# Phone: optional +91 with optional space/hyphen, then 10 digits starting 6–9.
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+91[ -]?)?[6-9]\d{9}(?!\d)"
)

# Email: token with @ and a dot in the domain.
_EMAIL_RE = re.compile(
    r"(?<!\S)[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?!\S)"
)

_OTP_RE = re.compile(r"(?i)(?<!\w)(?:otp|one time password)(?!\w)")

_ACCOUNT_RE = re.compile(
    r"(?i)(?<!\w)(?:account number|folio number|folio)(?!\w)"
)

_NAMED_ID_RE = re.compile(
    r"(?i)(?<!\w)(?:aadhaar|aadhar|pan card|permanent account number)(?!\w)"
)


def find_pii(question: str) -> bool:
    """Return True when the question matches any personal-identifier rule."""
    if not question:
        return False
    text = question
    if _PAN_RE.search(text):
        return True
    if _AADHAAR_RE.search(text):
        return True
    if _PHONE_RE.search(text):
        return True
    if _EMAIL_RE.search(text):
        return True
    if _OTP_RE.search(text):
        return True
    if _ACCOUNT_RE.search(text):
        return True
    if _NAMED_ID_RE.search(text):
        return True
    return False
