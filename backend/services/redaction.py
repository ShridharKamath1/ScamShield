"""Privacy-first message hashing and redaction utilities.

By default, ScamShield never stores raw SMS bodies in SQLite. Instead it stores:
- A deterministic SHA-256 hash (for deduplication/audit without storing plaintext).
- A redacted preview masking URLs' query/path segments, phone numbers, emails,
  OTP/verification codes, card/account-like digit runs, and long numeric strings.
Raw storage requires explicit opt-in via `STORE_RAW_MESSAGES=true`.
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict

from backend.ml_engine.preprocessing import EMAIL_RE, PHONE_RE, URL_RE

CARD_OR_ACCOUNT_RE = re.compile(r"\b(?:\d[ -]?){12,19}\b")
OTP_DIGITS_RE = re.compile(
    r"(?i)(\b(?:otp|code|pin|passcode|token|cvv|verification(?:\s+code)?)\b[^0-9\n]{0,18})(\b\d{4,8}\b)"
)
LONG_DIGITS_RE = re.compile(r"\b\d{5,}\b")


def hash_message(message: str) -> str:
    """Return SHA-256 hex digest of normalized message bytes."""
    return hashlib.sha256(message.strip().encode("utf-8")).hexdigest()


def _mask_url(match: re.Match[str]) -> str:
    raw = match.group(0)
    # Preserve host/domain structure hint for auditing while stripping paths/tokens
    if "://" in raw:
        scheme, rest = raw.split("://", 1)
        host = rest.split("/", 1)[0].split("?", 1)[0]
        return f"{scheme}://{host}/[REDACTED]"
    host = raw.split("/", 1)[0].split("?", 1)[0]
    return f"{host}/[REDACTED]"


def redact_message(message: str, max_preview_len: int = 240) -> str:
    """Mask personally identifiable and sensitive tokens in an SMS message."""
    if not message:
        return ""

    s = re.sub(r"\s+", " ", message).strip()
    s = EMAIL_RE.sub("[EMAIL]", s)
    s = URL_RE.sub(_mask_url, s)
    s = OTP_DIGITS_RE.sub(lambda m: f"{m.group(1)}[CODE]", s)
    s = CARD_OR_ACCOUNT_RE.sub("[CARD/ACCOUNT]", s)
    s = PHONE_RE.sub("[PHONE]", s)
    s = LONG_DIGITS_RE.sub("[NUMBER]", s)

    if len(s) > max_preview_len:
        s = s[: max_preview_len - 3].rstrip() + "..."
    return s


def prepare_storage_payload(message: str, store_raw: bool = False) -> Dict[str, str | None]:
    """Build privacy-safe storage fields for database persistence."""
    return {
        "message_hash": hash_message(message),
        "message_preview": redact_message(message),
        "raw_message": message if store_raw else None,
        "storage_mode": "raw_opt_in" if store_raw else "redacted_hash_only",
    }
