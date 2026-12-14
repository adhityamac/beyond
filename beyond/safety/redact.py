"""Shared secret, OTP, credential, and payment card redaction utilities."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
import re
from typing import Any

__all__ = [
    "REDACTED_VALUE",
    "is_luhn_valid",
    "is_placeholder_address",
    "redact_text",
    "redact_value",
    "sanitize_args",
    "scrub_secrets",
]

REDACTED_VALUE = "[REDACTED]"

_SENSITIVE_KEYS = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "token",
        "secret",
        "api_key",
        "apikey",
        "otp",
        "pin",
        "passcode",
        "auth",
        "authorization",
        "bearer",
        "private_key",
        "access_token",
        "refresh_token",
        "client_secret",
        "aws_secret_access_key",
    }
)

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)

_TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    # OpenAI / Anthropic style keys
    re.compile(r"\bsk-(?:proj-|live-|test-|ant-)?[A-Za-z0-9_-]{16,}\b"),
    # GitHub tokens (classic & fine-grained)
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    # Google API keys
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    # AWS Access Key IDs
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    # Slack / Stripe / HuggingFace / Groq tokens
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\b(?:rk|pk|sk)_(?:live|test)_[0-9A-Za-z]{16,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
    # JWTs
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
    # Bearer tokens
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{12,}"),
)

_KV_SECRET_RE = re.compile(
    r"(?i)\b("
    r"api[_-]?key|access[_-]?token|refresh[_-]?token|auth[_-]?token|"
    r"client[_-]?secret|private[_-]?key|aws[_-]?secret[_-]?access[_-]?key|"
    r"token|secret|password|passwd|pwd|otp|pin|passcode"
    r")(\s*[:=]\s*['\"]?)([^\s'\",;]{4,})(['\"]?)"
)

_OTP_RE = re.compile(
    r"(?i)\b("
    r"otp|verification\s+code|one[- ]time\s+password|"
    r"2fa\s+code|mfa\s+code|security\s+code|login\s+code|"
    r"auth(?:entication)?\s+code|pin\s+code"
    r")\b([^0-9\n]{0,24})\b\d{4,8}\b"
)

_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


def is_luhn_valid(digits: str) -> bool:
    """Return True if ``digits`` (13-19 ASCII digits) passes the Luhn checksum."""
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = ord(ch) - 48
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _looks_like_card_iin(digits: str) -> bool:
    """Return True if ``digits`` starts with a major payment card network prefix."""
    if digits[0] in {"3", "4", "5", "6"}:
        return True
    if len(digits) >= 4 and 2221 <= int(digits[:4]) <= 2720:
        return True
    return False


def _replace_card(match: re.Match[str]) -> str:
    raw = match.group(0)
    digits = re.sub(r"[ -]", "", raw)
    if _looks_like_card_iin(digits) and is_luhn_valid(digits):
        return REDACTED_VALUE
    return raw


_ENV_SECRET_KEY_WORDS: tuple[str, ...] = (
    "KEY",
    "TOKEN",
    "PASSWORD",
    "SECRET",
    "_ICS",
)
_MIN_ENV_SECRET_LEN = 8
_PLACEHOLDER_ADDRESS_RE = re.compile(
    r"@(.+\.)?(example\.(com|org|net)|test|invalid|localhost|domain\.com|email\.com)$",
    re.I,
)


def _env_secret_values() -> list[str]:
    """Return distinct non-trivial secret values from process environment variables."""
    values: set[str] = set()
    for name, raw in os.environ.items():
        upper = name.upper()
        if any(word in upper for word in _ENV_SECRET_KEY_WORDS):
            val = raw.strip()
            if len(val) >= _MIN_ENV_SECRET_LEN:
                values.add(val)
    return sorted(values, key=len, reverse=True)


def is_placeholder_address(address: str) -> bool:
    """Return True if ``address`` uses a reserved or LLM-hallucinated placeholder domain."""
    clean = (address or "").strip()
    if not clean or "@" not in clean:
        return False
    return bool(_PLACEHOLDER_ADDRESS_RE.search(clean))


def redact_text(text: str) -> str:
    """Scrub env secrets, API keys, tokens, passwords, OTPs, and payment cards from text."""
    if not text:
        return text

    cleaned = text
    for secret in _env_secret_values():
        if secret in cleaned:
            cleaned = cleaned.replace(secret, REDACTED_VALUE)

    cleaned = _PRIVATE_KEY_RE.sub(REDACTED_VALUE, cleaned)
    for pattern in _TOKEN_PATTERNS:
        cleaned = pattern.sub(REDACTED_VALUE, cleaned)

    cleaned = _KV_SECRET_RE.sub(rf"\1\2{REDACTED_VALUE}\4", cleaned)
    cleaned = _OTP_RE.sub(rf"\1\2{REDACTED_VALUE}", cleaned)
    cleaned = _CARD_CANDIDATE_RE.sub(_replace_card, cleaned)
    return cleaned


scrub_secrets = redact_text


def redact_value(value: Any) -> Any:
    """Recursively redact sensitive keys and inline secrets in mapping/sequence structures."""
    if isinstance(value, Mapping):
        return {
            str(k): (
                REDACTED_VALUE
                if str(k).lower() in _SENSITIVE_KEYS
                else redact_value(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def sanitize_args(args: Mapping[str, Any] | None) -> str:
    """Serialize ``args`` to JSON with sensitive keys and inline secrets redacted."""
    sanitized = redact_value(args) if args is not None else {}
    return json.dumps(sanitized, sort_keys=True, default=str)
