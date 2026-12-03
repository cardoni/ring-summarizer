"""Logging filter that strips AI descriptions, push bodies, and tokens (§4.2A.3 & §5.5)."""

from __future__ import annotations

import logging
import re
from typing import Any

SENSITIVE_KEYS: frozenset[str] = frozenset(
    {
        "ring_description",
        "own_description",
        "description",
        "body",
        "android_config",
        "refresh_token",
        "access_token",
        "id_token",
        "hardware_id",
        "authorization",
        "client_secret",
        "google_client_secret",
        "session_secret",
    }
)

_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r'("(?:ring_description|own_description|body|refresh_token|access_token|'
            r'id_token|client_secret|google_client_secret|session_secret)"\s*:\s*)"[^"]*"',
            re.I,
        ),
        r'\1"[REDACTED]"',
    ),
    (
        re.compile(
            r"((?:ring_description|own_description|refresh_token|access_token|"
            r"id_token|client_secret|google_client_secret|session_secret)=)"
            r"('[^']*'|\"[^\"]*\"|\S+)",
            re.I,
        ),
        r"\1[REDACTED]",
    ),
    (
        re.compile(r"(Bearer\s+)[A-Za-z0-9._\-~+/]+=*", re.I),
        r"\1[REDACTED]",
    ),
)


def redact_text(value: str) -> str:
    cleaned = value
    for pattern, repl in _PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def redact_mapping(payload: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, val in payload.items():
        if key.lower() in SENSITIVE_KEYS:
            sanitized[key] = "[REDACTED]"
        elif isinstance(val, dict):
            sanitized[key] = redact_mapping(val)
        elif isinstance(val, str):
            sanitized[key] = redact_text(val)
        else:
            sanitized[key] = val
    return sanitized


class RedactingFilter(logging.Filter):
    """Prevents description prose or auth secrets from entering log handlers."""

    def filter(self, record: logging.LogRecord) -> bool:
        rendered = record.getMessage()
        record.msg = redact_text(rendered)
        record.args = None
        for attr in list(record.__dict__.keys()):
            if attr.lower() in SENSITIVE_KEYS:
                setattr(record, attr, "[REDACTED]")
        return True


def configure_redacted_logging(level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger("ring_summarizer")
    logger.setLevel(level)
    redactor = RedactingFilter()
    if not any(isinstance(f, RedactingFilter) for f in logger.filters):
        logger.addFilter(redactor)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
        handler.addFilter(redactor)
        logger.addHandler(handler)
    else:
        for existing_handler in logger.handlers:
            if not any(isinstance(f, RedactingFilter) for f in existing_handler.filters):
                existing_handler.addFilter(redactor)
    return logger
