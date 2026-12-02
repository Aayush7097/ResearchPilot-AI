"""Credential-safe, timestamped execution log formatting."""

import os
import re
from collections.abc import Callable
from datetime import datetime, timezone


_TOKEN_PATTERN = re.compile(
    r"(?i)\b(?:gsk_[A-Za-z0-9_-]{6,}|tvly-[A-Za-z0-9_-]{6,}|"
    r"sk-[A-Za-z0-9_-]{8,})\b"
)
_KEY_VALUE_PATTERN = re.compile(
    r"(?i)\b(api[_-]?key|token|secret)\s*[:=]\s*([^\s,;]+)"
)


def sanitize_log_value(value: str | None) -> str:
    """Remove configured API credentials and recognizable token values."""
    if not value:
        return "none"
    sanitized = sanitize_sensitive_text(value)
    return sanitized.replace("\r", " ").replace("\n", " ")[:500]


def sanitize_sensitive_text(value: str) -> str:
    """Redact configured credentials and token-like strings from text."""
    if not value:
        return value
    sanitized = value
    for name in ("GROQ_API_KEY", "TAVILY_API_KEY"):
        secret = os.getenv(name)
        if secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
    sanitized = _TOKEN_PATTERN.sub("[REDACTED]", sanitized)
    sanitized = _KEY_VALUE_PATTERN.sub(r"\1=[REDACTED]", sanitized)
    return sanitized


def log_execution_event(
    observer: Callable[[str], None],
    *,
    task_id: str,
    tool_name: str,
    attempt: int,
    status: str,
    error: str | None = None,
    recovery: str = "none",
    message: str | None = None,
    timestamp: str | None = None,
) -> str:
    """Emit one structured event and return its ISO-8601 UTC timestamp."""
    event_time = timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds")
    fields = [
        event_time,
        f"task_id={sanitize_log_value(task_id)}",
        f"tool={sanitize_log_value(tool_name)}",
        f"attempt={attempt}",
        f"status={sanitize_log_value(status)}",
        f"error={sanitize_log_value(error)}",
        f"recovery={sanitize_log_value(recovery)}",
    ]
    if message:
        fields.append(f"message={sanitize_log_value(message)}")
    observer(" | ".join(fields))
    return event_time
