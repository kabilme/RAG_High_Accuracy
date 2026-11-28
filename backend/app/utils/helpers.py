"""General text, tokenization estimation, and formatting helpers."""

from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def new_id(prefix: str = "") -> str:
    """Generate a compact collision-resistant identifier."""
    uid = uuid.uuid4().hex
    return f"{prefix}_{uid}" if prefix else uid


def estimate_tokens(text: str) -> int:
    """Fast conservative token count estimator when model tokenizer is unavailable.

    Uses ~3.6 chars/token + word adjustment so context packing stays safely within limits.
    """
    if not text:
        return 0
    words = len(text.split())
    char_est = len(text) / 3.6
    return max(1, int(max(words * 1.3, char_est)))


def redact_sensitive_paths(text: str) -> str:
    """Redact local filesystem drive paths from user-facing error details."""
    text = re.sub(r"[A-Za-z]:\\[^\s\"']+", "<local-path>", text)
    text = re.sub(r"/(?:home|Users|root|var|tmp|opt)/[^\s\"']+", "<local-path>", text)
    return text

