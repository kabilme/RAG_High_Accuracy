"""Structured application logging configuration without sensitive content leakage."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any


class JsonLineFormatter(logging.Formatter):
    """Formats log records as single-line structured JSON objects."""

    RESERVED_ATTRS = {
        "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
        "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
        "created", "msecs", "relativeCreated", "thread", "threadName", "processName",
        "process", "taskName", "message",
    }

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self.RESERVED_ATTRS and not key.startswith("_"):
                try:
                    json.dumps(value)
                    payload[key] = value
                except TypeError:
                    payload[key] = str(value)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def setup_logging(logs_dir: str | Path, level: str = "INFO") -> None:
    """Configure console + rotating text + rotating JSONL structured logging."""
    log_path = Path(logs_dir)
    log_path.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Avoid duplicate handlers if re-initialized
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()

    text_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(text_fmt)
    root_logger.addHandler(console_handler)

    file_handler = RotatingFileHandler(
        log_path / "rag_app.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(text_fmt)
    root_logger.addHandler(file_handler)

    json_handler = RotatingFileHandler(
        log_path / "rag_events.jsonl",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    json_handler.setFormatter(JsonLineFormatter())
    root_logger.addHandler(json_handler)


def read_recent_logs(logs_dir: str | Path, limit: int = 200, level: str | None = None) -> list[dict[str, Any]]:
    """Read recent structured events from rag_events.jsonl safely."""
    jsonl_file = Path(logs_dir) / "rag_events.jsonl"
    if not jsonl_file.exists():
        return []
    entries: list[dict[str, Any]] = []
    try:
        with jsonl_file.open("r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()[-max(limit * 3, 500):]
        for line in reversed(lines):
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if level and item.get("level", "").upper() != level.upper():
                continue
            entries.append(item)
            if len(entries) >= limit:
                break
    except OSError:
        return []
    return entries

