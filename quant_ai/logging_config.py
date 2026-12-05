"""Structured logging setup for QUANT AI with secret redaction."""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional


_SECRET_PATTERNS = [
    re.compile(r"(password\s*[=:]\s*)(\S+)", re.IGNORECASE),
    re.compile(r"(token\s*[=:]\s*)(\S+)", re.IGNORECASE),
    re.compile(r"(secret\s*[=:]\s*)(\S+)", re.IGNORECASE),
]


def redact_secrets(text: str) -> str:
    """Mask accidental credentials in log messages."""
    masked = text
    for pattern in _SECRET_PATTERNS:
        masked = pattern.sub(r"\1***REDACTED***", masked)
    return masked


class JsonStructuredFormatter(logging.Formatter):
    """Formats log records as single-line JSON with timestamp and redaction."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_secrets(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        if hasattr(record, "extra_data") and isinstance(record.extra_data, dict):
            payload["data"] = record.extra_data
        return json.dumps(payload, default=str)


def setup_logging(
    log_level: str = "INFO",
    logs_dir: Optional[Path] = None,
    log_filename: str = "quant_ai.log",
) -> logging.Logger:
    """Configure root logger for console + rotating JSON file output."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger = logging.getLogger("quant_ai")
    root_logger.setLevel(level)
    root_logger.handlers.clear()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
    )
    root_logger.addHandler(console_handler)

    if logs_dir is not None:
        logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            logs_dir / log_filename,
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(JsonStructuredFormatter())
        root_logger.addHandler(file_handler)

    root_logger.propagate = False
    return root_logger

