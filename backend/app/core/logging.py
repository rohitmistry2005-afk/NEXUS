"""Centralized structured logging with rotation, correlation IDs, and secret redaction."""

from __future__ import annotations

import contextvars
import json
import logging
import re
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

correlation_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "nexus_correlation_id", default="-"
)

_SENSITIVE_KEY_PATTERN = re.compile(
    r"(api[_-]?key|password|passwd|secret|token|authorization|credential)",
    re.IGNORECASE,
)
_SENSITIVE_VALUE_PATTERN = re.compile(
    r"((?:api[_-]?key|password|secret|token|bearer)\s*[:=]\s*)([^\s,;\"']+)",
    re.IGNORECASE,
)


def set_correlation_id(correlation_id: str) -> contextvars.Token[str]:
    return correlation_id_var.set(correlation_id)


def reset_correlation_id(token: contextvars.Token[str]) -> None:
    correlation_id_var.reset(token)


def get_correlation_id() -> str:
    return correlation_id_var.get()


def redact_sensitive_text(text: str) -> str:
    """Mask inline secrets or bearer tokens in log strings."""
    return _SENSITIVE_VALUE_PATTERN.sub(r"\1[REDACTED]", text)


def redact_sensitive_mapping(data: dict[str, Any]) -> dict[str, Any]:
    """Return a shallow-sanitized copy of a dict with sensitive keys redacted."""
    sanitized: dict[str, Any] = {}
    for key, value in data.items():
        if _SENSITIVE_KEY_PATTERN.search(str(key)):
            sanitized[key] = "[REDACTED]"
        elif isinstance(value, dict):
            sanitized[key] = redact_sensitive_mapping(value)
        elif isinstance(value, str):
            sanitized[key] = redact_sensitive_text(value)
        else:
            sanitized[key] = value
    return sanitized


class SensitiveDataFilter(logging.Filter):
    """Logging filter that injects correlation_id and redacts accidental secrets."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.correlation_id = get_correlation_id()
        if isinstance(record.msg, str):
            record.msg = redact_sensitive_text(record.msg)
        if record.args and isinstance(record.args, tuple):
            record.args = tuple(
                redact_sensitive_text(arg) if isinstance(arg, str) else arg for arg in record.args
            )
        elif record.args and isinstance(record.args, dict):
            record.args = redact_sensitive_mapping(record.args)
        return True


class StructuredJsonFormatter(logging.Formatter):
    """Compact single-line JSON log formatter."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "correlation_id": getattr(record, "correlation_id", "-"),
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload["context"] = redact_sensitive_mapping(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(
    *,
    log_dir: Path,
    log_level: str = "INFO",
    max_log_storage_mb: int = 50,
    log_filename: str = "nexus.log",
    backup_count: int = 4,
    logger_name: str = "nexus",
) -> logging.Logger:
    """Configure console and size-bounded rotating file logging."""
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(logger_name)
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    logger.propagate = False

    # Close any existing handlers cleanly before reconfiguring
    shutdown_logging(logger_name=logger_name)

    total_bytes = max(1, max_log_storage_mb) * 1024 * 1024
    # Distribute max_log_storage_mb across active file + backup_count rotated files
    max_bytes_per_file = max(65536, total_bytes // (backup_count + 1))

    formatter = StructuredJsonFormatter()
    data_filter = SensitiveDataFilter()

    file_handler = RotatingFileHandler(
        filename=log_dir / log_filename,
        maxBytes=max_bytes_per_file,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    file_handler.addFilter(data_filter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.addFilter(data_filter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


def shutdown_logging(logger_name: str = "nexus") -> None:
    """Flush and close all handlers attached to the application logger."""
    logger = logging.getLogger(logger_name)
    for handler in list(logger.handlers):
        try:
            handler.flush()
            handler.close()
        finally:
            logger.removeHandler(handler)


def get_logger(name: str = "nexus") -> logging.Logger:
    """Return a child logger under the nexus hierarchy."""
    if name == "nexus" or name.startswith("nexus."):
        return logging.getLogger(name)
    return logging.getLogger(f"nexus.{name}")
