"""Structured JSON logging with a trace id that follows one unit of work."""

import json
import logging
import os
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

_trace_id: ContextVar[str] = ContextVar("trace_id", default="-")
_logger = logging.getLogger("architect")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging() -> None:
    """Send JSON logs to stderr so that stdout stays clean for results."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JsonFormatter())
    _logger.handlers = [handler]
    _logger.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    _logger.propagate = False


def log_event(event: str, *, level: int = logging.INFO, **fields: Any) -> None:
    """Log one event. Callers must not pass message bodies or other personal data."""
    _logger.log(level, event, extra={"fields": {"trace_id": _trace_id.get(), **fields}})


@contextmanager
def trace(trace_id: str | None = None) -> Iterator[str]:
    """Tag every event logged inside the block with the same id."""
    value = trace_id or uuid.uuid4().hex[:12]
    token = _trace_id.set(value)
    try:
        yield value
    finally:
        _trace_id.reset(token)


@contextmanager
def timed(event: str, **fields: Any) -> Iterator[dict[str, Any]]:
    """Log an event with its duration and outcome. The yielded dict takes extra fields."""
    extra: dict[str, Any] = {}
    start = time.perf_counter()
    outcome = "ok"
    try:
        yield extra
    except Exception as exc:
        outcome = type(exc).__name__
        raise
    finally:
        elapsed = round((time.perf_counter() - start) * 1000)
        log_event(event, outcome=outcome, duration_ms=elapsed, **fields, **extra)
