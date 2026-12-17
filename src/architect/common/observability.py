"""Structured JSON logging with a trace id that follows one unit of work."""

import json
import logging
import math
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


class RunStats(logging.Handler):
    """Adds up the logged events of a run, so metrics and logs can never disagree."""

    def __init__(self) -> None:
        super().__init__()
        self._events: dict[str, list[dict[str, Any]]] = {"llm_call": [], "ticket": []}

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage() in self._events:
            self._events[record.getMessage()].append(record.fields)

    def summary(self) -> dict[str, Any]:
        calls, tickets = self._events["llm_call"], self._events["ticket"]
        result: dict[str, Any] = {
            "llm_calls": len(calls),
            "llm_failures": sum(call["outcome"] != "ok" for call in calls),
            "input_tokens": sum(call.get("input_tokens") or 0 for call in calls),
            "output_tokens": sum(call.get("output_tokens") or 0 for call in calls),
            "llm_call_ms": _percentiles([call["duration_ms"] for call in calls]),
        }
        if tickets:
            result["tickets"] = len(tickets)
            result["ticket_ms"] = _percentiles([ticket["duration_ms"] for ticket in tickets])
        return result


def _percentiles(values: list[int]) -> dict[str, int]:
    """Nearest-rank percentiles. Durations include waiting for the rate limiter and retries."""
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "p50": ordered[math.ceil(0.50 * len(ordered)) - 1],
        "p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "max": ordered[-1],
    }


@contextmanager
def collect_stats() -> Iterator[RunStats]:
    """Collect statistics for everything that runs inside the block."""
    stats = RunStats()
    previous_level = _logger.level
    _logger.addHandler(stats)
    _logger.setLevel(logging.INFO)
    try:
        yield stats
    finally:
        _logger.removeHandler(stats)
        _logger.setLevel(previous_level)


def configure_logging() -> None:
    """Send JSON logs to stderr so that stdout stays clean for results."""
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JsonFormatter())
    handler.setLevel(os.getenv("LOG_LEVEL", "INFO").upper())
    _logger.handlers = [handler]
    _logger.setLevel(logging.INFO)  # the level above only limits what is printed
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
