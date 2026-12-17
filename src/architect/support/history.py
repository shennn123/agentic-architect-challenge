"""Contact history, used by the repeat-contact rule."""

import sqlite3
import threading
from datetime import UTC, timedelta
from pathlib import Path

from architect.support.models import Email


class ContactHistory:
    """SQLite store of who wrote and when. Safe to share between threads."""

    def __init__(self, path: Path | str = ":memory:") -> None:
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False)
        with self._lock, self._db:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS contacts ("
                "message_id TEXT PRIMARY KEY, sender TEXT NOT NULL, received_at REAL NOT NULL)"
            )
            self._db.execute(
                "CREATE INDEX IF NOT EXISTS by_sender ON contacts (sender, received_at)"
            )

    def record(self, email: Email) -> None:
        """Store a contact. A redelivered message id is counted once."""
        with self._lock, self._db:
            self._db.execute(
                "INSERT OR IGNORE INTO contacts VALUES (?, ?, ?)",
                (email.message_id, _address(email.sender), _timestamp(email)),
            )

    def count_recent(self, email: Email, days: int) -> int:
        """Count the sender's contacts in the window that ends with this email."""
        end = _timestamp(email)
        start = end - timedelta(days=days).total_seconds()
        with self._lock:
            row = self._db.execute(
                "SELECT COUNT(*) FROM contacts WHERE sender = ? AND received_at BETWEEN ? AND ?",
                (_address(email.sender), start, end),
            ).fetchone()
        return row[0]

    def close(self) -> None:
        self._db.close()


def _address(sender: str) -> str:
    return sender.strip().lower()


def _timestamp(email: Email) -> float:
    return email.received_at.astimezone(UTC).timestamp()
