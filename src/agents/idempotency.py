"""Durable, atomic idempotency store backed by SQLite.

SQLite with ``BEGIN IMMEDIATE`` gives multi-process atomicity without an
external service, while keeping a Redis/Postgres-compatible interface for
production deployments. Keys carry a TTL so retries are bounded in time.
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path


class IdempotencyStore:
    """Atomically reserve idempotency keys with a TTL."""

    def __init__(self, path: Path | str, ttl_seconds: int = 86_400) -> None:
        self.path = Path(path)
        self.ttl_seconds = int(ttl_seconds)
        self._ensure_schema()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        conn.execute("PRAGMA busy_timeout = 30000")
        return conn

    def _ensure_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS idempotency_keys ("
                "key TEXT PRIMARY KEY, expires_at REAL NOT NULL)"
            )
        finally:
            conn.close()

    def consume(self, key: str) -> bool:
        """Reserve ``key``; return False when an unexpired reservation exists."""
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT expires_at FROM idempotency_keys WHERE key = ?", (key,)
            ).fetchone()
            if row is not None and float(row[0]) > now:
                conn.execute("ROLLBACK")
                return False
            if row is not None:
                conn.execute("DELETE FROM idempotency_keys WHERE key = ?", (key,))
            conn.execute(
                "INSERT INTO idempotency_keys (key, expires_at) VALUES (?, ?)",
                (key, now + self.ttl_seconds),
            )
            conn.execute("COMMIT")
            return True
        except sqlite3.IntegrityError:
            conn.execute("ROLLBACK")
            return False
        except Exception:
            conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    def release(self, key: str) -> None:
        """Remove a reservation so a failed send can be retried."""
        conn = self._connect()
        try:
            conn.execute("DELETE FROM idempotency_keys WHERE key = ?", (key,))
        finally:
            conn.close()
