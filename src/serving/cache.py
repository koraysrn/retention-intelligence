"""Small TTL cache used by serving data and dashboard aggregates."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from src.config import settings


class TTLCache:
    """In-process TTL cache with an injectable clock for tests."""

    def __init__(
        self,
        ttl_getter: Callable[[], float] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._ttl_getter = ttl_getter or (lambda: float(settings.cache_ttl_seconds))
        self._clock = clock or time.monotonic
        self._entries: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if self._clock() >= expires_at:
            self._entries.pop(key, None)
            return None
        return value

    def set(self, key: str, value: Any, ttl: float | None = None) -> None:
        seconds = self._ttl_getter() if ttl is None else float(ttl)
        self._entries[key] = (self._clock() + seconds, value)

    def clear(self) -> None:
        self._entries.clear()
