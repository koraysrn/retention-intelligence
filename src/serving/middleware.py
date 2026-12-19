"""HTTP hardening middleware: rate limits, body limits, timeouts and headers.

The limiter is intentionally process-local for the prototype. Production
deployments should back the same key scheme with Redis or an API gateway.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.config import settings

SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": (
        "default-src 'self'; "
        "script-src 'self'; "
        "style-src 'self' 'unsafe-inline'; "
        "img-src 'self' data:; "
        "font-src 'self'; "
        "connect-src 'self'; "
        "object-src 'none'; "
        "base-uri 'self'; "
        "form-action 'self'; "
        "frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}


class RateLimiter:
    """Fixed-window in-memory rate limiter keyed by origin and endpoint bucket."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self.window_seconds = window_seconds
        self._hits: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str, limit: int) -> tuple[bool, int, int]:
        """Return (allowed, remaining, retry_after_seconds)."""
        now = time.monotonic()
        with self._lock:
            count, reset_at = self._hits.get(key, (0, now))
            if now >= reset_at:
                count, reset_at = 0, now + self.window_seconds
            if count >= limit:
                self._hits[key] = (count, reset_at)
                return False, 0, max(1, int(reset_at - now))
            count += 1
            self._hits[key] = (count, reset_at)
            if len(self._hits) > 10_000:
                self._hits = {k: v for k, v in self._hits.items() if v[1] > now}
            return True, max(0, limit - count), 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


_RATE_LIMITER = RateLimiter()


def reset_rate_limiter() -> None:
    """Clear in-memory rate limit counters (tests and worker restarts)."""
    _RATE_LIMITER.reset()


def parse_cors_origins(raw: str) -> list[str]:
    """Parse an explicit comma-separated origin allowlist; wildcard is rejected."""
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    if any("*" in origin for origin in origins):
        raise ValueError("Wildcard CORS origins are not allowed")
    return origins


def configure_cors(app: FastAPI, origins: list[str]) -> None:
    """Enable explicit CORS only when separate origins are configured."""
    if not origins:
        return
    if any("*" in origin for origin in origins):
        raise ValueError("Wildcard CORS origins are not allowed")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "Idempotency-Key"],
        expose_headers=["X-Request-ID"],
        max_age=600,
    )


def _bucket_and_limit(path: str) -> tuple[str, int]:
    if path.startswith("/api/chat"):
        return "chat", settings.rate_limit_chat_per_minute
    if path.startswith("/api/session"):
        return "session", settings.login_rate_limit_per_minute
    return "default", settings.rate_limit_per_minute


def _with_security_headers(headers: list[tuple[bytes, bytes]]) -> list[tuple[bytes, bytes]]:
    existing = {key.lower() for key, _ in headers}
    merged = list(headers)
    for name, value in SECURITY_HEADERS.items():
        if name.lower().encode() not in existing:
            merged.append((name.encode(), value.encode()))
    return merged


class HardeningMiddleware:
    """ASGI middleware enforcing headers, rate limits, body caps and timeouts."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None
        self._semaphore_limit: int | None = None

    def _get_semaphore(self) -> asyncio.Semaphore:
        loop = asyncio.get_running_loop()
        limit = max(1, settings.max_concurrent_requests)
        if (
            self._semaphore is None
            or self._semaphore_loop is not loop
            or self._semaphore_limit != limit
        ):
            self._semaphore = asyncio.Semaphore(limit)
            self._semaphore_loop = loop
            self._semaphore_limit = limit
        return self._semaphore

    async def _send_json(
        self,
        send: Send,
        status: int,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload).encode()
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ]
        for name, value in (extra_headers or {}).items():
            headers.append((name.lower().encode(), str(value).encode()))
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": _with_security_headers(headers),
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        max_body = settings.max_request_body_bytes
        content_length = headers.get("content-length")
        if content_length:
            try:
                if int(content_length) > max_body:
                    await self._send_json(send, 413, {"detail": "Request body too large"})
                    return
            except ValueError:
                await self._send_json(send, 400, {"detail": "Invalid Content-Length"})
                return

        client = scope.get("client")
        origin = str(client[0]) if client else "unknown"
        bucket, limit = _bucket_and_limit(path)
        allowed, remaining, retry_after = _RATE_LIMITER.check(f"{origin}:{bucket}", limit)
        if not allowed:
            await self._send_json(
                send,
                429,
                {"detail": "Rate limit exceeded"},
                {
                    "Retry-After": str(retry_after),
                    "X-RateLimit-Limit": str(limit),
                    "X-RateLimit-Remaining": "0",
                },
            )
            return

        response_started = False

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
                message = {
                    **message,
                    "headers": _with_security_headers(list(message.get("headers", []))),
                }
            if message["type"] == "http.response.body":
                message = {
                    **message,
                    "headers": message.get("headers", [])
                    + [
                        (b"x-ratelimit-limit", str(limit).encode()),
                        (b"x-ratelimit-remaining", str(remaining).encode()),
                    ],
                }
            await send(message)

        received = 0

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > max_body:
                    raise _PayloadTooLargeError
            return message

        semaphore = self._get_semaphore()
        if semaphore.locked():
            await self._send_json(send, 503, {"detail": "Too many concurrent requests"})
            return

        acquired = False
        try:
            await asyncio.wait_for(semaphore.acquire(), timeout=settings.request_timeout_seconds)
            acquired = True
            await asyncio.wait_for(
                self.app(scope, limited_receive, tracking_send),
                timeout=settings.request_timeout_seconds,
            )
        except _PayloadTooLargeError:
            if not response_started:
                await self._send_json(send, 413, {"detail": "Request body too large"})
        except TimeoutError:
            if not response_started:
                await self._send_json(send, 504, {"detail": "Request timed out"})
        finally:
            if acquired:
                semaphore.release()


class _PayloadTooLargeError(Exception):
    """Raised internally when a streamed request body exceeds the configured cap."""
