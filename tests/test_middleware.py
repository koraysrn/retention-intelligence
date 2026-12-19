"""HTTP hardening middleware tests: headers, limits, timeout and concurrency."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from src.config import Settings, settings
from src.serving.api import app
from src.serving.middleware import (
    HardeningMiddleware,
    configure_cors,
    parse_cors_origins,
    reset_rate_limiter,
)


def test_security_headers_on_success_and_error() -> None:
    client = TestClient(app)
    ok = client.get("/health")
    assert ok.status_code == 200
    assert ok.headers["x-content-type-options"] == "nosniff"
    assert ok.headers["x-frame-options"] == "DENY"
    assert ok.headers["referrer-policy"] == "no-referrer"
    assert "default-src 'self'" in ok.headers["content-security-policy"]
    assert "camera=()" in ok.headers["permissions-policy"]

    denied = client.get("/api/summary")
    assert denied.status_code == 401
    assert denied.headers["x-content-type-options"] == "nosniff"


def test_request_body_limit_returns_413(monkeypatch) -> None:
    monkeypatch.setattr(settings, "max_request_body_bytes", 32)
    client = TestClient(app)
    resp = client.post("/api/chat", json={"message": "x" * 100})
    assert resp.status_code == 413


def test_rate_limit_per_origin_and_endpoint(monkeypatch) -> None:
    reset_rate_limiter()
    monkeypatch.setattr(settings, "rate_limit_per_minute", 2)
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/health").status_code == 200
    limited = client.get("/health")
    assert limited.status_code == 429
    assert limited.headers["retry-after"]
    assert limited.headers["x-ratelimit-remaining"] == "0"

    reset_rate_limiter()
    monkeypatch.setattr(settings, "login_rate_limit_per_minute", 1)
    assert client.post("/api/session").status_code == 401
    second = client.post("/api/session")
    assert second.status_code == 429
    reset_rate_limiter()


def test_timeout_returns_504(monkeypatch) -> None:
    monkeypatch.setattr(settings, "request_timeout_seconds", 0.01)
    middleware = HardeningMiddleware(_slow_app(0.2))
    messages = asyncio.run(_call_asgi(middleware))
    start = next(m for m in messages if m["type"] == "http.response.start")
    assert start["status"] == 504
    body = next(m for m in messages if m["type"] == "http.response.body")["body"]
    assert b"timed out" in body


def test_concurrency_limit_returns_503(monkeypatch) -> None:
    monkeypatch.setattr(settings, "max_concurrent_requests", 1)
    monkeypatch.setattr(settings, "request_timeout_seconds", 5.0)
    reset_rate_limiter()

    async def scenario() -> list[dict]:
        release = asyncio.Event()
        entered = asyncio.Event()

        async def blocking_app(scope, receive, send):
            entered.set()
            await release.wait()
            await _ok_send(send)

        middleware = HardeningMiddleware(blocking_app)
        first = asyncio.create_task(_call_asgi(middleware))
        await entered.wait()
        second = await _call_asgi(middleware)
        release.set()
        await first
        return second

    messages = asyncio.run(scenario())
    start = next(m for m in messages if m["type"] == "http.response.start")
    assert start["status"] == 503


def test_cors_disabled_for_same_origin_app() -> None:
    client = TestClient(app)
    resp = client.get("/health", headers={"Origin": "https://evil.example"})
    assert resp.status_code == 200
    assert "access-control-allow-origin" not in resp.headers


def test_cors_explicit_origin_allowlist() -> None:
    assert parse_cors_origins("") == []
    assert parse_cors_origins("https://app.example, https://admin.example/") == [
        "https://app.example",
        "https://admin.example",
    ]
    with pytest.raises(ValueError, match="Wildcard"):
        parse_cors_origins("*")
    with pytest.raises(ValidationError):
        Settings(cors_allowed_origins="*", _env_file=None)

    small = FastAPI()

    @small.get("/hello")
    def hello() -> dict[str, str]:
        return {"ok": "yes"}

    configure_cors(small, ["https://app.example"])
    client = TestClient(small)
    allowed = client.get("/hello", headers={"Origin": "https://app.example"})
    assert allowed.headers["access-control-allow-origin"] == "https://app.example"
    denied = client.get("/hello", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in denied.headers


async def _ok_send(send) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b'{"status":"ok"}'})


def _slow_app(delay: float):
    async def slow(scope, receive, send):
        await asyncio.sleep(delay)
        await _ok_send(send)

    return slow


async def _call_asgi(middleware) -> list[dict]:
    messages: list[dict] = []

    async def send(message: dict) -> None:
        messages.append(message)

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/health",
        "raw_path": b"/health",
        "query_string": b"",
        "headers": [],
        "client": ("test-origin", 12345),
        "server": ("testserver", 80),
    }
    await middleware(scope, receive, send)
    return messages
