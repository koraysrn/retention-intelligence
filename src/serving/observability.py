"""Structured JSON logging, request correlation and Prometheus-style metrics."""

from __future__ import annotations

import contextvars
import json
import logging
import threading
import time
import uuid
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from src.agents.pii import mask_pii, mask_pii_obj
from src.config import settings

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")
correlation_id_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "correlation_id", default=""
)

_LOGGER_EXTRA_FIELDS = (
    "event",
    "method",
    "path",
    "status_code",
    "duration_ms",
    "client",
    "request_id",
    "correlation_id",
    "error",
    "auth_failure",
)


class RequestContextFilter(logging.Filter):
    """Attach the active request and correlation ids to every log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(record, "request_id", ""):
            record.request_id = request_id_var.get()
        if not getattr(record, "correlation_id", ""):
            record.correlation_id = correlation_id_var.get()
        return True


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": mask_pii(record.getMessage()),
        }
        standard = {
            "name",
            "msg",
            "args",
            "levelname",
            "levelno",
            "pathname",
            "filename",
            "module",
            "exc_info",
            "exc_text",
            "stack_info",
            "lineno",
            "funcName",
            "created",
            "msecs",
            "relativeCreated",
            "thread",
            "threadName",
            "processName",
            "process",
            "taskName",
            "message",
            "asctime",
        }
        for field, value in record.__dict__.items():
            if field in standard or field.startswith("_") or value is None:
                continue
            if field == "message":
                continue
            payload[field] = value if isinstance(value, (int, float, bool)) else mask_pii_obj(value)
        if record.exc_info:
            payload["exception"] = mask_pii(self.formatException(record.exc_info))
        return json.dumps(payload, default=str, ensure_ascii=False)


def configure_logging(level: str | None = None) -> None:
    """Configure root logging as JSON and honour settings.log_level."""
    configured = (level or settings.log_level).upper()
    numeric = getattr(logging, configured, logging.INFO)
    root = logging.getLogger()
    root.setLevel(numeric)
    has_json_handler = any(
        isinstance(handler.formatter, JsonFormatter) for handler in root.handlers
    )
    if not has_json_handler:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        handler.addFilter(RequestContextFilter())
        handler.name = "retention_json"
        root.addHandler(handler)
    for existing_handler in root.handlers:
        if isinstance(existing_handler.formatter, JsonFormatter):
            existing_handler.addFilter(RequestContextFilter())


logger = logging.getLogger("src.serving.access")


class MetricsRegistry:
    """Thread-safe minimal Prometheus text-format metrics registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._sums: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self._counts: dict[tuple[str, tuple[tuple[str, str], ...]], int] = defaultdict(int)

    @staticmethod
    def _labels(labels: dict[str, str] | None) -> tuple[tuple[str, str], ...]:
        return tuple(sorted((labels or {}).items()))

    def inc(self, name: str, labels: dict[str, str] | None = None, value: float = 1.0) -> None:
        key = (name, self._labels(labels))
        with self._lock:
            self._counters[key] += value

    def observe(self, name: str, value: float, labels: dict[str, str] | None = None) -> None:
        key = (name, self._labels(labels))
        with self._lock:
            self._sums[key] += value
            self._counts[key] += 1

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            out: dict[str, float] = {}
            for (name, labels), value in self._counters.items():
                out[f"{name}{_format_labels(labels)}"] = value
            for (name, labels), value in self._sums.items():
                out[f"{name}_sum{_format_labels(labels)}"] = value
            for (name, labels), value in self._counts.items():
                out[f"{name}_count{_format_labels(labels)}"] = value
            return out

    def render_prometheus(self) -> str:
        snapshot = self.snapshot()
        lines: list[str] = []
        for key in sorted(snapshot):
            lines.append(f"{key} {snapshot[key]:.6f}".rstrip("0").rstrip("."))
        return "\n".join(lines) + ("\n" if lines else "")


def _format_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    inner = ",".join(f'{key}="{value}"' for key, value in labels)
    return "{" + inner + "}"


metrics = MetricsRegistry()


def reset_metrics() -> None:
    with metrics._lock:
        metrics._counters.clear()
        metrics._sums.clear()
        metrics._counts.clear()


def _metric_path(path: str) -> str:
    if path.startswith("/api/customers/"):
        return "/api/customers/:id"
    if path.startswith("/api/batch-score/"):
        return "/api/batch-score/:id"
    if path.startswith("/api/predict/"):
        return "/api/predict/:id"
    return path


class ObservabilityMiddleware:
    """Assign request ids, log request outcomes and record basic metrics."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        request_id = headers.get("x-request-id") or uuid.uuid4().hex
        correlation_id = headers.get("x-correlation-id") or request_id
        request_token = request_id_var.set(request_id)
        correlation_token = correlation_id_var.set(correlation_id)
        method = str(scope.get("method", "GET"))
        raw_path = str(scope.get("path", "/"))
        metric_path = _metric_path(raw_path)
        client = scope.get("client")
        origin = str(client[0]) if client else "unknown"
        started = time.perf_counter()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = int(message["status"])
                existing = list(message.get("headers", []))
                existing.extend(
                    [
                        (b"x-request-id", request_id.encode()),
                        (b"x-correlation-id", correlation_id.encode()),
                    ]
                )
                message = {**message, "headers": existing}
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            duration = time.perf_counter() - started
            duration_ms = round(duration * 1000, 2)
            labels = {
                "method": method,
                "path": metric_path,
                "status": str(status_code),
            }
            metrics.inc("api_requests_total", labels)
            metrics.observe("api_request_duration_seconds", duration, labels)
            error = status_code >= 400
            auth_failure = status_code in (401, 403)
            if status_code >= 500:
                metrics.inc("api_server_errors_total", {"path": metric_path})
            extra = {
                "event": "auth_failure" if auth_failure else "response",
                "method": method,
                "path": metric_path,
                "status_code": status_code,
                "duration_ms": duration_ms,
                "client": origin,
                "request_id": request_id,
                "correlation_id": correlation_id,
                "error": error,
                "auth_failure": auth_failure,
            }
            if auth_failure:
                metrics.inc("api_auth_failures_total", {"path": metric_path})
                logger.warning("Authentication failed", extra=extra)
            else:
                logger.info("Request completed", extra=extra)
            request_id_var.reset(request_token)
            correlation_id_var.reset(correlation_token)
