"""Structured logging, metrics and health probe tests."""

from __future__ import annotations

import json
import logging

from fastapi.testclient import TestClient
from src.config import settings
from src.serving import api as api_module
from src.serving.observability import (
    JsonFormatter,
    MetricsRegistry,
    RequestContextFilter,
    configure_logging,
    correlation_id_var,
    request_id_var,
    reset_metrics,
)


def test_json_formatter_emits_structured_fields() -> None:
    record = logging.LogRecord(
        "test.logger",
        logging.INFO,
        __file__,
        1,
        "Request completed",
        args=(),
        exc_info=None,
    )
    record.event = "response"
    record.request_id = "req-1"
    record.correlation_id = "corr-1"
    record.status_code = 200
    record.duration_ms = 1.5
    payload = json.loads(JsonFormatter().format(record))
    assert payload["message"] == "Request completed"
    assert payload["event"] == "response"
    assert payload["request_id"] == "req-1"
    assert payload["correlation_id"] == "corr-1"
    assert payload["status_code"] == 200
    assert payload["duration_ms"] == 1.5


def test_request_context_filter_injects_ids() -> None:
    token = request_id_var.set("req-ctx")
    corr_token = correlation_id_var.set("corr-ctx")
    try:
        record = logging.LogRecord("x", logging.INFO, __file__, 1, "msg", (), None)
        assert RequestContextFilter().filter(record) is True
        assert record.request_id == "req-ctx"
        assert record.correlation_id == "corr-ctx"
    finally:
        request_id_var.reset(token)
        correlation_id_var.reset(corr_token)


def test_configure_logging_uses_settings_level(monkeypatch) -> None:
    monkeypatch.setattr(settings, "log_level", "DEBUG")
    configure_logging()
    assert logging.getLogger().level == logging.DEBUG
    monkeypatch.setattr(settings, "log_level", "INFO")
    configure_logging()


def test_request_and_correlation_headers_are_returned() -> None:
    client = TestClient(api_module.app)
    resp = client.get(
        "/health",
        headers={"X-Request-ID": "req-abc", "X-Correlation-ID": "corr-xyz"},
    )
    assert resp.status_code == 200
    assert resp.headers["x-request-id"] == "req-abc"
    assert resp.headers["x-correlation-id"] == "corr-xyz"
    auto = client.get("/health")
    assert auto.headers["x-request-id"]
    assert auto.headers["x-correlation-id"] == auto.headers["x-request-id"]


def test_auth_failures_are_logged_and_counted(caplog) -> None:
    reset_metrics()
    client = TestClient(api_module.app)
    with caplog.at_level(logging.WARNING, logger="src.serving.access"):
        resp = client.get("/api/summary")
    assert resp.status_code == 401
    assert any(record.event == "auth_failure" for record in caplog.records)
    metrics_text = client.get("/metrics").text
    assert "api_auth_failures_total" in metrics_text
    assert 'path="/api/summary"' in metrics_text
    assert "api_requests_total" in metrics_text


def test_metrics_registry_counts_and_histograms() -> None:
    registry = MetricsRegistry()
    registry.inc("requests_total", {"path": "/x"})
    registry.observe("duration_seconds", 0.25, {"path": "/x"})
    rendered = registry.render_prometheus()
    assert 'requests_total{path="/x"} 1' in rendered
    assert 'duration_seconds_sum{path="/x"} 0.25' in rendered
    assert 'duration_seconds_count{path="/x"} 1' in rendered


def test_liveness_and_readiness_endpoints(monkeypatch, tmp_path) -> None:
    client = TestClient(api_module.app)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/health/live").json() == {"status": "ok"}
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ok"
    assert set(body["checks"]) == {
        "raw_data",
        "scores",
        "serving_config",
        "model_artifact",
        "artifact_signature",
    }

    monkeypatch.setattr(api_module, "DEFAULT_MODEL_PATH", tmp_path / "missing.joblib")
    not_ready = client.get("/health/ready")
    assert not_ready.status_code == 503
    assert not_ready.json()["status"] == "not_ready"
    assert not_ready.json()["checks"]["model_artifact"] is False
