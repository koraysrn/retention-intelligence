"""PII masking, minimized context and log/audit redaction tests."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from src.agents import actions
from src.serving import profiles
from src.serving.observability import JsonFormatter


def test_customer_context_minimizes_financial_and_pii(monkeypatch) -> None:
    sample = {
        "customer_id": "1",
        "name": "Alice Smith",
        "email": "alice@example.com",
        "country": "UK",
        "age": 41,
        "age_group": "35-44",
        "clv_tier": "high",
        "segment": "loyal",
        "predicted_clv": 1200.0,
        "predicted_clv_tier": "high",
        "predicted_orders_12m": 4.2,
        "cart_abandon_probability": 0.2,
        "discount_sensitivity": 10.0,
        "churn_probability": 0.82,
        "risk_tier": "high",
        "risk_explanation": "recency high",
        "total_orders": 12,
        "total_spend_usd": 5432.0,
        "avg_order_value": 450.0,
        "total_sessions": 80,
        "has_abandoned_cart": 1,
        "is_repeat_customer": 1,
    }
    monkeypatch.setattr(profiles, "customer_profile", lambda cid: sample)
    monkeypatch.setattr(profiles.settings, "llm_allow_financial_context", False)
    context = profiles.customer_context("1")
    assert "alice@example.com" not in context
    assert "Alice" not in context
    assert "5432" not in context
    assert "orders 12" not in context
    assert "high" in context
    assert "82.0%" in context

    monkeypatch.setattr(profiles.settings, "llm_allow_financial_context", True)
    financial_context = profiles.customer_context("1")
    assert "total spend 5,432" in financial_context
    assert "alice@example.com" not in financial_context


def test_audit_log_and_json_logs_redact_pii(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(actions, "AUDIT_LOG", tmp_path / "action_audit.jsonl")
    actions._audit(
        {
            "actor": "tester",
            "email": "alice@example.com",
            "phone": "+90 532 123 45 67",
            "card": "4111111111111111",
            "customer_ids": ["1"],
        }
    )
    raw = (tmp_path / "action_audit.jsonl").read_text(encoding="utf-8")
    assert "alice@example.com" not in raw
    assert "+90 532 123 45 67" not in raw
    assert "4111111111111111" not in raw
    record = json.loads(raw.splitlines()[0])
    assert record["email"] == "[EMAIL]"
    assert record["phone"] == "[PHONE]"
    assert record["card"] == "[CARD]"

    formatter = JsonFormatter()
    log_record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="contact alice@example.com or 555-123-4567",
        args=(),
        exc_info=None,
    )
    log_record.email = "alice@example.com"
    rendered = formatter.format(log_record)
    assert "alice@example.com" not in rendered
    assert "555-123-4567" not in rendered
    payload = json.loads(rendered)
    assert "[EMAIL]" in payload["message"]
    assert payload["email"] == "[EMAIL]"
