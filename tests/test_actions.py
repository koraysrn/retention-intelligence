"""Agent action (tools) tests."""

import json

import pandas as pd
import pytest
from src.agents import actions
from src.agents.actions import (
    execute_tool,
    list_risk_segments,
    parse_mock_tool_call,
    send_coupon_to_risk_segment,
)
from src.channels.notifier import ChannelNotifier


def _scores() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C3", "C4"],
            "churn_probability": [0.9, 0.8, 0.5, 0.2],
            "risk_tier": ["high", "high", "medium", "low"],
            "marketing_opt_in": [True, True, True, False],
            "model_version": ["test-v1", "test-v1", "test-v1", "test-v1"],
        }
    )


def test_send_coupon_creates_and_sends() -> None:
    notifier = ChannelNotifier(enabled_channels=["email"])
    result = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        channel="email",
        notifier=notifier,
        scores=_scores(),
        confirm=True,
        idempotency_key="test-send-1",
    )
    assert result["sent"] == 2  # 2 high-risk, consenting customers
    assert result["discount_pct"] == 15.0
    assert len(result["coupon_codes"]) == 2
    assert len(notifier.sent) == 2
    assert "COUPON-" in notifier.sent[0].content


def test_send_coupon_requires_confirmation() -> None:
    result = send_coupon_to_risk_segment(
        discount_pct=15, validity_days=7, scores=_scores(), confirm=False
    )
    assert result["sent"] == 0
    assert result["requires_confirmation"] is True


def test_send_coupon_is_idempotent() -> None:
    notifier = ChannelNotifier(enabled_channels=["email"])
    first = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        notifier=notifier,
        scores=_scores(),
        confirm=True,
        idempotency_key="same-key",
    )
    second = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        notifier=notifier,
        scores=_scores(),
        confirm=True,
        idempotency_key="same-key",
    )
    assert first["sent"] == 2
    assert second["sent"] == 0
    assert second["duplicate"] is True
    assert len(notifier.sent) == 2


def test_send_coupon_respects_consent() -> None:
    scores = _scores()
    scores.loc[scores["customer_id"] == "C2", "marketing_opt_in"] = False
    notifier = ChannelNotifier(enabled_channels=["email"])
    result = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        notifier=notifier,
        scores=scores,
        confirm=True,
        idempotency_key="consent-test",
    )
    assert result["sent"] == 1


def test_send_coupon_blocks_without_consent_source(monkeypatch, tmp_path) -> None:
    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(actions, "AUDIT_LOG", audit_path)
    scores = _scores().drop(columns=["marketing_opt_in"])
    notifier = ChannelNotifier(enabled_channels=["email"])
    result = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        notifier=notifier,
        scores=scores,
        consent=pd.DataFrame(columns=["customer_id", "marketing_opt_in"]),
        confirm=True,
        idempotency_key="missing-consent-source",
    )
    assert result["sent"] == 0
    assert result["blocked_reason"] == "missing_consent"
    assert len(notifier.sent) == 0
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert records[-1]["reason"] == "missing_consent"
    assert records[-1]["sent"] == 0


def test_send_coupon_blocks_on_unreadable_consent(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(actions, "AUDIT_LOG", tmp_path / "audit.jsonl")
    scores = _scores().drop(columns=["marketing_opt_in"])
    consent = pd.DataFrame(
        {"customer_id": ["C1", "C2", "C3", "C4"], "marketing_opt_in": ["yes", "maybe", "no", "no"]}
    )
    notifier = ChannelNotifier(enabled_channels=["email"])
    result = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        notifier=notifier,
        scores=scores,
        consent=consent,
        confirm=True,
        idempotency_key="unreadable-consent",
    )
    assert result["sent"] == 0
    assert result["blocked_reason"] == "missing_consent"
    assert len(notifier.sent) == 0


def test_send_coupon_uses_customer_source_consent(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(actions, "AUDIT_LOG", tmp_path / "audit.jsonl")
    scores = _scores().drop(columns=["marketing_opt_in"])
    consent = pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C3", "C4"],
            "marketing_opt_in": [True, False, True, False],
        }
    )
    notifier = ChannelNotifier(enabled_channels=["email"])
    result = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        notifier=notifier,
        scores=scores,
        consent=consent,
        confirm=True,
        idempotency_key="customer-source-consent",
    )
    assert result["sent"] == 1
    assert result["consent_source"] == "customer_source"


def test_send_coupon_respects_budget() -> None:
    notifier = ChannelNotifier(enabled_channels=["email"])
    result = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        notifier=notifier,
        scores=_scores(),
        confirm=True,
        idempotency_key="budget-test",
        budget_limit=50,
        cost_per_coupon=50,
    )
    assert result["sent"] == 1


def test_send_coupon_invalid_discount_raises() -> None:
    with pytest.raises(ValueError):
        send_coupon_to_risk_segment(40, 7, scores=_scores())


def test_send_coupon_invalid_validity_raises() -> None:
    with pytest.raises(ValueError):
        send_coupon_to_risk_segment(15, 0, scores=_scores())
    with pytest.raises(ValueError):
        send_coupon_to_risk_segment(15, 999, scores=_scores())


def test_action_bounds_use_configuration(monkeypatch) -> None:
    from src.agents import actions as actions_module
    from src.config import settings

    monkeypatch.setattr(settings, "max_discount_pct", 20.0)
    with pytest.raises(ValueError):
        send_coupon_to_risk_segment(25, 7, scores=_scores())
    result = execute_tool(
        "send_coupon_to_risk_segment",
        {"discount_pct": 25, "validity_days": 7, "channel": "email"},
        scores=_scores(),
        confirm=True,
    )
    assert result["sent"] == 0
    assert result["blocked_reason"] == "invalid_arguments"

    monkeypatch.setattr(settings, "max_discount_pct", 30.0)
    monkeypatch.setattr(settings, "action_max_validity_days", 14)
    result = execute_tool(
        "send_coupon_to_risk_segment",
        {"discount_pct": 15, "validity_days": 30, "channel": "email"},
        scores=_scores(),
        confirm=True,
    )
    assert result["sent"] == 0
    assert result["blocked_reason"] == "invalid_arguments"
    assert actions_module.MAX_DISCOUNT_PCT == 30.0


def test_idempotency_key_is_optional_and_server_generated(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(actions, "AUDIT_LOG", tmp_path / "audit.jsonl")
    notifier = ChannelNotifier(enabled_channels=["email"])
    result = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        notifier=notifier,
        scores=_scores(),
        confirm=True,
    )
    assert result["sent"] == 2
    assert result["idempotency_key"]
    assert result["idempotency_key_generated"] is True


def test_send_coupon_rejects_invalid_channel(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(actions, "AUDIT_LOG", tmp_path / "audit.jsonl")
    notifier = ChannelNotifier(enabled_channels=["email"])
    result = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        channel="fax",
        notifier=notifier,
        scores=_scores(),
        confirm=True,
        idempotency_key="invalid-channel",
    )
    assert result["sent"] == 0
    assert result["blocked_reason"] == "invalid_channel"
    assert "Invalid channel" in result["message"]
    assert len(notifier.sent) == 0
    tool_result = execute_tool(
        "send_coupon_to_risk_segment",
        {"discount_pct": 15, "validity_days": 7, "channel": "fax", "confirm": True},
        scores=_scores(),
        confirm=True,
    )
    assert tool_result["sent"] == 0
    assert tool_result["blocked_reason"] == "invalid_channel"


def test_send_count_uses_actual_delivery_records(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(actions, "AUDIT_LOG", tmp_path / "audit.jsonl")
    notifier = ChannelNotifier(enabled_channels=["sms"])
    result = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        channel="email",
        notifier=notifier,
        scores=_scores(),
        confirm=True,
        idempotency_key="no-delivery",
    )
    assert result["sent"] == 0
    assert result["coupon_codes"] == []
    assert result["total_sent"] == 0
    assert result["partial_success"] is False


def test_partial_delivery_is_reported_in_result_and_audit(monkeypatch, tmp_path) -> None:
    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setattr(actions, "AUDIT_LOG", audit_path)

    class FlakyNotifier(ChannelNotifier):
        def send(self, customer_id, message, channels=None):
            if customer_id == "C2":
                return []
            return super().send(customer_id, message, channels=channels)

    notifier = FlakyNotifier(enabled_channels=["email"])
    result = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        channel="email",
        notifier=notifier,
        scores=_scores(),
        confirm=True,
        idempotency_key="partial-delivery",
    )
    assert result["sent"] == 1
    assert result["requested_recipients"] == 2
    assert result["delivered_recipients"] == 1
    assert result["partial_success"] is True
    assert result["channel_results"]["email"] == {"sent": 1, "failed": 1}
    record = json.loads(audit_path.read_text(encoding="utf-8").splitlines()[-1])
    assert record["channel_results"]["email"] == {"sent": 1, "failed": 1}
    assert record["partial_success"] is True


def test_high_risk_customers_sorted_by_probability(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(actions, "AUDIT_LOG", tmp_path / "audit.jsonl")
    scores = pd.DataFrame(
        {
            "customer_id": ["C1", "C2", "C3", "C4"],
            "churn_probability": [0.80, 0.95, 0.50, 0.20],
            "risk_tier": ["high", "high", "medium", "low"],
            "marketing_opt_in": [True, True, True, False],
            "model_version": ["test-v1"] * 4,
        }
    )
    notifier = ChannelNotifier(enabled_channels=["email"])
    result = send_coupon_to_risk_segment(
        discount_pct=15,
        validity_days=7,
        notifier=notifier,
        scores=scores,
        confirm=True,
        idempotency_key="sorted-risk",
        max_recipients=1,
    )
    assert result["sent"] == 1
    assert notifier.sent[0].customer_id == "C2"


def test_list_risk_segments() -> None:
    result = list_risk_segments(scores=_scores())
    assert result["available"] is True
    assert result["segments"] == {"high": 2, "medium": 1, "low": 1}


def test_execute_tool_dispatch() -> None:
    result = execute_tool("list_risk_segments", {}, scores=_scores())
    assert result["segments"]["high"] == 2


def test_execute_tool_ignores_llm_confirm_flag(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(actions, "AUDIT_LOG", tmp_path / "audit.jsonl")
    notifier = ChannelNotifier(enabled_channels=["email"])
    result = execute_tool(
        "send_coupon_to_risk_segment",
        {
            "discount_pct": 15,
            "validity_days": 7,
            "channel": "email",
            "confirm": True,
            "idempotency_key": "llm-key",
        },
        scores=_scores(),
        notifier=notifier,
        confirm=False,
        idempotency_key=None,
    )
    assert result["sent"] == 0
    assert result["requires_confirmation"] is True
    assert len(notifier.sent) == 0


def test_execute_tool_uses_server_idempotency_key(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(actions, "AUDIT_LOG", tmp_path / "audit.jsonl")
    notifier = ChannelNotifier(enabled_channels=["email"])
    result = execute_tool(
        "send_coupon_to_risk_segment",
        {
            "discount_pct": 15,
            "validity_days": 7,
            "channel": "email",
            "confirm": False,
            "idempotency_key": "llm-key",
        },
        scores=_scores(),
        notifier=notifier,
        confirm=True,
        idempotency_key="http-key",
    )
    assert result["sent"] == 2
    assert result["idempotency_key"] == "http-key"


def test_execute_tool_unknown_raises() -> None:
    with pytest.raises(ValueError, match="Unknown tool"):
        execute_tool("unknown", {})


def test_parse_mock_tool_call_coupon() -> None:
    calls = parse_mock_tool_call("send a 10-15% discount coupon to high-risk customers for 7 days")
    assert len(calls) == 1
    assert calls[0]["name"] == "send_coupon_to_risk_segment"
    assert calls[0]["arguments"]["discount_pct"] == 15
    assert calls[0]["arguments"]["validity_days"] == 7


def test_parse_mock_tool_call_segments() -> None:
    calls = parse_mock_tool_call("list the risk segments")
    assert len(calls) == 1
    assert calls[0]["name"] == "list_risk_segments"


def test_parse_mock_no_action() -> None:
    assert parse_mock_tool_call("hello") == []
