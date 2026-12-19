"""Real-time re-engagement flow tests."""

import pytest
from src.streaming.events import (
    Event,
    EventConsumer,
    EventProducer,
    InMemoryEventBus,
    QueueFullError,
)
from src.streaming.flow import RealtimeReengagementFlow


def _flow(**kwargs) -> RealtimeReengagementFlow:
    kwargs.setdefault("consent_lookup", lambda _cid: True)
    return RealtimeReengagementFlow(**kwargs)


def test_cart_abandoned_triggers_reengagement() -> None:
    flow = _flow()
    result = flow.handle_event(Event("cart_abandoned", "C1", {"cart_value": 250.0}))
    assert result["triggered"] is True
    assert result["risk"] > 0.3
    assert result["channels"]  # must not be empty
    assert result["sent"] == 3
    assert len(flow.notifier.sent) == 3  # 3 default channels
    assert len(flow.cdp.events) == 1


def test_consent_missing_blocks_streaming_send() -> None:
    flow = RealtimeReengagementFlow(consent_lookup=lambda _cid: False)
    result = flow.handle_event(Event("cart_abandoned", "C1", {"cart_value": 250.0}))
    assert result["triggered"] is True
    assert result["sent"] == 0
    assert result["blocked_reason"] == "missing_consent"
    assert flow.notifier.sent == []
    assert flow.cdp.events[0]["event"] == "reengagement_blocked"


def test_event_property_consent_is_strictly_parsed() -> None:
    flow = RealtimeReengagementFlow(consent_lookup=lambda _cid: True)
    blocked = flow.handle_event(
        Event("cart_abandoned", "C1", {"cart_value": 10.0, "marketing_opt_in": "maybe"})
    )
    assert blocked["blocked_reason"] == "missing_consent"
    denied = flow.handle_event(
        Event("cart_abandoned", "C1", {"cart_value": 10.0, "marketing_opt_in": False})
    )
    assert denied["blocked_reason"] == "missing_consent"
    allowed = flow.handle_event(
        Event("cart_abandoned", "C1", {"cart_value": 10.0, "marketing_opt_in": "true"})
    )
    assert allowed["sent"] == 3


def test_duplicate_event_is_blocked_by_idempotency() -> None:
    flow = _flow()
    event = Event("cart_abandoned", "C1", {"cart_value": 100.0, "idempotency_key": "evt-1"})
    first = flow.handle_event(event)
    second = flow.handle_event(event)
    assert first["sent"] == 3
    assert second["sent"] == 0
    assert second["duplicate"] is True
    assert len(flow.notifier.sent) == 3


def test_streaming_discount_is_configurable() -> None:
    flow = _flow(discount_pct=15.0)
    result = flow.handle_event(Event("cart_abandoned", "C1", {"cart_value": 100.0}))
    assert "15% discount" in result["message"]
    with pytest.raises(ValueError):
        RealtimeReengagementFlow(discount_pct=50.0)


def test_non_trigger_event_no_action() -> None:
    flow = _flow()
    result = flow.handle_event(Event("session_ended", "C2", {}))
    assert result["triggered"] is False
    assert flow.notifier.sent == []
    assert flow.cdp.events == []


def test_scorer_injection_used() -> None:
    flow = _flow(scorer=lambda features: 0.99)
    result = flow.handle_event(Event("cart_abandoned", "C1", {}))
    assert result["risk"] == 0.99


def test_rule_based_risk_increases_with_cart_value() -> None:
    flow = _flow()
    r1 = flow.handle_event(Event("cart_abandoned", "C1", {"cart_value": 10.0}))
    r2 = flow.handle_event(Event("cart_abandoned", "C1", {"cart_value": 500.0}))
    # second event has both an incremented counter and a higher value -> risk increases
    assert r2["risk"] >= r1["risk"]


def test_run_processes_batch() -> None:
    producer = EventProducer()
    producer.produce(Event("cart_abandoned", "C1", {"cart_value": 10.0}))
    producer.produce(Event("session_ended", "C2", {}))
    flow = _flow()
    results = flow.run(EventConsumer(producer))
    assert len(results) == 2
    assert results[0]["triggered"] is True
    assert results[1]["triggered"] is False


def test_event_bus_queue_limit_applies_backpressure() -> None:
    bus = InMemoryEventBus(max_queue_size=1)
    bus.produce(Event("a", "C1"))
    with pytest.raises(QueueFullError):
        bus.produce(Event("b", "C2"))
    assert bus.pending() == 1
