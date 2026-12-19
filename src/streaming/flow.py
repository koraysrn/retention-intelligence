"""Real-time re-engagement flow (streaming consumer).

When an event arrives the feature store is updated; for trigger events (e.g.
cart abandonment) a risk score is computed, a multi-channel message is sent and
the action is tracked in the CDP.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from src.agents.actions import _parse_consent, customer_has_marketing_consent
from src.agents.idempotency import IdempotencyStore
from src.cdp.client import CDPClient
from src.channels.notifier import ChannelNotifier
from src.config import settings
from src.features.online_store import OnlineFeatureStore
from src.streaming.events import Event, EventConsumer, EventProducer

logger = logging.getLogger(__name__)

TRIGGER_EVENTS = {"cart_abandoned"}


class RealtimeReengagementFlow:
    """Event-driven multi-channel re-engagement pipeline."""

    def __init__(
        self,
        store: OnlineFeatureStore | None = None,
        notifier: ChannelNotifier | None = None,
        cdp: CDPClient | None = None,
        scorer: Callable[[dict], float] | None = None,
        consent_lookup: Callable[[str], bool] | None = None,
        idempotency_store: IdempotencyStore | None = None,
        discount_pct: float | None = None,
        max_risk: float | None = None,
    ) -> None:
        self.store = store or OnlineFeatureStore()
        self.notifier = notifier or ChannelNotifier()
        self.cdp = cdp or CDPClient()
        self.scorer = scorer
        self.consent_lookup = consent_lookup
        self.idempotency_store = idempotency_store or IdempotencyStore(
            settings.idempotency_db, settings.idempotency_ttl_seconds
        )
        configured = settings.streaming_discount_pct if discount_pct is None else discount_pct
        if not (0 < float(configured) <= settings.max_discount_pct):
            raise ValueError(
                f"Streaming discount must be between 0 and {settings.max_discount_pct:g}%"
            )
        self.discount_pct = float(configured)
        self.max_risk = max_risk

    def _risk(self, features: dict) -> float:
        if self.scorer is not None:
            return float(self.scorer(features))
        # Rule-based fallback score
        carts = float(features.get("cart_abandoned_count", 0) or 0)
        value = float(features.get("last_cart_value", 0.0) or 0.0)
        return min(0.95, 0.3 + 0.2 * carts + 0.1 * (value > 100))

    def _consent_granted(self, event: Event) -> bool:
        if "marketing_opt_in" in event.properties:
            parsed = _parse_consent(pd.Series([event.properties["marketing_opt_in"]]))
            return bool(parsed is not None and parsed.iloc[0])
        if self.consent_lookup is not None:
            try:
                return bool(self.consent_lookup(event.customer_id))
            except Exception as exc:  # noqa: BLE001 - fail closed
                logger.warning("Consent lookup failed; blocking send: %s", exc)
                return False
        try:
            return bool(customer_has_marketing_consent(event.customer_id))
        except Exception as exc:  # noqa: BLE001 - fail closed
            logger.warning("Consent store unavailable; blocking send: %s", exc)
            return False

    def _idempotency_key(self, event: Event) -> str:
        explicit = event.properties.get("idempotency_key")
        if explicit:
            return str(explicit)
        event_id = event.properties.get("event_id")
        if event_id:
            return f"stream:{event_id}"
        return f"stream:{event.event_type}:{event.customer_id}:{event.timestamp:.6f}"

    def handle_event(self, event: Event) -> dict:
        features = self.store.update_from_event(event)
        if event.event_type not in TRIGGER_EVENTS:
            return {"customer_id": event.customer_id, "triggered": False}

        risk = self._risk(features)
        if not self._consent_granted(event):
            self.cdp.track(
                event.customer_id,
                "reengagement_blocked",
                {"reason": "missing_consent", "risk": risk},
            )
            return {
                "customer_id": event.customer_id,
                "triggered": True,
                "sent": 0,
                "blocked_reason": "missing_consent",
                "risk": risk,
                "channels": [],
            }
        key = self._idempotency_key(event)
        if not self.idempotency_store.consume(key):
            return {
                "customer_id": event.customer_id,
                "triggered": True,
                "sent": 0,
                "duplicate": True,
                "idempotency_key": key,
                "risk": risk,
                "channels": [],
            }
        cart_value = float(event.properties.get("cart_value", 0.0))
        message = (
            f"Hello, you still have {cart_value:.0f} TRY worth of items in your cart. "
            f"Complete your purchase with a special {self.discount_pct:g}% discount!"
        )
        records = self.notifier.send(event.customer_id, message)
        self.cdp.track(
            event.customer_id,
            "reengagement_sent",
            {"risk": risk, "channels": [r.channel for r in records]},
        )
        return {
            "customer_id": event.customer_id,
            "triggered": True,
            "sent": len(records),
            "idempotency_key": key,
            "risk": risk,
            "channels": [r.channel for r in records],
            "message": message,
        }

    def run(self, consumer: EventConsumer, max_events: int = 100) -> list[dict]:
        results: list[dict] = []
        for event in consumer.poll(max_events):
            results.append(self.handle_event(event))
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming re-engagement demo")
    parser.add_argument("--out", type=Path, default=Path("artifacts/streaming_report.json"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    producer = EventProducer(max_queue_size=settings.streaming_max_queue_size)
    demo_events = [
        Event("cart_abandoned", "C1", {"cart_value": 250.0}),
        Event("session_ended", "C2", {}),
        Event("cart_abandoned", "C1", {"cart_value": 80.0}),
        Event("order_completed", "C3", {"amount": 120.0}),
    ]
    for event in demo_events:
        producer.produce(event)

    flow = RealtimeReengagementFlow(consent_lookup=lambda _cid: True)
    results = flow.run(EventConsumer(producer))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info("Report saved: %s", args.out)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
