"""Agent tools (function calling) with consent, budget and idempotency guards.

A natural-language command is translated into a concrete action, e.g. "send a
coupon to every risky customer". The action layer is deliberately conservative:

- explicit ``confirm=True`` is required (human approval step),
- only customers with explicit marketing consent are contacted; the action is
  blocked when consent data is missing or unreadable,
- the recipient count and spend are capped,
- idempotency keys prevent duplicate sends,
- every action is appended to an audit log with actor/model version.
"""

from __future__ import annotations

import fcntl
import json
import re
import threading
import uuid
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from src.agents.guardrails import run_tool_guardrails
from src.agents.idempotency import IdempotencyStore
from src.agents.pii import mask_pii_obj
from src.agents.tool_validation import parse_coupon_arguments
from src.channels.notifier import VALID_CHANNELS, ChannelNotifier
from src.config import settings

MAX_DISCOUNT_PCT = 30.0
AUDIT_LOG = settings.artifacts_dir / "action_audit.jsonl"
_AUDIT_LOCK = threading.Lock()
_TRUE_CONSENT_VALUES = {"true", "1", "yes", "y", "t"}
_FALSE_CONSENT_VALUES = {"false", "0", "no", "n", "f"}

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "send_coupon_to_risk_segment",
            "description": (
                "Creates a discount coupon and sends it to consenting high-risk customers. "
                "Requires explicit human confirmation (confirm=true) and an idempotency key."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "discount_pct": {
                        "type": "number",
                        "description": "Discount percentage between 0 and 30",
                    },
                    "validity_days": {
                        "type": "integer",
                        "description": "Coupon validity in days (e.g. 7)",
                    },
                    "channel": {
                        "type": "string",
                        "enum": ["email", "sms", "push"],
                        "description": "Delivery channel",
                    },
                    "confirm": {
                        "type": "boolean",
                        "description": "Must be true; the caller confirms the action.",
                    },
                    "idempotency_key": {
                        "type": "string",
                        "description": "Unique key so a retry cannot send twice.",
                    },
                },
                "required": ["discount_pct", "validity_days", "channel", "confirm"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_risk_segments",
            "description": "Lists the number of customers in each risk segment.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def _load_scores() -> pd.DataFrame:
    path = settings.data_processed / "scores.parquet"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_parquet(path)


def _load_consent() -> pd.DataFrame:
    """Return ``customer_id`` + marketing consent from the customer source."""
    path = settings.ecommerce_data
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(
            path, usecols=["customer_id", "marketing_opt_in"], dtype={"customer_id": str}
        )
    except Exception:  # noqa: BLE001
        return pd.DataFrame()


def _parse_consent(series: pd.Series) -> pd.Series | None:
    """Strictly parse consent flags; return ``None`` when any value is unreadable."""
    if series.isna().any():
        return None
    if pd.api.types.is_bool_dtype(series):
        return series.astype(bool)
    if pd.api.types.is_numeric_dtype(series):
        if not series.isin([0, 1]).all():
            return None
        return series.astype(int).astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    if not normalized.isin(_TRUE_CONSENT_VALUES | _FALSE_CONSENT_VALUES).all():
        return None
    return normalized.isin(_TRUE_CONSENT_VALUES)


def customer_has_marketing_consent(customer_id: str, consent: pd.DataFrame | None = None) -> bool:
    """Fail-closed marketing consent lookup for streaming automations."""
    frame = consent if consent is not None else _load_consent()
    if (
        frame is None
        or frame.empty
        or "customer_id" not in frame.columns
        or "marketing_opt_in" not in frame.columns
    ):
        return False
    mask = frame["customer_id"].astype(str) == str(customer_id)
    if not mask.any():
        return False
    parsed = _parse_consent(frame.loc[mask, "marketing_opt_in"])
    if parsed is None:
        return False
    return bool(parsed.all())


def _block_missing_consent(*, actor: str, role: str, model_version: str) -> dict:
    """Block the action and append a rejection record to the audit log."""
    _audit(
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "actor": actor,
            "role": role,
            "action": "send_coupon_to_risk_segment",
            "sent": 0,
            "blocked_reason": "missing_consent",
            "reason": "missing_consent",
            "model_version": model_version,
        }
    )
    return {
        "sent": 0,
        "blocked_reason": "missing_consent",
        "message": "Action blocked: marketing consent data is missing or unreadable.",
    }


def get_idempotency_store() -> IdempotencyStore:
    """Dependency factory for the durable idempotency store."""
    return IdempotencyStore(settings.idempotency_db, settings.idempotency_ttl_seconds)


def _audit(record: dict) -> None:
    """Append an audit record with thread and file locking for safe concurrency."""
    AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(mask_pii_obj(record), ensure_ascii=False) + "\n"
    with _AUDIT_LOCK, AUDIT_LOG.open("a", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def list_risk_segments(scores: pd.DataFrame | None = None) -> dict:
    df = scores if scores is not None else _load_scores()
    if df.empty:
        return {"available": False, "segments": {}}
    dist = df["risk_tier"].value_counts().to_dict()
    return {"available": True, "segments": {str(k): int(v) for k, v in dist.items()}}


def send_coupon_to_risk_segment(
    discount_pct: float,
    validity_days: int,
    channel: str = "email",
    notifier: ChannelNotifier | None = None,
    scores: pd.DataFrame | None = None,
    confirm: bool = False,
    idempotency_key: str | None = None,
    budget_limit: float | None = None,
    max_recipients: int | None = None,
    cost_per_coupon: float | None = None,
    actor: str = "system",
    role: str = "admin",
    consent: pd.DataFrame | None = None,
    idempotency_store: IdempotencyStore | None = None,
) -> dict:
    """Create and send coupons to consenting high-risk customers.

    The action is a no-op unless ``confirm=True``. It never sends more than
    ``max_recipients`` or spends more than ``budget_limit``. ``idempotency_key``
    is optional: when omitted the server generates one and returns it in the
    result. Discount, validity and recipient/budget caps are re-validated at
    send time as well as on entry.
    """
    max_discount = float(settings.max_discount_pct)
    max_validity = int(settings.action_max_validity_days)
    if not (0 < discount_pct <= max_discount):
        raise ValueError(f"Discount must be between 0-{max_discount:g}%")
    if validity_days <= 0 or validity_days > max_validity:
        raise ValueError(f"validity_days must be between 1 and {max_validity}")
    if channel not in VALID_CHANNELS:
        _audit(
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "actor": actor,
                "role": role,
                "action": "send_coupon_to_risk_segment",
                "sent": 0,
                "blocked_reason": "invalid_channel",
                "channel": channel,
            }
        )
        return {
            "sent": 0,
            "blocked_reason": "invalid_channel",
            "message": f"Invalid channel '{channel}'; expected one of {', '.join(VALID_CHANNELS)}.",
        }
    if not confirm:
        return {
            "sent": 0,
            "requires_confirmation": True,
            "message": "Human confirmation required. Re-run with confirm=true.",
        }

    key = idempotency_key or f"auto-{uuid.uuid4().hex}"
    key_generated = not bool(idempotency_key)
    store = idempotency_store or get_idempotency_store()

    df = scores if scores is not None else _load_scores()
    if df.empty:
        return {"sent": 0, "message": "No score data found; run batch scoring first."}
    model_version = str(df.get("model_version", pd.Series(["unknown"])).iloc[0])

    high_risk = df[df["risk_tier"] == "high"].copy()
    high_risk["customer_id"] = high_risk["customer_id"].astype(str)

    # Consent is mandatory: prefer a column on the score frame, else join the
    # customer source. Never assume opt-in when consent data is unavailable.
    consent_source: str
    if "marketing_opt_in" in high_risk.columns:
        consent_mask = _parse_consent(high_risk["marketing_opt_in"])
        if consent_mask is None:
            return _block_missing_consent(actor=actor, role=role, model_version=model_version)
        high_risk = high_risk[consent_mask]
        consent_source = "scores"
    else:
        consent_frame = consent if consent is not None else _load_consent()
        if (
            consent_frame is None
            or consent_frame.empty
            or "customer_id" not in consent_frame.columns
            or "marketing_opt_in" not in consent_frame.columns
        ):
            return _block_missing_consent(actor=actor, role=role, model_version=model_version)
        consent_mask = _parse_consent(consent_frame["marketing_opt_in"])
        if consent_mask is None:
            return _block_missing_consent(actor=actor, role=role, model_version=model_version)
        consent_ids = set(consent_frame.loc[consent_mask, "customer_id"].astype(str))
        high_risk = high_risk[high_risk["customer_id"].isin(consent_ids)]
        consent_source = "customer_source"

    if "churn_probability" in high_risk.columns:
        high_risk = high_risk.sort_values(
            by=["churn_probability", "customer_id"], ascending=[False, True]
        )

    budget = settings.action_budget_limit if budget_limit is None else float(budget_limit)
    limit = settings.action_max_recipients if max_recipients is None else int(max_recipients)
    coupon_cost = (
        settings.action_cost_per_coupon if cost_per_coupon is None else float(cost_per_coupon)
    )
    affordable = int(budget // coupon_cost) if coupon_cost > 0 else limit
    allowed = max(0, min(len(high_risk), limit, affordable))
    if allowed == 0:
        record = {
            "timestamp": datetime.now(UTC).isoformat(),
            "actor": actor,
            "role": role,
            "action": "send_coupon_to_risk_segment",
            "sent": 0,
            "budget_limit": budget,
            "reason": "budget_or_recipient_cap",
            "model_version": str(df.get("model_version", pd.Series(["unknown"])).iloc[0]),
        }
        _audit(record)
        return {
            "sent": 0,
            "budget_exceeded": affordable == 0,
            "budget_limit": budget,
            "cost_per_coupon": coupon_cost,
            "message": "Action blocked by budget/recipient limits.",
        }

    if not store.consume(key):
        return {
            "sent": 0,
            "duplicate": True,
            "idempotency_key": key,
            "message": "Duplicate idempotency key; action was already executed.",
        }

    selected = high_risk.head(allowed)
    notifier = notifier or ChannelNotifier()
    codes: list[str] = []
    sent_ids: list[str] = []
    sent_count = 0
    delivered_by_channel: dict[str, int] = {channel: 0}

    for customer_id in selected["customer_id"].astype(str):
        # Re-validate recipient and budget caps immediately before each send.
        if len(sent_ids) >= limit:
            break
        spent_so_far = len(codes) * coupon_cost
        if coupon_cost > 0 and spent_so_far + coupon_cost > budget:
            break
        code = f"COUPON-{uuid.uuid4().hex[:8].upper()}"
        message = (
            f"Your exclusive {discount_pct:g}% discount coupon: {code} "
            f"(valid for {validity_days} days). Use it on the items you last viewed "
            "or left in your cart."
        )
        records = notifier.send(customer_id, message, channels=[channel])
        if records:
            codes.append(code)
            sent_ids.append(customer_id)
            sent_count += len(records)
            for delivery_record in records:
                record_channel = str(getattr(delivery_record, "channel", channel))
                delivered_by_channel[record_channel] = (
                    delivered_by_channel.get(record_channel, 0) + 1
                )

    failed_recipients = max(0, allowed - len(sent_ids))
    channel_results = {
        name: {"sent": int(count), "failed": int(failed_recipients)}
        for name, count in delivered_by_channel.items()
    }
    partial_success = 0 < len(sent_ids) < allowed

    _audit(
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "actor": actor,
            "role": role,
            "action": "send_coupon_to_risk_segment",
            "customer_ids": sent_ids,
            "discount_pct": float(discount_pct),
            "validity_days": int(validity_days),
            "channel": channel,
            "requested_recipients": int(allowed),
            "sent": int(sent_count),
            "delivered_recipients": int(len(sent_ids)),
            "channel_results": channel_results,
            "partial_success": partial_success,
            "budget_limit": budget,
            "cost_per_coupon": coupon_cost,
            "consent_source": consent_source,
            "idempotency_key": key,
            "idempotency_key_generated": key_generated,
            "model_version": model_version,
        }
    )

    return {
        "sent": int(sent_count),
        "requested_recipients": int(allowed),
        "delivered_recipients": int(len(sent_ids)),
        "channel_results": channel_results,
        "partial_success": partial_success,
        "discount_pct": float(discount_pct),
        "validity_days": int(validity_days),
        "channel": channel,
        "coupon_codes": codes[:5],
        "total_sent": len(notifier.sent),
        "budget_limit": budget,
        "cost_per_coupon": coupon_cost,
        "consent_source": consent_source,
        "idempotency_key": key,
        "idempotency_key_generated": key_generated,
        "model_version": model_version,
    }


def execute_tool(name: str, arguments: dict, **kwargs: Any) -> dict:
    """Translate a tool name and its arguments into a concrete action."""
    if name not in {"send_coupon_to_risk_segment", "list_risk_segments"}:
        raise ValueError(f"Unknown tool: {name}")
    role = str(kwargs.get("role", "admin"))
    confirm = bool(kwargs.get("confirm", False))
    tool_guard = run_tool_guardrails(name, arguments, role=role, confirm=confirm)
    if not tool_guard.passed:
        if "channel_valid" in tool_guard.reasons:
            blocked_reason = "invalid_channel"
            channel = str(arguments.get("channel", "email"))
            message = f"Invalid channel '{channel}'; expected one of {', '.join(VALID_CHANNELS)}."
        elif "tool_allowed" in tool_guard.reasons:
            blocked_reason = "forbidden_role"
            message = f"Role '{role}' is not allowed to call {name}."
        else:
            blocked_reason = "invalid_arguments"
            message = "Invalid tool arguments."
        if name == "send_coupon_to_risk_segment":
            _audit(
                {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "actor": str(kwargs.get("actor", "system")),
                    "role": role,
                    "action": name,
                    "sent": 0,
                    "blocked_reason": blocked_reason,
                    "guardrail_reasons": tool_guard.reasons,
                }
            )
        return {
            "sent": 0,
            "blocked_reason": blocked_reason,
            "message": message,
            "guardrail_reasons": tool_guard.reasons,
        }
    if name == "send_coupon_to_risk_segment":
        parsed, errors = parse_coupon_arguments(
            arguments,
            max_discount_pct=settings.max_discount_pct,
            max_validity_days=settings.action_max_validity_days,
        )
        if parsed is None:
            return {
                "sent": 0,
                "blocked_reason": "invalid_arguments",
                "message": "Invalid tool arguments.",
                "errors": errors,
            }
        return send_coupon_to_risk_segment(
            discount_pct=parsed.discount_pct,
            validity_days=parsed.validity_days,
            channel=parsed.channel,
            notifier=kwargs.get("notifier"),
            scores=kwargs.get("scores"),
            confirm=bool(kwargs.get("confirm", False)),
            idempotency_key=kwargs.get("idempotency_key"),
            budget_limit=kwargs.get("budget_limit"),
            max_recipients=kwargs.get("max_recipients"),
            cost_per_coupon=kwargs.get("cost_per_coupon"),
            actor=str(kwargs.get("actor", "system")),
            role=str(kwargs.get("role", "admin")),
            consent=kwargs.get("consent"),
        )
    if name == "list_risk_segments":
        return list_risk_segments(scores=kwargs.get("scores"))
    raise ValueError(f"Unknown tool: {name}")


def parse_mock_tool_call(message: str) -> list[dict]:
    """Deterministic command parsing when no LLM is available (test/demo fallback)."""
    q = message.lower()
    calls: list[dict] = []

    if ("coupon" in q or "discount" in q or "offer" in q) and (
        "send" in q or "issue" in q or "apply" in q or "trigger" in q
    ):
        m = re.search(r"%?\s*(\d{1,2})\s*[-–]\s*(\d{1,2})", q)
        if m:
            discount = max(int(m.group(1)), int(m.group(2)))
        else:
            m2 = re.search(r"%?\s*(\d{1,2})", q)
            discount = int(m2.group(1)) if m2 else 15
        calls.append(
            {
                "name": "send_coupon_to_risk_segment",
                "arguments": {
                    "discount_pct": discount,
                    "validity_days": 7,
                    "channel": "email",
                    # The deterministic parser never auto-confirms an action.
                    "confirm": False,
                },
            }
        )
    elif "segment" in q or "how many" in q or "list" in q or "breakdown" in q:
        calls.append({"name": "list_risk_segments", "arguments": {}})

    return calls
