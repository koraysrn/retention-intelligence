"""Customer profile helpers and cached data accessors."""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
from fastapi import HTTPException

from src.agents.pii import mask_pii
from src.config import settings
from src.data.loader import load_ecommerce_data

_PROFILES: pd.DataFrame | None = None
_SCORES: pd.DataFrame | None = None
_MODEL_OUTPUTS: pd.DataFrame | None = None
_EXPLANATIONS: dict[str, Any] | None = None
_PROFILES_AT = 0.0
_SCORES_AT = 0.0
_MODEL_OUTPUTS_AT = 0.0
_EXPLANATIONS_AT = 0.0


def _cache_expired(loaded_at: float) -> bool:
    return time.monotonic() - loaded_at >= float(settings.cache_ttl_seconds)


def reset_caches() -> None:
    """Clear profile, score and model-output caches (tests and reloads)."""
    global _PROFILES, _SCORES, _MODEL_OUTPUTS, _EXPLANATIONS
    global _PROFILES_AT, _SCORES_AT, _MODEL_OUTPUTS_AT, _EXPLANATIONS_AT
    _PROFILES = None
    _SCORES = None
    _MODEL_OUTPUTS = None
    _EXPLANATIONS = None
    _PROFILES_AT = 0.0
    _SCORES_AT = 0.0
    _MODEL_OUTPUTS_AT = 0.0
    _EXPLANATIONS_AT = 0.0


def explanations() -> dict[str, Any]:
    global _EXPLANATIONS, _EXPLANATIONS_AT
    if _EXPLANATIONS is None or _cache_expired(_EXPLANATIONS_AT):
        path = settings.artifacts_dir / "model_ecommerce_ensemble" / "explanations.json"
        _EXPLANATIONS = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        _EXPLANATIONS_AT = time.monotonic()
    return _EXPLANATIONS


def mask_name(name: str) -> str:
    if not name:
        return ""
    return f"{name[0]}***"


def mask_email(email: str) -> str:
    return "[EMAIL]" if email else ""


def profiles() -> pd.DataFrame:
    """Return cached raw customer profiles (ecommerce_data.csv) with TTL."""
    global _PROFILES, _PROFILES_AT
    if _PROFILES is None or _cache_expired(_PROFILES_AT):
        _PROFILES = load_ecommerce_data(settings.ecommerce_data)
        _PROFILES_AT = time.monotonic()
    return _PROFILES


def scores() -> pd.DataFrame:
    """Return cached batch scores (scores.parquet) with TTL."""
    global _SCORES, _SCORES_AT
    if _SCORES is None or _cache_expired(_SCORES_AT):
        path = settings.data_processed / "scores.parquet"
        _SCORES = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        _SCORES_AT = time.monotonic()
    return _SCORES


def model_outputs() -> pd.DataFrame:
    """Return cached segmentation / CLV / discount model outputs with TTL."""
    global _MODEL_OUTPUTS, _MODEL_OUTPUTS_AT
    if _MODEL_OUTPUTS is None or _cache_expired(_MODEL_OUTPUTS_AT):
        path = settings.data_processed / "customer_models.parquet"
        _MODEL_OUTPUTS = pd.read_parquet(path) if path.exists() else pd.DataFrame()
        _MODEL_OUTPUTS_AT = time.monotonic()
    return _MODEL_OUTPUTS


def fmt_date(value: Any) -> str | None:
    """Convert a datetime/date value to an ISO-8601 string."""
    if value is None or pd.isna(value):
        return None
    ts = pd.to_datetime(value)
    return str(ts.strftime("%Y-%m-%d"))


def risk_explanation(row: dict) -> str:
    """Explain risk with holdout SHAP top-3 drivers when available."""
    tier = row.get("risk_tier", "low")
    proba = float(row.get("churn_probability", 0.0) or 0.0)
    top = explanations().get(str(row.get("customer_id", "")))
    if top:
        drivers = ", ".join(f"{item['feature']} ({item['direction']})" for item in top[:3])
        return (
            f"Churn probability {proba * 100:.0f}% ({tier}). "
            f"Top model drivers for this customer: {drivers}."
        )
    if tier == "high":
        return (
            f"This customer has a high churn probability ({proba * 100:.0f}%). "
            "Immediate re-engagement is recommended."
        )
    if tier == "medium":
        return (
            f"This customer has a medium churn probability ({proba * 100:.0f}%). "
            "Monitor and consider an offer."
        )
    return (
        f"This customer has a low churn probability ({proba * 100:.0f}%). "
        "Standard retention is sufficient."
    )


def customer_profile(customer_id: str, role: str = "admin") -> dict:
    """Merge the raw profile + batch score into a role-aware customer summary."""
    profile_frame = profiles()
    mask = profile_frame["customer_id"].astype(str) == str(customer_id)
    if not mask.any():
        raise HTTPException(status_code=404, detail="Customer not found")

    row = profile_frame.loc[mask].iloc[0]
    proba = 0.0
    tier = "low"
    score_frame = scores()
    if not score_frame.empty:
        sm = score_frame[score_frame["customer_id"].astype(str) == str(customer_id)]
        if not sm.empty:
            proba = float(sm.iloc[0]["churn_probability"])
            tier = str(sm.iloc[0]["risk_tier"])

    segment = ""
    predicted_clv = None
    predicted_clv_tier = ""
    predicted_orders_12m = None
    cart_abandon_probability = None
    discount_sensitivity = None
    output_frame = model_outputs()
    if not output_frame.empty:
        om = output_frame[output_frame["customer_id"].astype(str) == str(customer_id)]
        if not om.empty:
            r = om.iloc[0]
            segment = str(r.get("segment", "") or "")
            predicted_clv_tier = str(r.get("predicted_clv_tier", "") or "")
            if pd.notna(r.get("predicted_clv")):
                predicted_clv = round(float(r["predicted_clv"]), 2)
            if pd.notna(r.get("predicted_orders_12m")):
                predicted_orders_12m = round(float(r["predicted_orders_12m"]), 3)
            if pd.notna(r.get("cart_abandon_probability")):
                cart_abandon_probability = round(float(r["cart_abandon_probability"]), 4)
            if pd.notna(r.get("discount_sensitivity")):
                discount_sensitivity = round(float(r["discount_sensitivity"]), 1)

    raw_name = str(row.get("name", ""))
    raw_email = str(row.get("email", ""))
    pii_masked = role != "admin"
    profile = {
        "customer_id": str(customer_id),
        "name": mask_name(raw_name) if pii_masked else raw_name,
        "email": mask_email(raw_email) if pii_masked else raw_email,
        "pii_masked": pii_masked,
        "country": str(row.get("country", "")),
        "age": int(row.get("age", 0)),
        "age_group": str(row.get("age_group", "")),
        "clv_tier": str(row.get("clv_tier", "")),
        "signup_date": fmt_date(row.get("signup_date")),
        "first_session_date": fmt_date(row.get("first_session_date")),
        "total_orders": int(row.get("total_orders", 0)),
        "total_spend_usd": round(float(row.get("total_spend_usd", 0.0)), 2),
        "avg_order_value": round(float(row.get("avg_order_value", 0.0)), 2)
        if pd.notna(row.get("avg_order_value"))
        else None,
        "avg_discount_pct": round(float(row.get("avg_discount_pct", 0.0)), 2)
        if pd.notna(row.get("avg_discount_pct"))
        else None,
        "total_sessions": int(row.get("total_sessions", 0)),
        "has_abandoned_cart": int(row.get("has_abandoned_cart", 0)),
        "marketing_opt_in": bool(row.get("marketing_opt_in", False)),
        "is_repeat_customer": int(row.get("is_repeat_customer", 0)),
        "top_category_bought": str(row.get("top_category_bought", ""))
        if pd.notna(row.get("top_category_bought"))
        else None,
        "preferred_device_ord": str(row.get("preferred_device_ord", ""))
        if pd.notna(row.get("preferred_device_ord"))
        else None,
        "preferred_source": str(row.get("preferred_source", ""))
        if pd.notna(row.get("preferred_source"))
        else None,
        "preferred_device_sess": str(row.get("preferred_device_sess", ""))
        if pd.notna(row.get("preferred_device_sess"))
        else None,
        "preferred_source_sess": str(row.get("preferred_source_sess", ""))
        if pd.notna(row.get("preferred_source_sess"))
        else None,
        "preferred_payment": str(row.get("preferred_payment", ""))
        if pd.notna(row.get("preferred_payment"))
        else None,
        "avg_rating_given": round(float(row.get("avg_rating_given", 0.0)), 2)
        if pd.notna(row.get("avg_rating_given"))
        else None,
        "last_order_date": fmt_date(row.get("last_order_date")),
        "last_session_date": fmt_date(row.get("last_session_date")),
        "segment": segment,
        "predicted_clv": predicted_clv,
        "predicted_clv_tier": predicted_clv_tier,
        "predicted_orders_12m": predicted_orders_12m,
        "cart_abandon_probability": cart_abandon_probability,
        "discount_sensitivity": discount_sensitivity,
        "churn_probability": round(proba, 4),
        "risk_tier": tier,
    }
    profile["risk_explanation"] = risk_explanation(profile)
    return profile


def customer_context(customer_id: str | None) -> str:
    """Minimized, PII-free customer context for LLM prompts.

    Financial/order details are sent to a third-party LLM only when the
    explicit ``llm_allow_financial_context`` policy flag is enabled.
    """
    if not customer_id:
        return ""
    try:
        profile = customer_profile(customer_id)
    except HTTPException:
        return ""
    parts = [
        f"risk tier {profile['risk_tier']}",
        f"churn probability {profile['churn_probability'] * 100:.1f}%",
        f"CLV tier {profile['clv_tier']}",
    ]
    if profile.get("segment"):
        parts.append(f"segment {profile['segment']}")
    if profile.get("risk_explanation"):
        parts.append(str(profile["risk_explanation"]))
    if settings.llm_allow_financial_context:
        parts.append(f"orders {profile['total_orders']}")
        parts.append(f"total spend {profile['total_spend_usd']:,.0f}")
        parts.append(f"avg order value {profile.get('avg_order_value')}")
    return mask_pii("; ".join(parts))
