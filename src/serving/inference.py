"""Online inference helpers bound to the serving_config contract."""

from __future__ import annotations

from typing import Any

import pandas as pd
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.serving.batch_score import (
    DEFAULT_MODEL_PATH,
    DEFAULT_SERVING_CONFIG,
    assign_risk_tier,
    load_model,
    load_serving_config,
)
from src.serving.validation import validate_feature_payload

_MODEL = None
_SERVING_CONFIG: dict | None = None


def reset_caches() -> None:
    global _MODEL, _SERVING_CONFIG
    _MODEL = None
    _SERVING_CONFIG = None


def get_model():
    """Load the model once and cache it."""
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model(DEFAULT_MODEL_PATH)
    return _MODEL


def get_serving_config() -> dict:
    """Load and cache the serving contract (thresholds, version, feature schema)."""
    global _SERVING_CONFIG
    if _SERVING_CONFIG is None:
        _SERVING_CONFIG = load_serving_config(DEFAULT_SERVING_CONFIG)
    return _SERVING_CONFIG


class CustomerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1, max_length=128)
    features: dict[str, Any] = Field(
        description=(
            "Feature map bound to serving_config.json feature_schema. Missing or "
            "unknown columns, wrong types, nulls, NaN and infinity return 422."
        )
    )
    model_version: str | None = None


class RiskResponse(BaseModel):
    customer_id: str
    churn_probability: float
    risk_tier: str
    model_version: str
    threshold: float
    medium_risk: float
    high_risk: float


def predict_risk(req: CustomerRequest) -> RiskResponse:
    """Compute instantaneous churn probability using the serving config contract."""
    config = get_serving_config()
    schema = list(config.get("feature_schema") or [])
    errors = validate_feature_payload(req.features, schema)
    if errors:
        raise HTTPException(status_code=422, detail={"errors": errors})
    model_version = str(config.get("model_version", "unknown"))
    if req.model_version is not None and req.model_version != model_version:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Model version mismatch: request={req.model_version}, serving={model_version}"
            ),
        )
    features = {column: req.features[column] for column in schema} if schema else dict(req.features)
    model = get_model()
    x = pd.DataFrame([features])
    proba = float(model.predict_proba(x)[:, 1][0])
    medium_risk = float(config.get("medium_risk", 0.40))
    high_risk = float(config.get("high_risk", 0.70))
    tier = str(assign_risk_tier(pd.Series([proba]), medium_risk, high_risk).iloc[0])
    return RiskResponse(
        customer_id=req.customer_id,
        churn_probability=proba,
        risk_tier=tier,
        model_version=model_version,
        threshold=float(config.get("threshold", 0.5)),
        medium_risk=medium_risk,
        high_risk=high_risk,
    )
