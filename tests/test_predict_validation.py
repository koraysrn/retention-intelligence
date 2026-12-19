"""Online prediction validation tests bound to serving_config feature schema."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from src.config import settings
from src.features.ecommerce import FEATURE_COLUMNS
from src.serving.api import app

ADMIN = {"X-API-Key": settings.api_key}
FEATURES_PATH = settings.data_processed / "customer_features.parquet"


def _payload() -> dict[str, object]:
    if not FEATURES_PATH.exists():
        pytest.skip("customer_features.parquet fixture not present")
    row = pd.read_parquet(FEATURES_PATH).iloc[0]
    features: dict[str, object] = {}
    for col in FEATURE_COLUMNS:
        value = row[col]
        if pd.isna(value):
            features[col] = "MISSING" if col == "country" else 0.0
        elif isinstance(value, np.integer):
            features[col] = int(value)
        elif isinstance(value, np.floating):
            features[col] = float(value)
        else:
            features[col] = str(value)
    return {"customer_id": "VAL-1", "features": features}


def test_predict_accepts_schema_bound_payload() -> None:
    client = TestClient(app)
    resp = client.post("/predict", json=_payload(), headers=ADMIN)
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"]
    assert 0 <= body["medium_risk"] < body["high_risk"] <= 1


def test_predict_rejects_missing_column() -> None:
    payload = _payload()
    features = dict(payload["features"])  # type: ignore[arg-type]
    features.pop(FEATURE_COLUMNS[0])
    payload["features"] = features
    resp = TestClient(app).post("/predict", json=payload, headers=ADMIN)
    assert resp.status_code == 422


def test_predict_rejects_unknown_column() -> None:
    payload = _payload()
    features = dict(payload["features"])  # type: ignore[arg-type]
    features["unexpected_extra"] = 1
    payload["features"] = features
    resp = TestClient(app).post("/predict", json=payload, headers=ADMIN)
    assert resp.status_code == 422
    assert "Unknown feature column" in str(resp.json())


@pytest.mark.parametrize("bad_value", ["not-a-number", None, float("nan"), float("inf")])
def test_predict_rejects_bad_numeric_values(bad_value: object) -> None:
    payload = _payload()
    features = dict(payload["features"])  # type: ignore[arg-type]
    features["age"] = bad_value
    payload["features"] = features
    client = TestClient(app)
    if isinstance(bad_value, float):
        resp = client.post(
            "/predict",
            content=json.dumps(payload),
            headers={**ADMIN, "Content-Type": "application/json"},
        )
    else:
        resp = client.post("/predict", json=payload, headers=ADMIN)
    assert resp.status_code == 422


def test_predict_rejects_wrong_categorical_type() -> None:
    payload = _payload()
    features = dict(payload["features"])  # type: ignore[arg-type]
    features["country"] = 123
    payload["features"] = features
    resp = TestClient(app).post("/predict", json=payload, headers=ADMIN)
    assert resp.status_code == 422


def test_predict_rejects_flag_out_of_range() -> None:
    payload = _payload()
    features = dict(payload["features"])  # type: ignore[arg-type]
    features["marketing_opt_in"] = 2
    payload["features"] = features
    resp = TestClient(app).post("/predict", json=payload, headers=ADMIN)
    assert resp.status_code == 422


def test_predict_rejects_model_version_mismatch() -> None:
    payload = _payload()
    payload["model_version"] = "incompatible-version"
    resp = TestClient(app).post("/predict", json=payload, headers=ADMIN)
    assert resp.status_code == 422
    assert "Model version mismatch" in str(resp.json())
