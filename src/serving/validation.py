"""Schema-bound validation for online prediction feature payloads."""

from __future__ import annotations

import math
from typing import Any

from src.features.ecommerce import STRING_CATEGORICALS

FLAG_FEATURES = {
    "marketing_opt_in",
    "has_abandoned_cart",
    "has_purchase",
    "has_rating",
}
INVALID_STRING_TOKENS = {"nan", "none", "null", "inf", "-inf", "infinity"}


def validate_feature_payload(features: dict[str, Any], schema: list[str]) -> list[dict[str, str]]:
    """Return validation errors for a feature map bound to the model schema.

    Unknown columns are rejected explicitly, categorical columns must be
    strings, flags must be bool or 0/1, and numeric values must be finite.
    """
    errors: list[dict[str, str]] = []
    if not isinstance(features, dict):
        return [{"field": "features", "message": "features must be a JSON object"}]

    if schema:
        allowed = set(schema)
        for column in schema:
            if column not in features:
                errors.append({"field": column, "message": "Missing required feature column"})
        for column in sorted(set(features) - allowed):
            errors.append({"field": column, "message": "Unknown feature column"})
    else:
        if not features:
            errors.append({"field": "features", "message": "features must not be empty"})

    for column, value in features.items():
        if schema and column not in schema:
            continue
        if value is None:
            errors.append({"field": column, "message": "Feature value must not be null"})
            continue
        if column in STRING_CATEGORICALS:
            if not isinstance(value, str) or not value.strip():
                errors.append(
                    {"field": column, "message": "Categorical feature must be a non-empty string"}
                )
            elif value.strip().lower() in INVALID_STRING_TOKENS:
                errors.append(
                    {"field": column, "message": "Categorical feature must not be null-like"}
                )
            continue
        if column in FLAG_FEATURES:
            if isinstance(value, bool):
                continue
            if (
                isinstance(value, (int, float))
                and math.isfinite(float(value))
                and float(value) in (0.0, 1.0)
            ):
                continue
            errors.append({"field": column, "message": "Flag feature must be bool or 0/1"})
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            errors.append({"field": column, "message": "Numeric feature must be a number"})
            continue
        if not math.isfinite(float(value)):
            errors.append({"field": column, "message": "Numeric feature must be finite"})

    return errors
