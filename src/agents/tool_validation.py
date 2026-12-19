"""Pydantic validation for LLM-proposed tool arguments."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_DISCOUNT_PCT = 30.0
MAX_VALIDITY_DAYS = 90


class CouponToolArguments(BaseModel):
    """Server-side bounds for the coupon tool; LLM-supplied server fields are ignored."""

    model_config = ConfigDict(extra="ignore")

    discount_pct: float = Field(default=15.0, gt=0, le=1000)
    validity_days: int = Field(default=7, gt=0, le=3650)
    channel: Literal["email", "sms", "push"] = "email"


def parse_coupon_arguments(
    arguments: dict[str, Any],
    *,
    max_discount_pct: float | None = None,
    max_validity_days: int | None = None,
) -> tuple[CouponToolArguments | None, list[str]]:
    """Filter LLM arguments to model parameters and validate their bounds."""
    discount_limit = MAX_DISCOUNT_PCT if max_discount_pct is None else float(max_discount_pct)
    validity_limit = MAX_VALIDITY_DAYS if max_validity_days is None else int(max_validity_days)
    raw = {
        key: arguments[key]
        for key in ("discount_pct", "validity_days", "channel")
        if key in arguments
    }
    try:
        parsed = CouponToolArguments.model_validate(raw)
    except ValidationError as exc:
        errors = [
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        ]
        return None, errors
    errors = []
    if parsed.discount_pct > discount_limit:
        errors.append(f"discount_pct: must be less than or equal to {discount_limit:g}")
    if parsed.validity_days > validity_limit:
        errors.append(f"validity_days: must be less than or equal to {validity_limit}")
    if errors:
        return None, errors
    return parsed, []
