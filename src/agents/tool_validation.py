"""Pydantic validation for LLM-proposed tool arguments."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_DISCOUNT_PCT = 30.0
MAX_VALIDITY_DAYS = 90


class CouponToolArguments(BaseModel):
    """Server-side bounds for the coupon tool; LLM-supplied server fields are ignored."""

    model_config = ConfigDict(extra="ignore")

    discount_pct: float = Field(default=15.0, gt=0, le=MAX_DISCOUNT_PCT)
    validity_days: int = Field(default=7, gt=0, le=MAX_VALIDITY_DAYS)
    channel: Literal["email", "sms", "push"] = "email"


def parse_coupon_arguments(
    arguments: dict[str, Any],
) -> tuple[CouponToolArguments | None, list[str]]:
    """Filter LLM arguments to model parameters and validate their bounds."""
    raw = {
        key: arguments[key]
        for key in ("discount_pct", "validity_days", "channel")
        if key in arguments
    }
    try:
        return CouponToolArguments.model_validate(raw), []
    except ValidationError as exc:
        errors = [
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        ]
        return None, errors
