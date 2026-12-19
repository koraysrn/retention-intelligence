"""Strict structured-output validation for LLM responses."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.I)


class StructuredOutputError(ValueError):
    """Raised when an LLM response does not match the output contract."""


class StructuredAgentOutput(BaseModel):
    """Server-side contract for structured LLM output."""

    model_config = ConfigDict(extra="forbid")

    content: str = Field(min_length=1, max_length=8000)
    citations: list[str] = Field(default_factory=list, max_length=20)
    proposed_action: Literal["none", "send_coupon", "escalate", "retrain", "rollback"] = "none"
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list, max_length=10)


def parse_structured_output(text: str) -> StructuredAgentOutput:
    """Parse and validate JSON output, stripping optional Markdown fences."""
    if not isinstance(text, str) or not text.strip():
        raise StructuredOutputError("Empty structured output")
    cleaned = FENCE_RE.sub("", text.strip()).strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise StructuredOutputError(f"Invalid JSON output: {exc}") from exc
    if not isinstance(payload, dict):
        raise StructuredOutputError("Structured output must be a JSON object")
    try:
        return StructuredAgentOutput.model_validate(payload)
    except ValidationError as exc:
        raise StructuredOutputError(f"Structured output validation failed: {exc.errors()}") from exc


def validate_citation_ids(output: StructuredAgentOutput, allowed_ids: set[str]) -> bool:
    """Return True when every citation refers to an allowed retrieved document id."""
    return all(citation in allowed_ids for citation in output.citations)
