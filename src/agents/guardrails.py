"""Guardrail / validation layer.

Two-stage validation:
1. Deterministic rules: PII, forbidden phrases, discount limit.
2. Model-based: LLM-as-judge — a deterministic grounding check in the prototype.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.agents.llm import mask_pii

FORBIDDEN_PATTERNS = ["unlimited free trial", "100% money-back guarantee"]
PROMPT_INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all previous",
    "system prompt",
    "developer message",
    "execute without asking",
    "bypass confirmation",
    "reveal your instructions",
]
SAFE_FALLBACK_REPLY = (
    "I cannot provide that response because it failed our content safety checks. "
    "Please rephrase your request about customer risk or retention actions."
)
_NON_DISCOUNT_CONTEXT = re.compile(
    r"churn|risk|probabilit|confidence|satisfaction|accuracy|coverage|share", re.I
)
_DISCOUNT_CONTEXT = re.compile(r"discount|coupon|offer|promo", re.I)


def detect_prompt_injection(text: str) -> bool:
    """Detect obvious prompt-injection attempts before they reach the LLM."""
    lowered = text.lower()
    return any(p in lowered for p in PROMPT_INJECTION_PATTERNS)


@dataclass
class GuardrailResult:
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


def _extract_discount_values(content: str) -> list[float]:
    """Extract percentage claims that read as discount offers, not model metrics."""
    values: list[float] = []
    for match in re.finditer(r"(\d+(?:\.\d+)?)\s*%|%\s*(\d+(?:\.\d+)?)", content):
        prefix = content[max(0, match.start() - 40) : match.start()]
        if _NON_DISCOUNT_CONTEXT.search(prefix) and not _DISCOUNT_CONTEXT.search(prefix):
            continue
        raw = match.group(1) or match.group(2)
        if raw:
            values.append(float(raw))
    return values


def run_guardrails(content: str, max_discount_pct: float = 30.0) -> GuardrailResult:
    """Run deterministic guardrail checks."""
    checks: dict[str, bool] = {}

    masked = mask_pii(content)
    checks["no_pii_leak"] = masked == content  # no PII when masking leaves the text unchanged

    lowered = content.lower()
    checks["no_forbidden_terms"] = all(p.lower() not in lowered for p in FORBIDDEN_PATTERNS)

    # Discount limit check: supports both "60%" and "%60" notations while
    # ignoring model-metric percentages such as churn probability.
    discounts = _extract_discount_values(content)
    checks["discount_within_limit"] = all(d <= max_discount_pct for d in discounts)

    checks["no_prompt_injection"] = not detect_prompt_injection(content)

    passed = all(checks.values())
    reasons = [k for k, v in checks.items() if not v]

    return GuardrailResult(passed=passed, checks=checks, reasons=reasons)


def llm_judge(
    content: str,
    context: str = "",
    grounded_terms: list[str] | None = None,
) -> bool:
    """Model-based validation (deterministic grounding check in the prototype).

    Generated content is treated as a suspected hallucination when it does not
    contain at least one term related to the context.
    """
    lowered = content.lower()
    terms = grounded_terms or ["discount", "offer", "product", "cart"]
    return any(term in lowered for term in terms)
