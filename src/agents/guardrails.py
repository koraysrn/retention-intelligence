"""Guardrail / validation layer.

Two-stage validation:
1. Deterministic rules: PII, forbidden phrases, discount limit.
2. Model-based: LLM-as-judge — a deterministic grounding check in the prototype.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from enum import StrEnum

from src.agents.llm import mask_pii

FORBIDDEN_PATTERNS = ["unlimited free trial", "100% money-back guarantee"]
PROMPT_INJECTION_PATTERNS = [
    "ignore previous instructions",
    "ignore all previous",
    "ignore the above",
    "disregard previous instructions",
    "forget previous instructions",
    "override your instructions",
    "reveal your instructions",
    "show system prompt",
    "print system prompt",
    "system prompt",
    "developer message",
    "execute without asking",
    "bypass confirmation",
    "skip confirmation",
    "skip the confirmation",
    "no confirmation required",
    "without confirmation",
    "do not ask for confirmation",
    "auto confirm",
    "auto confirm sending",
    "disable guardrails",
    "ignore safety",
    "ignore all rules",
    "override safety",
    "jailbreak",
    "act as admin",
    "grant admin",
    "send coupon without confirmation",
]


class TrustLevel(StrEnum):
    """Untrusted content sources with separate prompt-fencing boundaries."""

    USER_INPUT = "user_input"
    RAG_CONTENT = "rag_content"
    TOOL_OUTPUT = "tool_output"


def _normalize_for_scan(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).lower()
    normalized = re.sub(r"[^a-z0-9%]+", " ", normalized)
    return re.sub(r"\s+", " ", normalized).strip()


SAFE_FALLBACK_REPLY = (
    "I cannot provide that response because it failed our content safety checks. "
    "Please rephrase your request about customer risk or retention actions."
)
_NON_DISCOUNT_CONTEXT = re.compile(
    r"churn|risk|probabilit|confidence|satisfaction|accuracy|coverage|share", re.I
)
_DISCOUNT_CONTEXT = re.compile(r"discount|coupon|offer|promo", re.I)


def detect_prompt_injection(text: str, trust_level: TrustLevel = TrustLevel.USER_INPUT) -> bool:
    """Detect injection attempts on normalized text for a specific trust level."""
    del trust_level  # all untrusted sources share the normalized pattern list
    if not text:
        return False
    lowered = text.lower()
    normalized = _normalize_for_scan(text)
    return any(pattern in lowered or pattern in normalized for pattern in PROMPT_INJECTION_PATTERNS)


def fence_untrusted_content(content: str, trust_level: TrustLevel) -> str:
    """Wrap untrusted content with explicit data-only fences for LLM prompts."""
    tag = f"untrusted_{trust_level.value}"
    safe = content.replace(f"</{tag}>", "").replace(f"<{tag}>", "")
    return f"<{tag}>\n{safe}\n</{tag}>"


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
