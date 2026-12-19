"""LLM provider abstraction layer with timeouts, retries and a circuit breaker.

Switch between OpenAI / Anthropic / Ollama / DeepSeek via an environment
variable. Failures are retried with exponential backoff, guarded by a per-client
circuit breaker, and only fall back to the deterministic mock when the explicit
``llm_allow_mock_fallback`` setting (or constructor flag) permits it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, cast

from src.agents.pii import mask_pii, mask_pii_obj
from src.config import settings

logger = logging.getLogger(__name__)


@dataclass
class LLMResponse:
    content: str
    provider: str
    model: str
    tool_calls: list = field(default_factory=list)
    fallback: bool = False
    fallback_reason: str | None = None


MOCK_EMAIL_TEMPLATE = (
    "Hello, we prepared a 15% discount just for you based on your past purchases. "
    "Check your cart before it's gone - your exclusive offer is waiting!"
)

SUPPORTED_PROVIDERS = {"openai", "anthropic", "ollama", "deepseek", "mock"}
TOOL_CAPABLE_PROVIDERS = {"openai", "deepseek", "mock"}


class LLMConfigurationError(RuntimeError):
    """Raised when a provider is missing credentials and fallback is disabled."""


class LLMProviderError(RuntimeError):
    """Raised when a provider call fails and fallback is disabled."""


class LLMCircuitOpenError(LLMProviderError):
    """Raised when the provider circuit breaker is open."""


class UnsupportedToolProviderError(ValueError):
    """Raised when the selected provider cannot handle tool calls."""


class CircuitBreaker:
    """Simple failure-count circuit breaker with a half-open timeout."""

    def __init__(self, threshold: int = 5, reset_seconds: float = 60.0) -> None:
        self.threshold = max(1, int(threshold))
        self.reset_seconds = float(reset_seconds)
        self.failures = 0
        self.open_until = 0.0

    def allow_request(self) -> bool:
        if self.open_until and time.monotonic() < self.open_until:
            return False
        if self.open_until and time.monotonic() >= self.open_until:
            self.open_until = 0.0
            self.failures = 0
        return True

    def record_success(self) -> None:
        self.failures = 0
        self.open_until = 0.0

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.threshold:
            self.open_until = time.monotonic() + self.reset_seconds


class LLMClient:
    """Provider-agnostic LLM client."""

    def __init__(
        self,
        provider: str | None = None,
        *,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        retry_backoff_seconds: float | None = None,
        circuit_breaker_threshold: int | None = None,
        circuit_breaker_reset_seconds: float | None = None,
        allow_mock_fallback: bool | None = None,
        require_tools: bool = False,
    ) -> None:
        self.provider = provider or settings.llm_provider
        if require_tools and self.provider not in TOOL_CAPABLE_PROVIDERS:
            raise UnsupportedToolProviderError(
                f"Provider {self.provider!r} does not support tool calls; "
                f"choose one of {sorted(TOOL_CAPABLE_PROVIDERS)}"
            )
        self.timeout_seconds = (
            settings.llm_timeout_seconds if timeout_seconds is None else float(timeout_seconds)
        )
        self.max_retries = settings.llm_max_retries if max_retries is None else int(max_retries)
        self.retry_backoff_seconds = (
            settings.llm_retry_backoff_seconds
            if retry_backoff_seconds is None
            else float(retry_backoff_seconds)
        )
        self.allow_mock_fallback = (
            settings.llm_allow_mock_fallback
            if allow_mock_fallback is None
            else bool(allow_mock_fallback)
        )
        self.breaker = CircuitBreaker(
            threshold=(
                settings.llm_circuit_breaker_threshold
                if circuit_breaker_threshold is None
                else circuit_breaker_threshold
            ),
            reset_seconds=(
                settings.llm_circuit_breaker_reset_seconds
                if circuit_breaker_reset_seconds is None
                else circuit_breaker_reset_seconds
            ),
        )

    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Text generation; falls back to the mock template only when allowed."""
        if self.provider not in SUPPORTED_PROVIDERS:
            raise ValueError(f"Unknown provider: {self.provider}")
        if self.provider == "mock":
            return self._mock_complete(user_prompt)
        if not self._has_credentials():
            if not self.allow_mock_fallback:
                raise LLMConfigurationError(
                    f"Provider {self.provider!r} has no credentials and fallback is disabled"
                )
            logger.warning("Provider %s has no credentials; using mock fallback", self.provider)
            return self._mock_complete(
                user_prompt,
                fallback=True,
                reason=f"{self.provider} credentials missing",
            )

        if self.provider == "openai":
            return self._openai_complete(system_prompt, user_prompt)
        if self.provider == "anthropic":
            return self._anthropic_complete(system_prompt, user_prompt)
        if self.provider == "ollama":
            return self._ollama_complete(system_prompt, user_prompt)
        if self.provider == "deepseek":
            return self._deepseek_complete(system_prompt, user_prompt)
        raise ValueError(f"Unknown provider: {self.provider}")

    def _has_credentials(self) -> bool:
        if self.provider == "openai":
            return bool(settings.openai_api_key)
        if self.provider == "anthropic":
            return bool(settings.anthropic_api_key)
        if self.provider == "deepseek":
            return bool(settings.deepseek_api_key)
        return self.provider == "ollama"

    def _mock_complete(
        self,
        user_prompt: str,
        fallback: bool = False,
        reason: str | None = None,
    ) -> LLMResponse:
        return LLMResponse(
            content=MOCK_EMAIL_TEMPLATE,
            provider="mock",
            model="mock-template",
            fallback=fallback,
            fallback_reason=reason,
        )

    def _run_with_resilience(
        self,
        provider: str,
        operation: Callable[[], LLMResponse],
        user_prompt: str,
    ) -> LLMResponse:
        if not self.breaker.allow_request():
            reason = f"{provider} circuit breaker is open"
            logger.warning(reason)
            if self.allow_mock_fallback:
                return self._mock_complete(user_prompt, fallback=True, reason=reason)
            raise LLMCircuitOpenError(reason)
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = operation()
                self.breaker.record_success()
                return response
            except Exception as exc:  # noqa: BLE001 - provider errors are normalized below
                last_exc = exc
                self.breaker.record_failure()
                if attempt < self.max_retries:
                    delay = self.retry_backoff_seconds * (2**attempt)
                    logger.warning(
                        "%s call failed (attempt %d/%d): %s",
                        provider,
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                    )
                    if delay > 0:
                        time.sleep(delay)
        reason = f"{provider} call failed after {self.max_retries + 1} attempts: {last_exc}"
        logger.warning(reason)
        if self.allow_mock_fallback:
            return self._mock_complete(user_prompt, fallback=True, reason=reason)
        raise LLMProviderError(reason) from last_exc

    def _openai_complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        def operation() -> LLMResponse:
            from openai import OpenAI

            client = OpenAI(
                api_key=settings.openai_api_key,
                timeout=self.timeout_seconds,
                max_retries=0,
            )
            resp = client.chat.completions.create(
                model=settings.openai_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                timeout=self.timeout_seconds,
            )
            content = resp.choices[0].message.content or ""
            return LLMResponse(content=content, provider="openai", model=settings.openai_model)

        return self._run_with_resilience("openai", operation, user_prompt)

    def _anthropic_complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        def operation() -> LLMResponse:
            import anthropic

            client = anthropic.Anthropic(
                api_key=settings.anthropic_api_key,
                timeout=self.timeout_seconds,
                max_retries=0,
            )
            resp = client.messages.create(
                model=settings.anthropic_model,
                max_tokens=512,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
                timeout=self.timeout_seconds,
            )
            content = "".join(
                str(getattr(block, "text", "") or "")
                for block in resp.content
                if getattr(block, "type", "") == "text"
            )
            return LLMResponse(
                content=content, provider="anthropic", model=settings.anthropic_model
            )

        return self._run_with_resilience("anthropic", operation, user_prompt)

    def _deepseek_complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        def operation() -> LLMResponse:
            from openai import OpenAI

            client = OpenAI(
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
                timeout=self.timeout_seconds,
                max_retries=0,
            )
            resp = client.chat.completions.create(
                model=settings.deepseek_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                timeout=self.timeout_seconds,
            )
            content = resp.choices[0].message.content or ""
            return LLMResponse(content=content, provider="deepseek", model=settings.deepseek_model)

        return self._run_with_resilience("deepseek", operation, user_prompt)

    def complete_with_tools(self, system_prompt: str, user_prompt: str, tools: list) -> LLMResponse:
        """Single-step tool-enabled (function calling) text generation."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        return self.chat_with_tools(messages, tools)

    def chat_with_tools(self, messages: list[dict], tools: list) -> LLMResponse:
        """Tool-enabled call with the full message list (for the agentic loop)."""
        if self.provider not in TOOL_CAPABLE_PROVIDERS:
            raise UnsupportedToolProviderError(f"{self.provider} does not support tool calls")
        if self.provider == "mock" or not self._has_credentials():
            if (
                self.provider != "mock"
                and not self._has_credentials()
                and not self.allow_mock_fallback
            ):
                raise LLMConfigurationError(
                    f"Provider {self.provider!r} has no credentials and fallback is disabled"
                )
            return self._mock_tool_response(messages)
        if self.provider in ("deepseek", "openai"):
            return self._openai_compatible_messages(messages, tools)
        raise UnsupportedToolProviderError(f"{self.provider} does not support tool calls")

    def _mock_tool_response(
        self, messages: list[dict], fallback: bool = False, reason: str | None = None
    ) -> LLMResponse:
        from src.agents.actions import parse_mock_tool_call

        if any(m.get("role") == "tool" for m in messages):
            return LLMResponse(
                content="",
                provider="mock",
                model="mock-tools",
                tool_calls=[],
                fallback=fallback,
                fallback_reason=reason,
            )
        user_text = " ".join(m.get("content") or "" for m in messages if m.get("role") == "user")
        return LLMResponse(
            content="",
            provider="mock",
            model="mock-tools",
            tool_calls=parse_mock_tool_call(user_text),
            fallback=fallback,
            fallback_reason=reason,
        )

    def _openai_compatible_messages(self, messages: list[dict], tools: list) -> LLMResponse:
        def operation() -> LLMResponse:
            import json

            from openai import OpenAI

            if self.provider == "deepseek":
                client = OpenAI(
                    api_key=settings.deepseek_api_key,
                    base_url=settings.deepseek_base_url,
                    timeout=self.timeout_seconds,
                    max_retries=0,
                )
                model = settings.deepseek_model
            else:
                client = OpenAI(
                    api_key=settings.openai_api_key,
                    timeout=self.timeout_seconds,
                    max_retries=0,
                )
                model = settings.openai_model

            resp = cast(Any, client.chat.completions).create(
                model=model,
                messages=messages,
                tools=tools,
                tool_choice="auto",
                timeout=self.timeout_seconds,
            )
            message = resp.choices[0].message
            calls: list[dict] = []
            for tc in getattr(message, "tool_calls", None) or []:
                try:
                    args = json.loads(tc.function.arguments)
                except Exception:  # noqa: BLE001
                    args = {}
                calls.append({"name": tc.function.name, "arguments": args})
            return LLMResponse(
                content=message.content or "",
                provider=self.provider,
                model=model,
                tool_calls=calls,
            )

        if not self.breaker.allow_request():
            reason = f"{self.provider} circuit breaker is open"
            logger.warning(reason)
            if self.allow_mock_fallback and self.provider in TOOL_CAPABLE_PROVIDERS:
                return self._mock_tool_response(messages, fallback=True, reason=reason)
            raise LLMCircuitOpenError(reason)
        last_exc: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = operation()
                self.breaker.record_success()
                return response
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                self.breaker.record_failure()
                if attempt < self.max_retries:
                    delay = self.retry_backoff_seconds * (2**attempt)
                    logger.warning(
                        "%s tool call failed (attempt %d/%d): %s",
                        self.provider,
                        attempt + 1,
                        self.max_retries + 1,
                        exc,
                    )
                    if delay > 0:
                        time.sleep(delay)
        reason = (
            f"{self.provider} tool call failed after {self.max_retries + 1} attempts: {last_exc}"
        )
        logger.warning(reason)
        if self.allow_mock_fallback:
            return self._mock_tool_response(messages, fallback=True, reason=reason)
        raise LLMProviderError(reason) from last_exc

    def _ollama_complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        def operation() -> LLMResponse:
            import requests

            resp = requests.post(
                f"{settings.ollama_base_url.rstrip('/')}/api/chat",
                json={
                    "model": "llama3.2",
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "stream": False,
                },
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            content = resp.json().get("message", {}).get("content", "")
            return LLMResponse(content=content, provider="ollama", model="llama3.2")

        return self._run_with_resilience("ollama", operation, user_prompt)


def minimize_profile_for_llm(profile: dict) -> dict:
    """Keep only non-PII, policy-approved fields before sending to an LLM."""
    allowed = {
        "country",
        "age_group",
        "clv_tier",
        "segment",
        "risk_tier",
        "churn_probability",
        "preferred_device_sess",
        "preferred_source_sess",
        "top_category_bought",
        "has_abandoned_cart",
    }
    if settings.llm_allow_financial_context:
        allowed.update({"total_orders", "total_spend_usd", "avg_order_value", "avg_discount_pct"})
    return {key: mask_pii_obj(value) for key, value in profile.items() if key in allowed}


def build_email_prompt(profile: dict, context: str, risk_reason: str) -> tuple[str, str]:
    """Builds a (system, user) prompt pair for a personalized win-back email."""
    system = (
        "You are an e-commerce retention email writer. Be friendly, concise, "
        "personalized and privacy-compliant. Never share PII."
    )
    safe_profile = minimize_profile_for_llm(profile)
    user = (
        f"Customer profile: {safe_profile}\n"
        f"Churn risk reason: {mask_pii(str(risk_reason))}\n"
        f"Relevant context: {mask_pii(str(context))}\n\n"
        "Write a personalized win-back email for this customer that does not exceed the discount limit."
    )
    return system, user


def build_chat_prompt(question: str, context: str = "") -> tuple[str, str]:
    """Builds a (system, user) prompt pair for the analytics assistant chat."""
    system = (
        "You are an e-commerce churn analytics assistant. Answer concisely, clearly "
        "and action-oriented based on customer data. Never share PII."
    )
    safe_question = mask_pii(question)
    safe_context = mask_pii(context) if context else "General question"
    user = f"Question: {safe_question}\n\nCustomer context:\n{safe_context}"
    return system, user


def mock_chat_reply(question: str, context: str = "") -> str:
    """Deterministic, meaningful reply used when no LLM key is available."""
    q = question.lower()
    if "risk" in q and any(k in q for k in ("why", "reason", "driver", "high", "cause", "factor")):
        reply = (
            "Risk is high because the customer has not purchased for a long time and "
            "their purchase cadence has declined. The strongest signals are recency "
            "(time since the last purchase) and purchase frequency."
        )
        return f"{reply} {context}" if context else reply
    if any(k in q for k in ("reduce", "decrease", "action", "what should", "what can", "win back")):
        return (
            "To reduce risk: send personalized discounts or offers, trigger cart "
            "reminders, route high-LTV customers to a sales representative, and "
            "measure campaign impact with an A/B test."
        )
    return (
        "I can help with customer risk, risk reduction, or campaign recommendations. "
        "Try asking about churn drivers or win-back targeting."
    )
