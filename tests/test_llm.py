"""LLM provider layer tests."""

import pytest
from src.agents.llm import (
    LLMClient,
    LLMConfigurationError,
    LLMProviderError,
    LLMResponse,
    UnsupportedToolProviderError,
    build_email_prompt,
    mask_pii,
)


def test_mock_provider_returns_template() -> None:
    client = LLMClient(provider="mock")
    resp = client.complete("system", "user")
    assert isinstance(resp, LLMResponse)
    assert resp.provider == "mock"
    assert "15% discount" in resp.content


def test_complete_falls_back_without_credentials() -> None:
    # Even when openai is selected, it falls back to mock without an API key
    client = LLMClient(provider="openai")
    resp = client.complete("system", "user")
    assert resp.provider == "mock"


def test_unknown_provider_raises() -> None:
    client = LLMClient(provider="unknown")
    with pytest.raises(ValueError, match="Unknown provider"):
        client.complete("system", "user")


def test_deepseek_provider_falls_back_without_key() -> None:
    client = LLMClient(provider="deepseek")
    resp = client.complete("system", "user")
    # The API key is empty in the test environment -> falls back to mock
    assert resp.provider == "mock"


def test_complete_with_tools_mock_parses() -> None:
    client = LLMClient(provider="mock")
    resp = client.complete_with_tools("sys", "send a coupon to high-risk customers", tools=[])
    assert resp.provider == "mock"
    assert resp.tool_calls
    assert resp.tool_calls[0]["name"] == "send_coupon_to_risk_segment"


def test_mask_pii_email() -> None:
    assert mask_pii("Contact example@mail.com for more information.") == (
        "Contact [EMAIL] for more information."
    )


def test_mask_pii_card() -> None:
    assert mask_pii("Card number 4111111111111111") == "Card number [CARD]"


def test_mask_pii_phone() -> None:
    assert mask_pii("Call us: 555-123-4567") == "Call us: [PHONE]"


def test_build_email_prompt_contains_context() -> None:
    system, user = build_email_prompt({"country": "UK"}, "Sports products campaign", "recency high")
    assert "Sports products campaign" in user
    assert "recency high" in user
    assert "privacy-compliant" in system


def test_mask_pii_expanded_patterns() -> None:
    from src.agents.pii import mask_pii_obj

    assert mask_pii("IBAN TR33 0006 1005 1978 6457 8413 26") == "IBAN [IBAN]"
    assert mask_pii("TCKN 10000000146") == "TCKN [NATIONAL_ID]"
    assert mask_pii("Call +90 532 123 45 67 now") == "Call [PHONE] now"
    assert mask_pii("Host 192.168.1.10") == "Host [IPV4]"
    masked = mask_pii_obj({"email": "a@b.com", "nested": ["555-123-4567"]})
    assert masked["email"] == "[EMAIL]"
    assert masked["nested"] == ["[PHONE]"]


def test_build_email_prompt_minimizes_profile_and_financial_data(monkeypatch) -> None:
    from src.agents import llm

    profile = {
        "name": "Alice",
        "email": "alice@example.com",
        "country": "UK",
        "clv_tier": "high",
        "total_spend_usd": 5000,
        "total_orders": 12,
    }
    monkeypatch.setattr(llm.settings, "llm_allow_financial_context", False)
    _, user = llm.build_email_prompt(profile, "context", "reason")
    assert "Alice" not in user
    assert "alice@example.com" not in user
    assert "total_spend_usd" not in user
    assert "total_orders" not in user
    assert "country" in user

    monkeypatch.setattr(llm.settings, "llm_allow_financial_context", True)
    _, allowed_user = llm.build_email_prompt(profile, "context", "reason")
    assert "total_spend_usd" in allowed_user
    assert "alice@example.com" not in allowed_user


def test_provider_timeout_retry_and_fallback_metadata(monkeypatch) -> None:
    import sys
    import types

    from src.agents import llm

    monkeypatch.setattr(llm.settings, "openai_api_key", "test-key")
    attempts = {"count": 0}
    captured: dict[str, object] = {}

    class FakeCompletions:
        def create(self, **kwargs):
            attempts["count"] += 1
            captured["create_timeout"] = kwargs.get("timeout")
            if attempts["count"] < 2:
                raise TimeoutError("provider timeout")
            message = types.SimpleNamespace(content="ok reply")
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    class FakeOpenAI:
        def __init__(self, **kwargs):
            captured["client_kwargs"] = kwargs
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    fake_module = types.SimpleNamespace(OpenAI=FakeOpenAI)
    monkeypatch.setitem(sys.modules, "openai", fake_module)
    client = LLMClient(
        provider="openai",
        timeout_seconds=7.5,
        max_retries=2,
        retry_backoff_seconds=0,
        allow_mock_fallback=False,
    )
    response = client.complete("sys", "user")
    assert response.content == "ok reply"
    assert attempts["count"] == 2
    assert captured["client_kwargs"]["timeout"] == 7.5
    assert captured["create_timeout"] == 7.5
    assert response.fallback is False


def test_circuit_breaker_and_explicit_error_without_fallback(monkeypatch) -> None:
    import sys
    import types

    from src.agents import llm

    monkeypatch.setattr(llm.settings, "openai_api_key", "test-key")
    calls = {"count": 0}

    class FailingCompletions:
        def create(self, **kwargs):
            calls["count"] += 1
            raise RuntimeError("provider down")

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.chat = types.SimpleNamespace(completions=FailingCompletions())

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    client = LLMClient(
        provider="openai",
        max_retries=0,
        retry_backoff_seconds=0,
        circuit_breaker_threshold=1,
        allow_mock_fallback=False,
    )
    with pytest.raises(LLMProviderError):
        client.complete("sys", "user")
    with pytest.raises(LLMProviderError, match="circuit breaker"):
        client.complete("sys", "user")
    assert calls["count"] == 1

    fallback_client = LLMClient(
        provider="openai",
        max_retries=0,
        allow_mock_fallback=True,
        circuit_breaker_threshold=1,
    )
    with pytest.raises(LLMProviderError):
        LLMClient(provider="openai", max_retries=0, allow_mock_fallback=False).complete(
            "sys", "user"
        )
    response = fallback_client.complete("sys", "user")
    assert response.provider == "mock"
    assert response.fallback is True
    assert response.fallback_reason


def test_missing_credentials_can_disable_fallback(monkeypatch) -> None:
    from src.agents import llm

    monkeypatch.setattr(llm.settings, "anthropic_api_key", "")
    client = LLMClient(provider="anthropic", allow_mock_fallback=False)
    with pytest.raises(LLMConfigurationError):
        client.complete("sys", "user")


def test_tool_capable_provider_validated_at_startup() -> None:
    with pytest.raises(UnsupportedToolProviderError):
        LLMClient(provider="anthropic", require_tools=True)
    client = LLMClient(provider="anthropic")
    with pytest.raises(UnsupportedToolProviderError):
        client.chat_with_tools([{"role": "user", "content": "hi"}], [])
