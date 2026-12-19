"""Centralized configuration management.

Environment variables (`.env`) and YAML configuration files are resolved from a
single access point so that every module consumes the same settings.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast

import yaml
from pydantic import field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PROFILES_DIR = PROJECT_ROOT / "configs" / "profiles"
_DEV_ADMIN_KEY = "dev-admin-key"
_DEV_READ_KEY = "dev-read-key"
_DEV_SESSION_SECRET = "dev-session-secret-change-me"
_VALID_ENVIRONMENTS = {"dev", "development", "test", "staging", "prod", "production"}


def _validated_profile_data(settings_cls: type[BaseSettings], path: Path) -> dict[str, Any]:
    """Load a profile file and reject keys that are not part of the settings schema."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config profile must be a mapping: {path}")
    unknown = sorted(set(data) - set(settings_cls.model_fields))
    if unknown:
        raise ValueError(f"Unknown keys in config profile {path.name}: {unknown}")
    return cast(dict[str, Any], data)


class Settings(BaseSettings):
    """Application settings loaded from env vars, root .env and environment profiles."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    environment: str = "dev"
    log_level: str = "INFO"

    # Paths
    data_raw: Path = PROJECT_ROOT / "data" / "raw"
    data_processed: Path = PROJECT_ROOT / "data" / "processed"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    ecommerce_data: Path = PROJECT_ROOT / "ecommerce_data.csv"

    # Model / MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_artifact_root: str = "s3://mlflow/artifacts"

    # LLM
    llm_provider: str = "openai"  # openai | anthropic | azure | bedrock | ollama | deepseek | mock
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet"
    ollama_base_url: str = "http://localhost:11434"
    deepseek_api_key: str = ""
    deepseek_model: str = "deepseek-chat"
    deepseek_base_url: str = "https://api.deepseek.com"
    llm_timeout_seconds: float = 30.0
    llm_max_retries: int = 2
    llm_retry_backoff_seconds: float = 0.25
    llm_circuit_breaker_threshold: int = 5
    llm_circuit_breaker_reset_seconds: float = 60.0
    llm_allow_mock_fallback: bool = True

    # Config additions after LLM settings
    llm_allow_financial_context: bool = False

    # Vector database
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "rag"
    postgres_user: str = "rag"
    postgres_password: str = "rag_password"

    # Churn / risk thresholds
    churn_horizon_days: int = 90
    high_risk_threshold: float = 0.70
    medium_risk_threshold: float = 0.40

    # Serving / auth (prototype defaults; override in .env / secret manager)
    serving_host: str = "127.0.0.1"
    serving_port: int = 8010
    api_key: str = _DEV_ADMIN_KEY
    api_read_key: str = _DEV_READ_KEY
    # Comma-separated "key_id:role:sha256hex" entries for rotation and hashed keys.
    api_key_hashes: str = ""
    session_secret: str = _DEV_SESSION_SECRET
    session_ttl_seconds: int = 8 * 60 * 60
    artifact_signing_key: str = "dev-artifact-signing-key"

    # Rate limiting and request limits (in-process prototype defaults).
    rate_limit_per_minute: int = 1000
    rate_limit_chat_per_minute: int = 120
    login_rate_limit_per_minute: int = 60
    max_request_body_bytes: int = 256 * 1024
    request_timeout_seconds: float = 30.0
    max_concurrent_requests: int = 50
    cors_allowed_origins: str = ""

    # Streaming / monitoring
    streaming_discount_pct: float = 10.0
    streaming_max_queue_size: int = 1000

    # Action safety limits
    action_budget_limit: float = 10_000.0
    action_max_recipients: int = 100
    action_cost_per_coupon: float = 50.0
    action_max_validity_days: int = 90
    idempotency_db: Path = PROJECT_ROOT / "artifacts" / "idempotency.sqlite3"
    idempotency_ttl_seconds: int = 86_400

    # Monitoring
    psi_threshold: float = 0.2
    retrain_timeout_seconds: float = 1800.0
    cache_ttl_seconds: float = 300.0

    # Agents (single source; previously duplicated in configs/config.yaml)
    max_discount_pct: float = 30.0
    top_k_retrieval: int = 5
    high_ltv_threshold: float = 1000.0
    confidence_threshold: float = 0.8

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        init_data = getattr(init_settings, "init_kwargs", {})
        environment = str(init_data.get("environment") or os.getenv("ENVIRONMENT") or "dev").lower()
        profile_path = _CONFIG_PROFILES_DIR / f"{environment}.yaml"
        sources: list[PydanticBaseSettingsSource] = [
            init_settings,
            env_settings,
            dotenv_settings,
        ]
        if profile_path.exists():
            _validated_profile_data(settings_cls, profile_path)
            sources.append(YamlConfigSettingsSource(settings_cls, yaml_file=profile_path))
        sources.append(file_secret_settings)
        return tuple(sources)

    @field_validator("environment")
    @classmethod
    def _validate_environment(cls, value: str) -> str:
        normalized = value.lower()
        if normalized not in _VALID_ENVIRONMENTS:
            raise ValueError(f"Unsupported environment: {value}")
        return normalized

    @field_validator("log_level")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        normalized = value.upper()
        if normalized not in allowed:
            raise ValueError(f"Unsupported log level: {value}")
        return normalized

    @field_validator("serving_port")
    @classmethod
    def _validate_port(cls, value: int) -> int:
        if not 1 <= value <= 65535:
            raise ValueError("SERVING_PORT must be between 1 and 65535")
        return value

    @field_validator(
        "rate_limit_per_minute",
        "rate_limit_chat_per_minute",
        "login_rate_limit_per_minute",
        "max_request_body_bytes",
        "max_concurrent_requests",
        "session_ttl_seconds",
        "idempotency_ttl_seconds",
        "action_max_recipients",
    )
    @classmethod
    def _validate_positive_ints(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("Configuration value must be positive")
        return value

    @field_validator(
        "request_timeout_seconds",
        "action_budget_limit",
        "action_cost_per_coupon",
    )
    @classmethod
    def _validate_positive_floats(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("Configuration value must be positive")
        return value

    @field_validator("max_discount_pct")
    @classmethod
    def _validate_discount(cls, value: float) -> float:
        if not 0 < value <= 100:
            raise ValueError("MAX_DISCOUNT_PCT must be between 0 and 100")
        return value

    @model_validator(mode="after")
    def _validate_security(self) -> Settings:
        if self.environment.lower() in {"prod", "production"}:
            insecure = {
                self.api_key,
                self.api_read_key,
                self.session_secret,
                self.artifact_signing_key,
            } & {
                _DEV_ADMIN_KEY,
                _DEV_READ_KEY,
                _DEV_SESSION_SECRET,
                "dev-artifact-signing-key",
            }
            if insecure or not self.api_key or not self.api_read_key or not self.session_secret:
                raise ValueError(
                    "Production requires non-default API_KEY, API_READ_KEY, "
                    "SESSION_SECRET and ARTIFACT_SIGNING_KEY"
                )
            if not self.api_key_hashes:
                raise ValueError(
                    "Production requires API_KEY_HASHES entries (key_id:role:sha256hex)"
                )
        for entry in filter(None, (item.strip() for item in self.api_key_hashes.split(","))):
            parts = entry.split(":")
            if (
                len(parts) != 3
                or not parts[0]
                or parts[1] not in {"admin", "read"}
                or len(parts[2]) != 64
            ):
                raise ValueError(
                    "API_KEY_HASHES must be comma-separated key_id:role:sha256hex entries"
                )
        if self.session_ttl_seconds <= 0:
            raise ValueError("SESSION_TTL_SECONDS must be positive")
        if "*" in self.cors_allowed_origins:
            raise ValueError("CORS_ALLOWED_ORIGINS must be an explicit list, wildcard not allowed")
        return self


def load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML configuration file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return cast(dict[str, Any], yaml.safe_load(f))


def get_settings() -> Settings:
    """Return the application settings in a singleton-like manner."""
    return Settings()


settings = get_settings()
