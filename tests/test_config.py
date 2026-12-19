"""Configuration profile, schema validation and single-source tests."""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError
from src.config import PROJECT_ROOT, Settings


def test_env_file_is_resolved_from_project_root() -> None:
    env_file = Settings.model_config["env_file"]
    assert str(env_file) == str(PROJECT_ROOT / ".env")


def test_environment_profiles_exist_and_match_schema() -> None:
    for name in ("dev", "staging", "prod"):
        path = PROJECT_ROOT / "configs" / "profiles" / f"{name}.yaml"
        assert path.exists()
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert data["environment"] == name
        assert set(data).issubset(Settings.model_fields)


def test_unknown_profile_key_is_rejected(tmp_path, monkeypatch) -> None:
    from src import config as config_module

    profile_dir = tmp_path / "profiles"
    profile_dir.mkdir()
    (profile_dir / "staging.yaml").write_text("environment: staging\nnope: 1\n", encoding="utf-8")
    monkeypatch.setattr(config_module, "_CONFIG_PROFILES_DIR", profile_dir)
    with pytest.raises(ValueError, match="Unknown keys"):
        Settings(environment="staging", _env_file=None)


def test_staging_profile_loads_and_validates() -> None:
    settings = Settings(environment="staging", _env_file=None)
    assert settings.environment == "staging"
    assert settings.rate_limit_per_minute == 600
    assert settings.max_discount_pct == 25.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("serving_port", 0),
        ("serving_port", 70000),
        ("log_level", "LOUD"),
        ("environment", "qa-unknown"),
        ("rate_limit_per_minute", 0),
        ("request_timeout_seconds", 0),
        ("max_discount_pct", 150),
        ("cors_allowed_origins", "*"),
    ],
)
def test_invalid_config_values_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})


def test_config_yaml_has_no_duplicate_runtime_sections() -> None:
    config = yaml.safe_load((PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8"))
    for duplicate in ("paths", "churn", "serving", "monitoring", "agents"):
        assert duplicate not in config
    for unique in ("experiment", "streaming", "channels", "cdp"):
        assert unique in config
