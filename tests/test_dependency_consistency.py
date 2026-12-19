"""Dependency-source consistency checks."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_uv_lock_exists_and_is_non_empty() -> None:
    lock = ROOT / "uv.lock"
    assert lock.exists()
    assert lock.stat().st_size > 1024
    assert 'name = "churn-reengagement-platform"' in lock.read_text(encoding="utf-8")


def test_bootstrap_dbt_pins_match_pyproject() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    dbt = pyproject["project"]["optional-dependencies"]["dbt"]
    bootstrap = (ROOT / "scripts" / "bootstrap.sh").read_text(encoding="utf-8")
    for requirement in dbt:
        assert requirement in bootstrap


def test_environment_yml_delegates_versions_to_pyproject() -> None:
    env_yaml = (ROOT / "environment.yml").read_text(encoding="utf-8")
    assert "pyproject.toml" in env_yaml
    assert "pydantic" not in env_yaml
    assert "scikit-learn" not in env_yaml
    assert "dbt" not in env_yaml


def test_alerts_config_covers_required_signals() -> None:
    import yaml

    alerts = yaml.safe_load((ROOT / "configs" / "alerts.yaml").read_text(encoding="utf-8"))
    ids = {alert["id"] for alert in alerts["alerts"]}
    assert {
        "api_error_rate_high",
        "model_score_distribution_drift",
        "action_send_rate_or_budget",
        "data_freshness_stale",
        "batch_job_failed",
    }.issubset(ids)


def test_ci_installs_from_lock_file() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "uv sync --frozen" in workflow
    assert "--cov=scripts" in workflow
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "test-scripts:" in makefile
    assert "--cov=scripts" in makefile


def test_ci_has_security_scans_pinned_actions_and_permissions() -> None:
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "permissions:" in workflow
    assert "contents: read" in workflow
    for scanner in ("pip-audit", "npm audit", "gitleaks", "bandit", "trivy"):
        assert scanner in workflow
    for action in (
        "actions/checkout@",
        "actions/setup-python@",
        "astral-sh/setup-uv@",
        "actions/setup-node@",
        "codecov/codecov-action@",
    ):
        line = next(line for line in workflow.splitlines() if action in line)
        ref = line.split("@")[1].split()[0]
        assert len(ref) == 40 and all(c in "0123456789abcdef" for c in ref)


def test_ci_matrix_matches_requires_python_and_visible_gates() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    requires = pyproject["project"]["requires-python"]
    assert requires.startswith(">=3.12")
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert 'python-version: ["3.12", "3.15"]' in workflow
    assert "pull_request:" in workflow
    assert "--cov-fail-under=70" in workflow
    assert "name: dbt" in workflow
    assert "dbt build" in workflow
    assert "name: Frontend Tests" in workflow
    assert "npm test" in workflow
    assert "name: Security Scans" in workflow
