"""Shared pytest configuration."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

# Keep tests independent of external LLM services: pin the provider to mock and
# disable real API keys.
os.environ["LLM_PROVIDER"] = "mock"
os.environ.setdefault("DEEPSEEK_API_KEY", "")
os.environ.setdefault("OPENAI_API_KEY", "")
os.environ.setdefault("ANTHROPIC_API_KEY", "")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(autouse=True)
def _isolate_idempotency_store(tmp_path, monkeypatch):
    """Keep each test independent from the local idempotency database."""
    from src.config import settings

    monkeypatch.setattr(settings, "idempotency_db", tmp_path / "idempotency.sqlite3")


@pytest.fixture(autouse=True)
def _reset_global_state():
    """Reset module-level caches, metrics and rate limiter between tests."""
    from src.serving import dashboard, inference, middleware, observability, profiles

    def reset() -> None:
        profiles.reset_caches()
        dashboard.reset_dashboard_caches()
        inference.reset_caches()
        middleware.reset_rate_limiter()
        observability.reset_metrics()

    reset()
    yield
    reset()


@pytest.fixture(scope="session")
def minimal_pipeline(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Build a minimal feature + model artifact pipeline under tmp_path."""
    base = tmp_path_factory.mktemp("minimal_pipeline")
    features_dir = base / "processed"
    model_dir = base / "model"
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.build_features",
            "--out",
            str(features_dir),
            "--horizon-days",
            "90",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.train_ensemble",
            "--data",
            str(features_dir / "training_set.parquet"),
            "--out",
            str(model_dir),
            "--n-splits",
            "2",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return {
        "features_dir": features_dir,
        "model_dir": model_dir,
        "metrics": model_dir / "metrics.json",
        "serving_config": model_dir / "serving_config.json",
        "training_set": features_dir / "training_set.parquet",
        "feature_schema": features_dir / "feature_schema.json",
    }
