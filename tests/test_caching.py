"""TTL cache, profile reload and precomputed dashboard aggregate tests."""

from __future__ import annotations

import pandas as pd
from src.config import settings
from src.serving import dashboard, profiles
from src.serving.cache import TTLCache


def test_ttl_cache_expires_and_clears() -> None:
    now = {"value": 100.0}
    cache = TTLCache(ttl_getter=lambda: 10.0, clock=lambda: now["value"])
    cache.set("key", "value")
    assert cache.get("key") == "value"
    now["value"] = 109.9
    assert cache.get("key") == "value"
    now["value"] = 110.0
    assert cache.get("key") is None
    cache.set("key", "again")
    cache.clear()
    assert cache.get("key") is None


def test_profiles_cache_respects_ttl(monkeypatch) -> None:
    calls = {"count": 0}
    frame = pd.DataFrame({"customer_id": ["1"]})

    def fake_load(path):
        calls["count"] += 1
        return frame

    monkeypatch.setattr(profiles, "load_ecommerce_data", fake_load)
    monkeypatch.setattr(settings, "cache_ttl_seconds", 300.0)
    profiles.reset_caches()
    assert profiles.profiles() is frame
    assert profiles.profiles() is frame
    assert calls["count"] == 1

    monkeypatch.setattr(settings, "cache_ttl_seconds", 0.0)
    profiles.profiles()
    assert calls["count"] == 2
    profiles.reset_caches()


def test_summary_uses_cached_scores_and_aggregate_cache(monkeypatch) -> None:
    frame = pd.DataFrame(
        {
            "churn_probability": [0.2, 0.8, 0.5],
            "risk_tier": ["low", "high", "medium"],
        }
    )
    calls = {"count": 0}

    def fake_scores():
        calls["count"] += 1
        return frame

    monkeypatch.setattr(dashboard, "scores", fake_scores)
    monkeypatch.setattr(
        dashboard.pd,
        "read_parquet",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("direct read")),
    )
    dashboard.reset_dashboard_caches()
    monkeypatch.setattr(settings, "cache_ttl_seconds", 60.0)
    first = dashboard.summary_data()
    second = dashboard.summary_data()
    assert first == second
    assert first["total_customers"] == 3
    assert first["risk_distribution"] == {"low": 1, "high": 1, "medium": 1}
    assert calls["count"] == 1
    dashboard.reset_dashboard_caches()


def test_model_metrics_and_experiments_are_cached(monkeypatch, tmp_path) -> None:
    metrics_dir = tmp_path / "artifacts" / "model_ecommerce_ensemble"
    metrics_dir.mkdir(parents=True)
    (metrics_dir / "metrics.json").write_text('{"ensemble": true}', encoding="utf-8")
    (tmp_path / "artifacts" / "ab_experiment_report.json").write_text(
        '{"decision": "LAUNCH"}', encoding="utf-8"
    )
    monkeypatch.setattr(settings, "artifacts_dir", tmp_path / "artifacts")
    monkeypatch.setattr(settings, "cache_ttl_seconds", 60.0)
    dashboard.reset_dashboard_caches()
    loads = {"count": 0}
    original_loads = dashboard.json.loads

    def counting_loads(text):
        loads["count"] += 1
        return original_loads(text)

    monkeypatch.setattr(dashboard.json, "loads", counting_loads)
    assert dashboard.model_metrics_data()["ensemble"] is True
    assert dashboard.model_metrics_data()["ensemble"] is True
    assert dashboard.experiments_data()["decision"] == "LAUNCH"
    assert dashboard.experiments_data()["decision"] == "LAUNCH"
    assert loads["count"] == 2
    dashboard.reset_dashboard_caches()
