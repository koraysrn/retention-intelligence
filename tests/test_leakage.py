"""Leakage prevention tests for the model feature matrix."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from src.models.prepare import split_features_target

LEAKY = {
    "total_orders",
    "total_spend_usd",
    "avg_order_value",
    "avg_discount_pct",
    "order_span_days",
    "clv_tier",
    "is_repeat_customer",
    "ordered_in_outcome_window",
}


def test_leaky_columns_never_enter_features(minimal_pipeline: dict[str, Any]) -> None:
    df = pd.read_parquet(minimal_pipeline["training_set"])
    x, y = split_features_target(df)
    assert not (LEAKY & set(x.columns))
    assert "churn" not in x.columns
    assert len(x) == len(y)


def test_no_merge_suffixed_audit_columns(minimal_pipeline: dict[str, Any]) -> None:
    df = pd.read_parquet(minimal_pipeline["training_set"])
    x, _ = split_features_target(df)
    assert not [c for c in x.columns if c.startswith("ordered_in_outcome_window")]
    assert not [c for c in x.columns if c.startswith("churn_")]


def test_metrics_report_recency_ablation(minimal_pipeline: dict[str, Any]) -> None:
    payload = json.loads(minimal_pipeline["metrics"].read_text(encoding="utf-8"))
    ablation = payload["leakage_ablation"]
    assert {
        "with_recency_pr_auc",
        "without_recency_pr_auc",
        "delta",
        "verdict",
    }.issubset(ablation)
    assert ablation["primary_metric"] == "without_recency_pr_auc"


def test_metrics_record_asof_and_horizon(minimal_pipeline: dict[str, Any]) -> None:
    payload = json.loads(minimal_pipeline["metrics"].read_text(encoding="utf-8"))
    assert payload["as_of_date"]
    assert int(payload["horizon_days"]) > 0
    assert payload["label_definition"].startswith("churn = 1 iff no purchase")
    assert minimal_pipeline["feature_schema"].exists()
