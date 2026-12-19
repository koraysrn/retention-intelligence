"""Dashboard aggregates, metric payloads and readiness checks."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pandas as pd

from src.config import settings
from src.serving.artifacts import ArtifactIntegrityError, verify_model_artifact
from src.serving.batch_score import DEFAULT_SERVING_CONFIG
from src.serving.profiles import model_outputs, profiles, scores

_DASHBOARD_CACHE: dict[str, tuple[tuple, float, Any]] = {}


def reset_dashboard_caches() -> None:
    """Clear precomputed dashboard aggregates (tests and reloads)."""
    _DASHBOARD_CACHE.clear()


def _signature(*paths: Path) -> tuple:
    items: list[tuple[str, int | None, int | None]] = []
    for path in paths:
        try:
            stat = path.stat()
            items.append((str(path), stat.st_mtime_ns, stat.st_size))
        except OSError:
            items.append((str(path), None, None))
    return tuple(items)


def _cached[T](key: str, paths: tuple[Path, ...], builder: Callable[[], T]) -> T:
    signature = _signature(*paths)
    now = time.monotonic()
    entry = _DASHBOARD_CACHE.get(key)
    if entry is not None and entry[0] == signature and now < entry[1]:
        return cast(T, entry[2])
    value = builder()
    _DASHBOARD_CACHE[key] = (
        signature,
        now + float(settings.cache_ttl_seconds),
        value,
    )
    return value


def _data_paths() -> tuple[Path, ...]:
    return (
        settings.ecommerce_data,
        settings.data_processed / "scores.parquet",
        settings.data_processed / "customer_models.parquet",
    )


def _combined_customers() -> pd.DataFrame:
    """Build the merged profile + score + model-output frame once and cache it."""
    paths = _data_paths()

    def build() -> pd.DataFrame:
        frame = profiles().copy()
        frame["customer_id"] = frame["customer_id"].astype(str)
        score_frame = scores()
        if not score_frame.empty:
            score_cols = [
                col
                for col in ("customer_id", "churn_probability", "risk_tier")
                if col in score_frame.columns
            ]
            left = score_frame[score_cols].copy()
            left["customer_id"] = left["customer_id"].astype(str)
            frame = frame.merge(left, on="customer_id", how="left")
        else:
            frame["churn_probability"] = float("nan")
            frame["risk_tier"] = "low"
        output_frame = model_outputs()
        if not output_frame.empty:
            out_cols = [
                col
                for col in (
                    "customer_id",
                    "segment",
                    "predicted_clv",
                    "predicted_clv_tier",
                    "predicted_orders_12m",
                    "cart_abandon_probability",
                    "discount_sensitivity",
                )
                if col in output_frame.columns
            ]
            right = output_frame[out_cols].copy()
            right["customer_id"] = right["customer_id"].astype(str)
            frame = frame.merge(right, on="customer_id", how="left")
        else:
            for col in (
                "segment",
                "predicted_clv",
                "predicted_clv_tier",
                "cart_abandon_probability",
                "discount_sensitivity",
            ):
                frame[col] = None
        frame["_risk"] = frame["churn_probability"]
        return frame

    return _cached("combined_customers", paths, build)


def readiness_status(
    model_path: Path,
    serving_config_path: Path = DEFAULT_SERVING_CONFIG,
) -> dict[str, Any]:
    checks: dict[str, bool] = {
        "raw_data": settings.ecommerce_data.exists(),
        "scores": (settings.data_processed / "scores.parquet").exists(),
        "serving_config": serving_config_path.exists(),
        "model_artifact": model_path.exists(),
    }
    try:
        if checks["model_artifact"]:
            verify_model_artifact(model_path)
        else:
            checks["artifact_signature"] = False
    except ArtifactIntegrityError:
        checks["artifact_signature"] = False
    else:
        checks["artifact_signature"] = checks["model_artifact"]
    ready = all(checks.values())
    return {"status": "ok" if ready else "not_ready", "checks": checks}


def summary_data() -> dict:
    """Return dashboard KPI and risk distribution summary using cached scores."""
    path = settings.data_processed / "scores.parquet"

    def build() -> dict:
        if not path.exists():
            return {"available": False}
        df = scores()
        if df.empty:
            return {"available": False}
        dist = df["risk_tier"].value_counts().to_dict()
        return {
            "available": True,
            "total_customers": int(len(df)),
            "avg_churn_probability": round(float(df["churn_probability"].mean()), 4),
            "high_risk_count": int((df["risk_tier"] == "high").sum()),
            "risk_distribution": {str(k): int(v) for k, v in dist.items()},
        }

    return _cached("summary", (path,), build)


def model_metrics_data() -> dict:
    path = settings.artifacts_dir / "model_ecommerce_ensemble" / "metrics.json"

    def build() -> dict:
        if not path.exists():
            return {"available": False}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}

    return _cached("model_metrics", (path,), build)


def _distribution(df: pd.DataFrame, column: str, top: int = 6) -> list[dict]:
    series = df[column].fillna("Not set").astype(str)
    total = len(series)
    counts = series.value_counts()
    risk = df["_risk"] if "_risk" in df.columns else None
    items: list[dict] = []
    for name, count in counts.head(top).items():
        mask = series == name
        mean_risk = float(risk[mask].mean()) if risk is not None else float("nan")
        items.append(
            {
                "name": name,
                "share": round(float(count / total), 4),
                "count": int(count),
                "risk": round(mean_risk, 3) if not pd.isna(mean_risk) else None,
            }
        )
    return items


def _pct(value: float) -> float:
    return round(float(value) * 100, 1)


def business_metrics_data() -> dict:
    """Return precomputed business metrics and model-risk linkage."""
    return _cached("business_metrics", _data_paths(), _business_metrics_uncached)


def _business_metrics_uncached() -> dict:
    if not settings.ecommerce_data.exists():
        return {"available": False}
    df = _combined_customers()
    return {
        "available": True,
        "total_customers": int(len(df)),
        "categories": [
            {
                "id": "sales",
                "name": "Sales & Revenue",
                "metrics": [
                    {
                        "label": "Total Orders",
                        "value": int(df["total_orders"].sum()),
                        "format": "number",
                    },
                    {
                        "label": "Total Spend",
                        "value": round(float(df["total_spend_usd"].sum()), 2),
                        "format": "currency",
                    },
                    {
                        "label": "Avg Basket Value",
                        "value": round(float(df["avg_order_value"].mean()), 2),
                        "format": "currency",
                    },
                    {
                        "label": "Avg Discount Rate",
                        "value": round(float(df["avg_discount_pct"].mean()), 1),
                        "format": "percent",
                    },
                ],
                "distributions": [],
            },
            {
                "id": "profile",
                "name": "Customer Profile",
                "metrics": [
                    {
                        "label": "Repeat Purchase Rate",
                        "value": _pct(df["is_repeat_customer"].mean()),
                        "format": "percent",
                    },
                ],
                "distributions": [
                    {"label": "Demographic Segments", "items": _distribution(df, "age_group")},
                    {"label": "Location Distribution", "items": _distribution(df, "country")},
                    {"label": "Lifetime Value Segments", "items": _distribution(df, "clv_tier")},
                ],
            },
            {
                "id": "engagement",
                "name": "Digital Engagement",
                "metrics": [
                    {
                        "label": "Avg Sessions / Customer",
                        "value": round(float(df["total_sessions"].mean()), 1),
                        "format": "number",
                    },
                    {
                        "label": "Cart Abandonment Rate",
                        "value": _pct(df["has_abandoned_cart"].mean()),
                        "format": "percent",
                    },
                ],
                "distributions": [
                    {
                        "label": "Traffic Device Preference",
                        "items": _distribution(df, "preferred_device_sess"),
                    },
                    {
                        "label": "Traffic Source",
                        "items": _distribution(df, "preferred_source_sess"),
                    },
                ],
            },
            {
                "id": "experience",
                "name": "Experience & Preferences",
                "metrics": [
                    {
                        "label": "Avg Satisfaction Score",
                        "value": round(float(df["avg_rating_given"].mean()), 2),
                        "format": "number",
                    },
                ],
                "distributions": [
                    {"label": "Payment Habits", "items": _distribution(df, "preferred_payment")},
                    {
                        "label": "Order Device Preference",
                        "items": _distribution(df, "preferred_device_ord"),
                    },
                    {"label": "Order Channel", "items": _distribution(df, "preferred_source")},
                    {"label": "Top Categories", "items": _distribution(df, "top_category_bought")},
                ],
            },
        ],
    }


def experiments_data() -> dict:
    path = settings.artifacts_dir / "ab_experiment_report.json"

    def build() -> dict:
        if not path.exists():
            return {"available": False}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}

    return _cached("experiments", (path,), build)


def population_data() -> dict:
    """Return precomputed population-wide average values for dashboard tiles."""
    return _cached("population", _data_paths(), _population_uncached)


def _population_uncached() -> dict:
    if not settings.ecommerce_data.exists():
        return {"available": False}
    df = _combined_customers()

    def top(column: str) -> str:
        counts = df[column].dropna().astype(str).value_counts()
        return str(counts.index[0]) if len(counts) else ""

    def mean_or_none(column: str, digits: int = 2) -> float | None:
        if column in df.columns and df[column].notna().any():
            return round(float(df[column].mean()), digits)
        return None

    result = {
        "available": True,
        "total_customers": int(len(df)),
        "age_avg": round(float(df["age"].mean()), 1),
        "total_orders_avg": round(float(df["total_orders"].mean()), 1),
        "total_orders_sum": int(df["total_orders"].sum()),
        "total_spend_sum": round(float(df["total_spend_usd"].sum()), 2),
        "total_spend_avg": round(float(df["total_spend_usd"].mean()), 2),
        "avg_order_value_avg": round(float(df["avg_order_value"].mean()), 2),
        "avg_discount_pct_avg": round(float(df["avg_discount_pct"].mean()), 1),
        "predicted_clv_avg": mean_or_none("predicted_clv"),
        "segment_top": top("segment"),
        "clv_tier_top": top("predicted_clv_tier"),
        "repeat_rate": round(float(df["is_repeat_customer"].mean()) * 100, 1),
        "total_sessions_avg": round(float(df["total_sessions"].mean()), 1),
        "device_sess_top": top("preferred_device_sess"),
        "source_sess_top": top("preferred_source_sess"),
        "cart_abandon_rate": round(float(df["has_abandoned_cart"].mean()) * 100, 1),
        "cart_abandon_prob_avg": (
            round(float(df["cart_abandon_probability"].mean()) * 100, 1)
            if df["cart_abandon_probability"].notna().any()
            else None
        ),
        "payment_top": top("preferred_payment"),
        "device_ord_top": top("preferred_device_ord"),
        "source_ord_top": top("preferred_source"),
        "top_category": top("top_category_bought"),
        "avg_rating_avg": round(float(df["avg_rating_given"].mean()), 2),
        "discount_sensitivity_avg": mean_or_none("discount_sensitivity", 1),
    }
    return result


def insights_data() -> dict:
    """Generate 5 data-driven insights from the precomputed customer frame."""
    return _cached("insights", _data_paths(), _insights_uncached)


def _insights_uncached() -> dict:
    if not settings.ecommerce_data.exists():
        return {"available": False, "insights": []}
    df = _combined_customers()

    items: list[dict] = []
    has_risk = bool(df["churn_probability"].notna().any())
    if has_risk:
        by_age = df.groupby("age_group")["churn_probability"].mean().sort_values(ascending=False)
        if len(by_age):
            items.append(
                {
                    "title": "Highest-risk demographic",
                    "text": (
                        f"The {by_age.index[0]} age group shows the highest average "
                        f"churn risk at {by_age.iloc[0] * 100:.1f}%."
                    ),
                }
            )
    if has_risk:
        by_repeat = df.groupby("is_repeat_customer")["churn_probability"].mean()
        if 0 in by_repeat.index and 1 in by_repeat.index:
            gap = (by_repeat.loc[0] - by_repeat.loc[1]) * 100
            items.append(
                {
                    "title": "Repeat buyers churn less",
                    "text": (
                        f"One-time buyers carry {gap:.1f} percentage points more "
                        "churn risk than repeat buyers."
                    ),
                }
            )
    abandoned_rate = float(df["has_abandoned_cart"].mean()) * 100
    items.append(
        {
            "title": "Cart abandonment",
            "text": (
                f"{abandoned_rate:.1f}% of customers have abandoned a cart - a "
                "direct re-engagement opportunity."
            ),
        }
    )
    top_cat = df["top_category_bought"].value_counts()
    if len(top_cat):
        share = float(top_cat.iloc[0] / len(df)) * 100
        items.append(
            {
                "title": "Most popular category",
                "text": (
                    f"'{top_cat.index[0]}' is the top category, bought by "
                    f"{share:.1f}% of customers."
                ),
            }
        )
    if has_risk:
        high_mask = df["risk_tier"] == "high"
        low_mask = df["risk_tier"] == "low"
        if high_mask.any() and low_mask.any():
            high_disc = float(df.loc[high_mask, "avg_discount_pct"].fillna(0).mean())
            low_disc = float(df.loc[low_mask, "avg_discount_pct"].fillna(0).mean())
            items.append(
                {
                    "title": "Discount dependency",
                    "text": (
                        f"High-risk customers average {high_disc:.1f}% discount vs "
                        f"{low_disc:.1f}% for low-risk customers."
                    ),
                }
            )
    if len(items) < 5:
        avg_rating = float(df["avg_rating_given"].mean())
        items.append(
            {
                "title": "Customer satisfaction",
                "text": f"Average rating given by customers is {avg_rating:.2f} / 5.",
            }
        )
    return {"available": True, "insights": items[:5]}
