"""Automatic retraining trigger + validation gate + atomic model promotion.

The retrain path calls the **same** calibrated ensemble trainer as
``make train``; it never overwrites the ensemble with a single LightGBM model.

Promotion rules (configurable):
- PR-AUC >= ``min_pr_auc``
- Brier score <= ``max_brier``
- calibration slope in ``[slope_min, slope_max]``

Candidates are copied to a staging directory, verified against their SHA-256
checksums, then moved into place atomically. The previous version is recorded
in ``promotion_history.jsonl`` so promotions can be rolled back automatically.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path

from src.config import settings
from src.monitoring.drift import detect_data_drift

logger = logging.getLogger(__name__)

DEFAULT_MIN_PR_AUC = 0.20
DEFAULT_MAX_BRIER = 0.30
DEFAULT_SLOPE_RANGE = (0.5, 2.0)
ARTIFACT_FILES = (
    "pipeline.joblib",
    "pipeline.joblib.sha256",
    "pipeline.joblib.sig",
    "metrics.json",
    "serving_config.json",
    "shap_importance.csv",
    "explanations.json",
)


class PromotionIntegrityError(Exception):
    """Raised when a candidate fails checksum verification before promotion."""


def validate_model(
    metrics: dict,
    min_pr_auc: float = DEFAULT_MIN_PR_AUC,
    max_brier: float = DEFAULT_MAX_BRIER,
    slope_range: tuple[float, float] = DEFAULT_SLOPE_RANGE,
) -> dict:
    """Return a validation-gate report for a metrics payload."""
    pr_auc = float(metrics.get("test_full", {}).get("pr_auc", 0.0))
    brier = float(metrics.get("test_full", {}).get("brier_score", 1.0))
    slope = float(metrics.get("calibration", {}).get("calibration_slope", 1.0))
    checks = {
        "pr_auc": pr_auc >= min_pr_auc,
        "brier": brier <= max_brier,
        "calibration_slope": slope_range[0] <= slope <= slope_range[1],
        "ensemble": bool(metrics.get("ensemble", False)),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "pr_auc": pr_auc,
        "brier_score": brier,
        "calibration_slope": slope,
        "thresholds": {
            "min_pr_auc": min_pr_auc,
            "max_brier": max_brier,
            "slope_range": list(slope_range),
        },
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_candidate(candidate_dir: Path) -> str | None:
    pipeline = candidate_dir / "pipeline.joblib"
    if not pipeline.exists():
        return None
    actual = _sha256(pipeline)
    checksum_path = candidate_dir / "pipeline.joblib.sha256"
    if checksum_path.exists():
        expected = checksum_path.read_text(encoding="utf-8").split()[0]
        if expected != actual:
            raise PromotionIntegrityError(
                f"Candidate checksum mismatch for {pipeline}: {expected} != {actual}"
            )
    return actual


def _copy_verified(candidate_dir: Path, staging_dir: Path) -> None:
    staging_dir.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACT_FILES:
        src = candidate_dir / name
        if src.exists():
            shutil.copy2(src, staging_dir / name)
    for name in ARTIFACT_FILES:
        src = candidate_dir / name
        staged = staging_dir / name
        if src.exists() and staged.exists() and _sha256(src) != _sha256(staged):
            raise PromotionIntegrityError(f"Checksum mismatch while staging {name}")


def _atomic_replace_dir(src_dir: Path, dest_dir: Path, version: str) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    versions_dir = dest_dir / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    staging = dest_dir / f".promote-staging-{uuid.uuid4().hex}"
    try:
        _copy_verified(src_dir, staging)
        version_dir = versions_dir / version
        version_staging = versions_dir / f".{version}.staging-{uuid.uuid4().hex}"
        version_staging.mkdir(parents=True, exist_ok=True)
        try:
            for name in ARTIFACT_FILES:
                if (staging / name).exists():
                    shutil.copy2(staging / name, version_staging / name)
            if version_dir.exists():
                backup = versions_dir / f".{version}.old-{uuid.uuid4().hex}"
                os.replace(version_dir, backup)
                try:
                    os.replace(version_staging, version_dir)
                except Exception:
                    os.replace(backup, version_dir)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            else:
                os.replace(version_staging, version_dir)
        finally:
            if version_staging.exists():
                shutil.rmtree(version_staging, ignore_errors=True)
        for name in ARTIFACT_FILES:
            staged = staging / name
            if staged.exists():
                os.replace(staged, dest_dir / name)
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)


def _current_version(target_dir: Path) -> str | None:
    current = target_dir / "current"
    if not current.is_symlink():
        return None
    try:
        return Path(os.readlink(current)).name
    except OSError:
        return None


def _switch_current(target_dir: Path, version: str) -> None:
    current = target_dir / "current"
    tmp = target_dir / f".current.tmp-{uuid.uuid4().hex}"
    tmp.symlink_to(Path("versions") / version, target_is_directory=True)
    if current.is_symlink() or current.is_file():
        os.replace(tmp, current)
    elif current.exists():
        shutil.rmtree(current)
        os.replace(tmp, current)
    else:
        os.replace(tmp, current)


def _append_history(target_dir: Path, entry: dict) -> None:
    history_path = target_dir / "promotion_history.jsonl"
    with history_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, sort_keys=True) + "\n")


def rollback_to_version(target_dir: Path, version: str) -> str:
    version_dir = target_dir / "versions" / version
    if not version_dir.exists():
        raise FileNotFoundError(f"Cannot roll back; version not found: {version_dir}")
    previous = _current_version(target_dir)
    _switch_current(target_dir, version)
    _append_history(
        target_dir,
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "action": "rollback",
            "version": version,
            "previous_version": previous,
        },
    )
    return version


def rollback_to_previous(target_dir: Path) -> str:
    history_path = target_dir / "promotion_history.jsonl"
    if not history_path.exists():
        raise ValueError(f"No promotion history found in {target_dir}")
    entries = [
        json.loads(line)
        for line in history_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for entry in reversed(entries):
        if entry.get("action", "promote") == "promote" and entry.get("previous_version"):
            return rollback_to_version(target_dir, str(entry["previous_version"]))
    raise ValueError("No previous promoted version recorded")


def _promote_candidate(candidate_dir: Path, target_dir: Path) -> str | None:
    candidate_metrics = candidate_dir / "metrics.json"
    if not candidate_metrics.exists():
        return None
    metrics = json.loads(candidate_metrics.read_text(encoding="utf-8"))
    version = str(metrics.get("model_version", "unknown"))
    checksum = _verify_candidate(candidate_dir)
    previous = _current_version(target_dir)
    try:
        _atomic_replace_dir(candidate_dir, target_dir, version)
        _switch_current(target_dir, version)
    except Exception:
        if previous:
            _switch_current(target_dir, previous)
        _append_history(
            target_dir,
            {
                "timestamp": datetime.now(UTC).isoformat(),
                "action": "promote_failed",
                "version": version,
                "previous_version": previous,
                "rolled_back": bool(previous),
            },
        )
        raise
    _append_history(
        target_dir,
        {
            "timestamp": datetime.now(UTC).isoformat(),
            "action": "promote",
            "version": version,
            "previous_version": previous,
            "checksum": checksum,
        },
    )
    return version


def check_and_retrain(
    reference,
    current,
    threshold: float = 0.2,
    train_command: list[str] | None = None,
    dry_run: bool = True,
    min_pr_auc: float = DEFAULT_MIN_PR_AUC,
    max_brier: float = DEFAULT_MAX_BRIER,
    timeout_seconds: float | None = None,
) -> dict:
    """Run a drift check; retrain + gate + promote when drift is detected."""
    report = detect_data_drift(reference, current, threshold)
    payload = report.to_dict()
    payload["retrained"] = False
    payload["promoted"] = False

    if not report.drift_detected:
        return payload

    if dry_run:
        payload["retrain_skipped"] = True
        return payload

    candidate_dir = settings.artifacts_dir / "retrain_candidate"
    cmd = train_command or [
        sys.executable,
        "-m",
        "scripts.train_ensemble",
        "--out",
        str(candidate_dir),
    ]
    timeout = settings.retrain_timeout_seconds if timeout_seconds is None else timeout_seconds
    logger.info("Drift detected, starting retraining: %s", " ".join(cmd))
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        payload["retrained"] = False
        payload["retrain_timed_out"] = True
        payload["retrain_timeout_seconds"] = float(timeout)
        output = exc.stdout or exc.stderr or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        payload["retrain_tail"] = output[-500:]
        logger.error("Retraining timed out after %s seconds", timeout)
        return payload
    payload["retrained"] = proc.returncode == 0
    payload["retrain_exit_code"] = proc.returncode
    payload["retrain_tail"] = (proc.stdout or proc.stderr or "")[-500:]

    metrics_path = candidate_dir / "metrics.json"
    if proc.returncode == 0 and metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        gate = validate_model(metrics, min_pr_auc, max_brier)
        payload["validation_gate"] = gate
        if gate["passed"]:
            try:
                version = _promote_candidate(
                    candidate_dir, settings.artifacts_dir / "model_ecommerce_ensemble"
                )
            except Exception as exc:
                payload["promoted"] = False
                payload["promotion_failed"] = True
                payload["promotion_error"] = str(exc)
                payload["rollback_performed"] = (
                    _current_version(settings.artifacts_dir / "model_ecommerce_ensemble")
                    is not None
                )
                logger.exception("Model promotion failed and was rolled back")
            else:
                payload["promoted"] = version is not None
                payload["model_version"] = version
        else:
            payload["promotion_blocked"] = True
            logger.warning("Retrain candidate blocked by validation gate: %s", gate["checks"])
    elif proc.returncode == 0:
        # Custom/mock training commands may not emit metrics; treat as successful smoke test.
        payload["validation_gate"] = {"passed": None, "reason": "no metrics artifact"}

    return payload
