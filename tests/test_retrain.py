"""Retraining trigger + validation gate tests."""

import sys

import numpy as np
import pandas as pd
from src.monitoring.retrain import check_and_retrain, validate_model


def _frames(drift: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 5000)})
    cur = pd.DataFrame({"x": rng.normal(3 if drift else 0, 1, 5000)})
    return ref, cur


def test_no_drift_no_retrain() -> None:
    ref, cur = _frames(drift=False)
    payload = check_and_retrain(ref, cur, threshold=0.2, dry_run=False)
    assert payload["drift_detected"] is False
    assert payload["retrained"] is False


def test_drift_dry_run_skips_retrain() -> None:
    ref, cur = _frames(drift=True)
    payload = check_and_retrain(ref, cur, threshold=0.2, dry_run=True)
    assert payload["drift_detected"] is True
    assert payload["retrained"] is False
    assert payload.get("retrain_skipped") is True


def test_drift_triggers_retrain_with_mock_command() -> None:
    ref, cur = _frames(drift=True)
    cmd = [sys.executable, "-c", "print('mock train ok')"]
    payload = check_and_retrain(ref, cur, threshold=0.2, dry_run=False, train_command=cmd)
    assert payload["drift_detected"] is True
    assert payload["retrained"] is True
    assert "mock train ok" in payload.get("retrain_tail", "")


def test_retrain_subprocess_timeout_is_reported() -> None:
    ref, cur = _frames(drift=True)
    cmd = [sys.executable, "-c", "import time; time.sleep(5)"]
    payload = check_and_retrain(
        ref,
        cur,
        threshold=0.2,
        dry_run=False,
        train_command=cmd,
        timeout_seconds=0.1,
    )
    assert payload["drift_detected"] is True
    assert payload["retrained"] is False
    assert payload["retrain_timed_out"] is True


def _candidate(directory, version: str, payload: bytes = b"model-bytes") -> None:
    from src.serving.artifacts import sign_model_artifact

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metrics.json").write_text(
        '{"model_version": "' + version + '"}', encoding="utf-8"
    )
    (directory / "pipeline.joblib").write_bytes(payload)
    sign_model_artifact(directory / "pipeline.joblib")


def test_promotion_is_checksum_checked_and_atomic(tmp_path) -> None:
    from src.monitoring.retrain import PromotionIntegrityError, _promote_candidate

    target = tmp_path / "ensemble"
    candidate = tmp_path / "candidate-v1"
    _candidate(candidate, "ensemble-v1")
    version = _promote_candidate(candidate, target)
    assert version == "ensemble-v1"
    assert (target / "current").resolve() == (target / "versions" / "ensemble-v1").resolve()
    history = (target / "promotion_history.jsonl").read_text(encoding="utf-8")
    assert "ensemble-v1" in history
    assert "checksum" in history

    corrupt = tmp_path / "candidate-corrupt"
    _candidate(corrupt, "ensemble-corrupt")
    checksum_file = corrupt / "pipeline.joblib.sha256"
    checksum_file.chmod(0o644)
    checksum_file.write_text("0" * 64 + "  pipeline.joblib\n")
    try:
        _promote_candidate(corrupt, target)
        raise AssertionError("expected checksum failure")
    except PromotionIntegrityError:
        pass
    assert (target / "current").resolve() == (target / "versions" / "ensemble-v1").resolve()


def test_rollback_returns_to_previous_version(tmp_path) -> None:
    from src.monitoring.retrain import _promote_candidate, rollback_to_previous

    target = tmp_path / "ensemble"
    first = tmp_path / "candidate-v1"
    second = tmp_path / "candidate-v2"
    _candidate(first, "ensemble-v1", b"v1")
    _candidate(second, "ensemble-v2", b"v2")
    _promote_candidate(first, target)
    _promote_candidate(second, target)
    assert (target / "current").resolve() == (target / "versions" / "ensemble-v2").resolve()
    rolled_back = rollback_to_previous(target)
    assert rolled_back == "ensemble-v1"
    assert (target / "current").resolve() == (target / "versions" / "ensemble-v1").resolve()


def test_drift_cli_and_scheduler_are_wired() -> None:
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    assert (root / "scripts" / "check_drift.py").exists()
    cronjob = root / "deploy" / "k8s" / "drift-cronjob.yaml"
    assert cronjob.exists()
    text = cronjob.read_text(encoding="utf-8")
    assert "kind: CronJob" in text and "schedule:" in text
    assert "scripts.check_drift" in text
    makefile = (root / "Makefile").read_text(encoding="utf-8")
    assert "drift-check:" in makefile


def test_validation_gate_accepts_calibrated_ensemble() -> None:
    metrics = {
        "ensemble": True,
        "test_full": {"pr_auc": 0.42, "brier_score": 0.12},
        "calibration": {"calibration_slope": 1.0},
    }
    gate = validate_model(metrics)
    assert gate["passed"] is True


def test_validation_gate_blocks_bad_model() -> None:
    metrics = {
        "ensemble": False,
        "test_full": {"pr_auc": 0.05, "brier_score": 0.80},
        "calibration": {"calibration_slope": 4.0},
    }
    gate = validate_model(metrics)
    assert gate["passed"] is False
    assert gate["checks"]["ensemble"] is False
    assert gate["checks"]["pr_auc"] is False
    assert gate["checks"]["brier"] is False
    assert gate["checks"]["calibration_slope"] is False
