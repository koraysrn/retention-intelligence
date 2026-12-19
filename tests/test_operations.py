"""Backup/restore, DSAR and operational runbook tests."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

import pandas as pd
import pytest
from scripts.backup_artifacts import create_backup, restore_backup, verify_backup
from scripts.dsar import access_request, erase_request

ROOT = Path(__file__).resolve().parents[1]


def test_backup_verify_restore_and_tamper_detection(tmp_path: Path) -> None:
    source = tmp_path / "artifacts" / "model"
    source.mkdir(parents=True)
    (source / "pipeline.joblib").write_bytes(b"model-bytes")
    archive = tmp_path / "backups" / "backup.tar.gz"
    metadata = create_backup([source], archive)
    assert metadata["sha256"]
    assert verify_backup(archive) is True
    restored = restore_backup(archive, tmp_path / "restore")
    assert "model" in restored
    assert (tmp_path / "restore" / "model" / "pipeline.joblib").read_bytes() == b"model-bytes"

    checksum = archive.with_name(archive.name + ".sha256")
    checksum.write_text("0" * 64 + "  backup.tar.gz\n", encoding="utf-8")
    assert verify_backup(archive) is False
    with pytest.raises(ValueError, match="checksum"):
        restore_backup(archive, tmp_path / "restore2")

    evil = tmp_path / "evil.tar.gz"
    with tarfile.open(evil, "w:gz") as tar:
        info = tarfile.TarInfo("../escape.txt")
        info.size = 0
        tar.addfile(info, fileobj=None)
    good_sha = __import__("hashlib").sha256(evil.read_bytes()).hexdigest()
    evil.with_name(evil.name + ".sha256").write_text(f"{good_sha}  evil.tar.gz\n")
    with pytest.raises(ValueError, match="Unsafe archive"):
        restore_backup(evil, tmp_path / "restore3")


def test_dsar_access_and_erasure(tmp_path: Path) -> None:
    profiles = tmp_path / "profiles.csv"
    pd.DataFrame(
        {
            "customer_id": ["1", "2"],
            "name": ["Alice", "Bob"],
            "email": ["alice@example.com", "bob@example.com"],
        }
    ).to_csv(profiles, index=False)
    scores = tmp_path / "scores.parquet"
    pd.DataFrame({"customer_id": ["1", "2"], "churn_probability": [0.9, 0.2]}).to_parquet(
        scores, index=False
    )
    paths = {"profiles": profiles, "scores": scores}
    access = access_request("1", paths)
    assert access["records"]["profiles"][0]["name"] == "Alice"
    assert len(access["records"]["scores"]) == 1

    artifacts = tmp_path / "artifacts"
    dry = erase_request("1", paths, artifacts, apply=False)
    assert dry["applied"] is False
    assert dry["counts"] == {"profiles": 1, "scores": 1}
    assert pd.read_csv(profiles).shape[0] == 2

    applied = erase_request("1", paths, artifacts, apply=True)
    assert applied["applied"] is True
    remaining = pd.read_csv(profiles, dtype={"customer_id": str})
    assert remaining["customer_id"].tolist() == ["2"]
    remaining_scores = pd.read_parquet(scores)
    assert remaining_scores["customer_id"].astype(str).tolist() == ["2"]
    audit = (artifacts / "dsar_audit.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(audit[-1])["customer_id"] == "1"


def test_runbook_and_disaster_recovery_cover_required_procedures() -> None:
    runbook = (ROOT / "docs" / "operations_runbook.md").read_text(encoding="utf-8")
    for phrase in (
        "Start, stop and health checks",
        "Model rollback procedure",
        "Artifact and data backup procedure",
        "KVKK/GDPR access and deletion procedures",
        "Incident response and alert triage",
    ):
        assert phrase in runbook
    dr = (ROOT / "docs" / "disaster_recovery.md").read_text(encoding="utf-8")
    assert "RTO" in dr and "RPO" in dr
    assert "restore" in dr.lower()
    incident = (ROOT / "docs" / "incident_response.md").read_text(encoding="utf-8")
    alerts = (ROOT / "configs" / "alerts.yaml").read_text(encoding="utf-8")
    for alert in ("api_error_rate_high", "model_score_distribution_drift", "batch_job_failed"):
        assert alert in alerts and alert in incident
