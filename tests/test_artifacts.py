"""Model artifact checksum, signature and permission tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from joblib import dump
from src.serving.artifacts import (
    ArtifactIntegrityError,
    sign_model_artifact,
    verify_model_artifact,
)
from src.serving.batch_score import load_model


def _artifact(tmp_path: Path) -> Path:
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    path = model_dir / "pipeline.joblib"
    dump({"threshold": 0.5}, path)
    return path


def test_sign_and_verify_roundtrip(tmp_path) -> None:
    path = _artifact(tmp_path)
    checksum = sign_model_artifact(path)
    assert verify_model_artifact(path) == checksum
    assert load_model(path) == {"threshold": 0.5}


def test_tampered_artifact_is_rejected(tmp_path) -> None:
    path = _artifact(tmp_path)
    sign_model_artifact(path)
    path.chmod(0o640)
    path.write_bytes(path.read_bytes() + b"tampered")
    path.chmod(0o440)
    with pytest.raises(ArtifactIntegrityError, match="checksum"):
        verify_model_artifact(path)


def test_missing_checksum_or_signature_is_rejected(tmp_path) -> None:
    path = _artifact(tmp_path)
    path.chmod(0o440)
    path.parent.chmod(0o750)
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        verify_model_artifact(path)
    sign_model_artifact(path)
    (path.parent / (path.name + ".sig")).unlink()
    with pytest.raises(ArtifactIntegrityError, match="missing"):
        verify_model_artifact(path)


def test_wrong_signing_key_is_rejected(tmp_path) -> None:
    path = _artifact(tmp_path)
    sign_model_artifact(path, key="key-one")
    with pytest.raises(ArtifactIntegrityError, match="signature"):
        verify_model_artifact(path, key="key-two")


def test_group_or_world_writable_artifact_is_rejected(tmp_path) -> None:
    path = _artifact(tmp_path)
    sign_model_artifact(path)
    path.chmod(0o660)
    with pytest.raises(ArtifactIntegrityError, match="writable"):
        verify_model_artifact(path)


def test_group_or_world_writable_directory_is_rejected(tmp_path) -> None:
    path = _artifact(tmp_path)
    sign_model_artifact(path)
    path.parent.chmod(0o770)
    with pytest.raises(ArtifactIntegrityError, match="directory"):
        verify_model_artifact(path)
