"""Signed model artifact helpers (SHA-256 checksum + HMAC signature).

Joblib is still a pickle-based format, so the loader verifies the SHA-256
checksum and HMAC signature before deserialising and refuses artifacts or
directories that are group/world writable.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import stat
from pathlib import Path

from src.config import settings

CHECKSUM_SUFFIX = ".sha256"
SIGNATURE_SUFFIX = ".sig"


class ArtifactIntegrityError(Exception):
    """Raised when a model artifact fails checksum, signature or permission checks."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _signature(path: Path, checksum: str, key: str) -> str:
    payload = f"sha256:{path.name}:{checksum}".encode()
    return hmac.new(key.encode(), payload, hashlib.sha256).hexdigest()


def _sidecar(model_path: Path, suffix: str) -> Path:
    return model_path.with_name(model_path.name + suffix)


def harden_artifact_permissions(model_path: Path) -> None:
    """Make the artifact read-only and remove group/world write permissions."""
    os.chmod(model_path, 0o440)
    os.chmod(model_path.parent, 0o700)


def sign_model_artifact(model_path: Path | str, key: str | None = None) -> str:
    """Write checksum and HMAC signature sidecars and harden permissions."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found: {path}")
    signing_key = key or settings.artifact_signing_key
    checksum = _sha256_file(path)
    _sidecar(path, CHECKSUM_SUFFIX).write_text(f"{checksum}  {path.name}\n", encoding="utf-8")
    _sidecar(path, SIGNATURE_SUFFIX).write_text(
        _signature(path, checksum, signing_key) + "\n", encoding="utf-8"
    )
    os.chmod(_sidecar(path, CHECKSUM_SUFFIX), 0o440)
    os.chmod(_sidecar(path, SIGNATURE_SUFFIX), 0o440)
    harden_artifact_permissions(path)
    return checksum


def verify_model_artifact(model_path: Path | str, key: str | None = None) -> str:
    """Verify checksum, HMAC signature and permissions before deserialisation."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model not found: {path}")
    file_mode = stat.S_IMODE(path.stat().st_mode)
    if file_mode & 0o022:
        raise ArtifactIntegrityError("Model artifact is group/world writable")
    dir_mode = stat.S_IMODE(path.parent.stat().st_mode)
    if dir_mode & 0o022:
        raise ArtifactIntegrityError("Model artifact directory is group/world writable")

    checksum_path = _sidecar(path, CHECKSUM_SUFFIX)
    signature_path = _sidecar(path, SIGNATURE_SUFFIX)
    if not checksum_path.exists() or not signature_path.exists():
        raise ArtifactIntegrityError("Model artifact checksum or signature is missing")
    expected_checksum = checksum_path.read_text(encoding="utf-8").split()[0]
    actual_checksum = _sha256_file(path)
    if not hmac.compare_digest(actual_checksum, expected_checksum):
        raise ArtifactIntegrityError("Model artifact checksum mismatch")
    signing_key = key or settings.artifact_signing_key
    expected_signature = signature_path.read_text(encoding="utf-8").strip()
    actual_signature = _signature(path, actual_checksum, signing_key)
    if not hmac.compare_digest(actual_signature, expected_signature):
        raise ArtifactIntegrityError("Model artifact signature mismatch")
    return actual_checksum
