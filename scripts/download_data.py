"""Materialize the project dataset from the committed synthetic fixture.

The original ``ecommerce_data.csv`` contains PII and cannot be redistributed.
This script copies the schema-compatible fixture to the project root and
verifies its SHA-256 checksum. If ``DATA_URL`` is set, it downloads that HTTPS
URL instead and requires ``DATA_SHA256`` so the artifact can be verified.

Usage:
    python -m scripts.download_data
    DATA_URL=https://example.com/ecommerce_data.csv \
        DATA_SHA256=<hex digest> python -m scripts.download_data
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

from src.config import PROJECT_ROOT

FIXTURE = PROJECT_ROOT / "data" / "fixtures" / "ecommerce_sample.csv"
CHECKSUM = FIXTURE.with_suffix(".sha256")
TARGET = PROJECT_ROOT / "ecommerce_data.csv"
DEFAULT_MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
_SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_https_url(url: str) -> str:
    """Require an HTTPS URL with a host and no credentials/control characters."""
    if not url or any(ch in url for ch in ("\r", "\n", "\x00")):
        raise ValueError("DATA_URL must be a single-line URL")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.netloc:
        raise ValueError(f"DATA_URL must use https://: {url!r}")
    if parsed.username or parsed.password:
        raise ValueError("DATA_URL must not embed credentials")
    return url


def safe_filename(name: str) -> str:
    """Validate a download filename and reject path traversal."""
    if (
        not name
        or Path(name).name != name
        or name in {".", ".."}
        or not _SAFE_FILENAME_RE.fullmatch(name)
    ):
        raise ValueError(f"Unsafe filename: {name!r}")
    return name


def _max_bytes() -> int:
    raw = os.getenv("DATA_MAX_BYTES", "").strip()
    if not raw:
        return DEFAULT_MAX_DOWNLOAD_BYTES
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError("DATA_MAX_BYTES must be an integer") from exc
    if value <= 0:
        raise ValueError("DATA_MAX_BYTES must be positive")
    return value


def download_file(
    url: str,
    target: Path,
    expected_sha256: str,
    max_bytes: int | None = None,
) -> str:
    """Download over HTTPS with a size cap and SHA-256 verification."""
    validated = validate_https_url(url)
    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256 or ""):
        raise ValueError("DATA_SHA256 must be a 64-character hex SHA-256 digest")
    limit = _max_bytes() if max_bytes is None else max_bytes
    request = urllib.request.Request(validated, headers={"User-Agent": "retention-intelligence"})
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f".{target.name}.part")
    digest = hashlib.sha256()
    total = 0
    try:
        # validate_https_url above enforces HTTPS.
        with urllib.request.urlopen(request, timeout=30) as response:  # nosec B310
            final_url = getattr(response, "geturl", lambda: validated)()
            validate_https_url(final_url)
            header_length = response.headers.get("Content-Length") if response.headers else None
            if header_length is not None:
                try:
                    declared = int(header_length)
                except ValueError:
                    declared = None
                if declared is not None and declared > limit:
                    raise ValueError(f"Download exceeds size limit ({declared} > {limit} bytes)")
            with part.open("wb") as out:
                while True:
                    chunk = response.read(64 * 1024)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > limit:
                        raise ValueError(f"Download exceeds size limit ({limit} bytes)")
                    digest.update(chunk)
                    out.write(chunk)
        actual = digest.hexdigest()
        if not hmac.compare_digest(actual, expected_sha256.lower()):
            raise ValueError(f"Checksum mismatch: {actual} != {expected_sha256}")
        os.replace(part, target)
        return actual
    finally:
        if part.exists():
            part.unlink()


def main() -> None:
    url = os.getenv("DATA_URL", "").strip()
    if url:
        try:
            validate_https_url(url)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        expected_sha = os.getenv("DATA_SHA256", "").strip()
        if not expected_sha:
            raise SystemExit("DATA_SHA256 is required when DATA_URL is set")
        filename = os.getenv("DATA_FILENAME", "").strip()
        if not filename:
            filename = Path(urllib.parse.urlparse(url).path).name or TARGET.name
        try:
            filename = safe_filename(filename)
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
        target = PROJECT_ROOT / filename
        print(f"Downloading licensed dataset: {url}")
        try:
            checksum = download_file(url, target, expected_sha)
        except (ValueError, OSError) as exc:
            raise SystemExit(str(exc)) from exc
        print(f"Wrote {target} ({target.stat().st_size / 1024:.1f} KiB, sha256={checksum[:16]}...)")
        return

    if not FIXTURE.exists():
        raise SystemExit(f"Fixture missing: {FIXTURE}. Run scripts/generate_fixture.py first.")
    expected = CHECKSUM.read_text(encoding="utf-8").split()[0] if CHECKSUM.exists() else ""
    actual = _sha256(FIXTURE)
    if expected and expected != actual:
        raise SystemExit(f"Checksum mismatch for {FIXTURE}: {actual} != {expected}")

    shutil.copyfile(FIXTURE, TARGET)
    print(f"Copied synthetic fixture -> {TARGET} (sha256={actual[:16]}...)")
    print("License: synthetic data, CC0-1.0. No real customer records are included.")


if __name__ == "__main__":
    main()
