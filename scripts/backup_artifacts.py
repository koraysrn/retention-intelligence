"""Create, verify and restore artifact/data backups with checksum manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from datetime import UTC, datetime
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_backup(
    sources: list[Path],
    out_path: Path,
    metadata_path: Path | None = None,
) -> dict:
    """Archive sources and write a SHA-256 manifest beside the archive."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = [source for source in sources if source.exists()]
    with tarfile.open(out_path, "w:gz") as archive:
        for source in existing:
            archive.add(source, arcname=source.name)
    digest = _sha256(out_path)
    checksum_path = out_path.with_name(out_path.name + ".sha256")
    checksum_path.write_text(f"{digest}  {out_path.name}\n", encoding="utf-8")
    metadata = {
        "created_at": datetime.now(UTC).isoformat(),
        "archive": out_path.name,
        "sha256": digest,
        "sources": [source.name for source in existing],
        "size_bytes": out_path.stat().st_size,
    }
    meta_target = metadata_path or out_path.with_name(out_path.name + ".json")
    meta_target.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def verify_backup(archive_path: Path, checksum_path: Path | None = None) -> bool:
    """Verify the archive SHA-256 against its manifest."""
    checksum_file = checksum_path or archive_path.with_name(archive_path.name + ".sha256")
    if not archive_path.exists() or not checksum_file.exists():
        return False
    expected = checksum_file.read_text(encoding="utf-8").split()[0]
    return _sha256(archive_path) == expected


def _safe_members(archive: tarfile.TarFile, dest: Path) -> list[tarfile.TarInfo]:
    safe: list[tarfile.TarInfo] = []
    root = dest.resolve()
    for member in archive.getmembers():
        target = (dest / member.name).resolve()
        if (
            not str(target).startswith(str(root))
            or member.name.startswith("/")
            or ".." in Path(member.name).parts
        ):
            raise ValueError(f"Unsafe archive member: {member.name}")
        safe.append(member)
    return safe


def restore_backup(
    archive_path: Path,
    dest: Path,
    checksum_path: Path | None = None,
) -> list[str]:
    """Verify checksum, reject path traversal and extract into dest."""
    if not verify_backup(archive_path, checksum_path):
        raise ValueError(f"Backup checksum verification failed: {archive_path}")
    dest.mkdir(parents=True, exist_ok=True)
    restored: list[str] = []
    with tarfile.open(archive_path, "r:gz") as archive:
        members = _safe_members(archive, dest)
        archive.extractall(dest, members=members, filter="data")
        restored = [member.name for member in members]
    return restored


def main(argv: list[str] | None = None) -> int:
    from src.config import settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", action="store_true")
    parser.add_argument("--verify", type=Path, default=None)
    parser.add_argument("--restore", type=Path, default=None)
    parser.add_argument("--dest", type=Path, default=Path("restore"))
    parser.add_argument("--out-dir", type=Path, default=settings.artifacts_dir / "backups")
    args = parser.parse_args(argv)
    if args.verify:
        ok = verify_backup(args.verify)
        print(json.dumps({"verified": ok, "archive": str(args.verify)}))
        return 0 if ok else 1
    if args.restore:
        restored = restore_backup(args.restore, args.dest)
        print(json.dumps({"restored": restored, "dest": str(args.dest)}))
        return 0
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    archive = args.out_dir / f"retention-backup-{timestamp}.tar.gz"
    metadata = create_backup(
        [
            settings.artifacts_dir / "model_ecommerce_ensemble",
            settings.artifacts_dir / "action_audit.jsonl",
            settings.artifacts_dir / "idempotency.sqlite3",
            settings.data_processed,
            settings.data_raw,
        ],
        archive,
    )
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
