"""Semantic version bump helper for release commits."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

SEMVER_RE = re.compile(r"^(?P<major>0|[1-9]\d*)\.(?P<minor>0|[1-9]\d*)\.(?P<patch>0|[1-9]\d*)$")


def bump_semver(version: str, part: str) -> str:
    """Return the next semantic version for major, minor or patch."""
    match = SEMVER_RE.match(version)
    if not match:
        raise ValueError(f"Invalid semantic version: {version}")
    major, minor, patch = (int(match.group(name)) for name in ("major", "minor", "patch"))
    if part == "major":
        return f"{major + 1}.0.0"
    if part == "minor":
        return f"{major}.{minor + 1}.0"
    if part == "patch":
        return f"{major}.{minor}.{patch + 1}"
    raise ValueError(f"Unknown bump part: {part}")


def update_version_files(root: Path, version: str) -> None:
    """Write the version to Python, package metadata and frontend manifests."""
    if not SEMVER_RE.match(version):
        raise ValueError(f"Invalid semantic version: {version}")
    version_file = root / "src" / "version.py"
    if version_file.exists():
        text = version_file.read_text(encoding="utf-8")
        version_file.write_text(
            re.sub(r'__version__ = "[^"]+"', f'__version__ = "{version}"', text),
            encoding="utf-8",
        )
    pyproject = root / "pyproject.toml"
    if pyproject.exists():
        text = pyproject.read_text(encoding="utf-8")
        text = re.sub(r'(?m)^version = "[^"]+"$', f'version = "{version}"', text, count=1)
        pyproject.write_text(text, encoding="utf-8")
    package_json = root / "frontend" / "package.json"
    if package_json.exists():
        text = package_json.read_text(encoding="utf-8")
        text = re.sub(r'("version":\s*")[^"]+(")', rf"\g<1>{version}\g<2>", text, count=1)
        package_json.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> str:
    from src.version import __version__

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", default=None)
    parser.add_argument("--bump", choices=("major", "minor", "patch"), default=None)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.version and not args.bump:
        parser.error("Provide --version or --bump")
    target = args.version or bump_semver(__version__, args.bump or "patch")
    if not args.dry_run:
        update_version_files(args.root, target)
    return target


if __name__ == "__main__":
    print(main())
