"""Release tooling, version consistency and changelog tests."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from scripts.release import bump_semver, update_version_files
from scripts.release_notes import generate_release_notes, parse_commit

ROOT = Path(__file__).resolve().parents[1]


def test_semver_bump() -> None:
    assert bump_semver("0.2.0", "patch") == "0.2.1"
    assert bump_semver("0.2.0", "minor") == "0.3.0"
    assert bump_semver("0.2.0", "major") == "1.0.0"
    with pytest.raises(ValueError):
        bump_semver("1.2", "patch")
    with pytest.raises(ValueError):
        bump_semver("1.2.3", "build")


def test_update_version_files(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "frontend").mkdir()
    (tmp_path / "src" / "version.py").write_text('__version__ = "0.1.0"\n', encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "x"\nversion = "0.1.0"\n', encoding="utf-8"
    )
    (tmp_path / "frontend" / "package.json").write_text(
        '{\n  "name": "x",\n  "version": "0.1.0"\n}\n', encoding="utf-8"
    )
    update_version_files(tmp_path, "1.2.3")
    assert '__version__ = "1.2.3"' in (tmp_path / "src" / "version.py").read_text()
    assert 'version = "1.2.3"' in (tmp_path / "pyproject.toml").read_text()
    assert '"version": "1.2.3"' in (tmp_path / "frontend" / "package.json").read_text()
    with pytest.raises(ValueError):
        update_version_files(tmp_path, "not-semver")


def test_release_notes_group_commits_and_prs() -> None:
    commits = [
        parse_commit("feat(api): add endpoint", "Refs: #12", "abcdef123456"),
        parse_commit("fix(actions): block send", "", "1234567890ab"),
        parse_commit("random subject", "", "9999999"),
    ]
    notes = generate_release_notes(
        commits,
        "0.2.0",
        date="2026-12-19",
        pull_requests=[{"number": 7, "title": "Release 0.2.0"}],
    )
    assert "# Release v0.2.0" in notes
    assert "## Added" in notes
    assert "**api**: add endpoint" in notes
    assert "(#12)" in notes
    assert "## Fixed" in notes
    assert "#7: Release 0.2.0" in notes


def test_version_files_changelog_and_release_workflow_are_consistent() -> None:
    import json
    import tomllib

    from src.version import __version__

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    package = json.loads((ROOT / "frontend" / "package.json").read_text(encoding="utf-8"))
    assert re.fullmatch(r"\d+\.\d+\.\d+", __version__)
    assert pyproject["project"]["version"] == __version__
    assert package["version"] == __version__
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert f"## [{__version__}]" in changelog
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "tags:" in workflow and "v*.*.*" in workflow
    assert "gh release create" in workflow
    assert "scripts.release_notes" in workflow
    assert "gh pr list" in workflow
