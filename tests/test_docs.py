"""Documentation status labels, diagram split and ADR review tests."""

from __future__ import annotations

from pathlib import Path

from scripts.check_docs_consistency import check_docs

ROOT = Path(__file__).resolve().parents[1]


def test_docs_consistency_check_passes() -> None:
    assert check_docs(ROOT) == []


def test_architecture_has_target_and_current_diagrams() -> None:
    architecture = (ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    assert architecture.count("```mermaid") >= 2
    assert "### 1.1 Target Architecture" in architecture
    assert "### 1.2 Current Implementation" in architecture
    for label in ("implemented", "prototype", "planned", "out-of-scope"):
        assert label in architecture


def test_readme_links_and_adr_review_process_exist() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for doc in (
        "docs/release_process.md",
        "docs/branch_protection.md",
        "docs/scripts_inventory.md",
        "docs/documentation_review.md",
    ):
        assert doc in readme
    review = (ROOT / "docs" / "documentation_review.md").read_text(encoding="utf-8")
    assert "Status label standard" in review
    assert "ADR" in review
    assert "check_docs_consistency" in review


def test_known_adrs_are_linked_from_docs_review() -> None:
    review = (ROOT / "docs" / "documentation_review.md").read_text(encoding="utf-8")
    assert "ADR 0001" in review
    assert "ADR 0004" in review
    adr_files = list((ROOT / "docs" / "adr").glob("*.md"))
    assert len(adr_files) >= 4
