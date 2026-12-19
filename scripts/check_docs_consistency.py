"""Check documentation status labels, diagram split, links and ADR alignment."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STATUS_LABELS = ("implemented", "prototype", "planned", "out-of-scope")


def check_docs(root: Path = ROOT) -> list[str]:
    """Return documentation consistency problems."""
    problems: list[str] = []
    readme_path = root / "README.md"
    architecture_path = root / "docs" / "architecture.md"
    readme = readme_path.read_text(encoding="utf-8")
    architecture = architecture_path.read_text(encoding="utf-8")

    for label in STATUS_LABELS:
        if label not in readme:
            problems.append(f"README.md missing status label: {label}")
        if label not in architecture:
            problems.append(f"docs/architecture.md missing status label: {label}")

    if architecture.count("```mermaid") < 2:
        problems.append("docs/architecture.md must contain separate target and current diagrams")
    if (
        "1.1 Target Architecture" not in architecture
        or "1.2 Current Implementation" not in architecture
    ):
        problems.append("docs/architecture.md must label target and current diagrams separately")
    if "out-of-scope" not in architecture:
        problems.append("docs/architecture.md must describe out-of-scope components")

    # README markdown links must resolve.
    for match in re.finditer(r"\[[^\]]+\]\(([^)#]+)(?:#[^)]*)?\)", readme):
        target = match.group(1).strip()
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        if not (root / target).exists():
            problems.append(f"README link target missing: {target}")

    adr_dir = root / "docs" / "adr"
    if not adr_dir.exists() or not list(adr_dir.glob("*.md")):
        problems.append("docs/adr directory is missing ADR files")
    adr1 = (adr_dir / "0001-stratified-vs-temporal-split.md").read_text(encoding="utf-8").lower()
    if "stratified" not in adr1 or "walk-forward" not in adr1:
        problems.append("ADR 0001 must document the stratified vs temporal decision")
    if "production rag" in readme.lower() and "not" not in readme.lower():
        problems.append("README must not claim production RAG without qualification")

    inventory = root / "docs" / "scripts_inventory.md"
    if not inventory.exists():
        problems.append("docs/scripts_inventory.md is missing")
    return problems


def main() -> int:
    issues = check_docs(ROOT)
    if issues:
        for issue in issues:
            print(f"ERROR: {issue}")
        return 1
    print("Documentation consistency check passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
