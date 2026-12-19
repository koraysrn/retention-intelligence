"""Dependabot merge policy evaluation (safe patch/minor only)."""

from __future__ import annotations

import re
from typing import Any

VERSION_RE = re.compile(r"from\s+v?(\d+(?:\.\d+)*)\s+to\s+v?(\d+(?:\.\d+)*)", re.I)


def classify_bump(title: str, body: str = "") -> str:
    """Classify a Dependabot bump as major, minor, patch or unknown."""
    text = f"{title}\n{body}"
    match = VERSION_RE.search(text)
    if not match:
        return "unknown"
    old_parts = [int(part) for part in match.group(1).split(".")]
    new_parts = [int(part) for part in match.group(2).split(".")]
    while len(old_parts) < 3:
        old_parts.append(0)
    while len(new_parts) < 3:
        new_parts.append(0)
    if new_parts[0] > old_parts[0]:
        return "major"
    if new_parts[1] > old_parts[1]:
        return "minor"
    if new_parts[2] > old_parts[2]:
        return "patch"
    return "unknown"


def auto_merge_decision(pr: dict[str, Any]) -> dict[str, Any]:
    """Return whether a Dependabot PR may be auto-approved and auto-merged."""
    author = str((pr.get("author") or {}).get("login") or pr.get("author") or "")
    labels = [
        str(label.get("name") if isinstance(label, dict) else label)
        for label in pr.get("labels", [])
    ]
    if author != "dependabot[bot]":
        return {"allowed": False, "reason": "not_dependabot", "bump": "unknown"}
    if "dependencies" not in labels and not any(
        label.startswith("dependencies") for label in labels
    ):
        return {"allowed": False, "reason": "missing_dependencies_label", "bump": "unknown"}
    bump = classify_bump(str(pr.get("title", "")), str(pr.get("body", "")))
    if bump not in {"patch", "minor"}:
        return {"allowed": False, "reason": f"bump_{bump}_requires_manual_review", "bump": bump}
    return {"allowed": True, "reason": "safe_update", "bump": bump}
