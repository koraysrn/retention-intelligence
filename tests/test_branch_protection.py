"""Branch protection and Dependabot policy tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.apply_branch_protection import build_payload, validate_policy
from scripts.dependabot_policy import auto_merge_decision, classify_bump

ROOT = Path(__file__).resolve().parents[1]


def test_branch_protection_policy_blocks_direct_and_force_pushes() -> None:
    policy = json.loads((ROOT / "configs" / "branch_protection.json").read_text())
    validated = validate_policy(policy)
    payload = build_payload(validated)
    assert payload["allow_force_pushes"] is False
    assert payload["allow_deletions"] is False
    assert payload["enforce_admins"] is True
    assert payload["required_pull_request_reviews"]["required_approving_review_count"] == 1
    assert set(payload["required_status_checks"]["contexts"]) >= {
        "Lint & Typecheck",
        "Tests (3.12)",
        "Tests (3.15)",
        "dbt",
        "Frontend Build",
        "Frontend Tests",
        "Security Scans",
    }
    bad = dict(policy, allow_force_pushes=True)
    with pytest.raises(ValueError):
        validate_policy(bad)
    missing_reviews = dict(policy)
    missing_reviews["required_pull_request_reviews"] = {"required_approving_review_count": 0}
    with pytest.raises(ValueError):
        validate_policy(missing_reviews)


def test_dependabot_policy_allows_only_patch_and_minor() -> None:
    assert classify_bump("Bump requests from 2.31.0 to 2.32.0") == "minor"
    assert classify_bump("Bump requests from 2.32.0 to 2.32.1") == "patch"
    assert classify_bump("Bump numpy from 2.0.0 to 3.0.0") == "major"
    assert classify_bump("Update dependency", "") == "unknown"

    base = {
        "author": {"login": "dependabot[bot]"},
        "labels": [{"name": "dependencies"}, {"name": "python"}],
    }
    patch = auto_merge_decision({**base, "title": "Bump requests from 2.32.0 to 2.32.1"})
    assert patch["allowed"] is True and patch["bump"] == "patch"
    major = auto_merge_decision({**base, "title": "Bump numpy from 2.0.0 to 3.0.0"})
    assert major["allowed"] is False and major["reason"].endswith("manual_review")
    human = auto_merge_decision(
        {**base, "author": {"login": "someone"}, "title": "Bump requests 2.0.0 to 2.0.1"}
    )
    assert human["allowed"] is False


def test_dependabot_config_and_workflow_cover_security_updates() -> None:
    config = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert "security-updates" in config
    assert "applies-to" in config
    workflow = (ROOT / ".github" / "workflows" / "dependabot-auto-merge.yml").read_text(
        encoding="utf-8"
    )
    helper = (ROOT / "scripts" / "dependabot_auto_merge.py").read_text(encoding="utf-8")
    assert "dependabot[bot]" in workflow
    assert '"--auto"' in helper and '"--squash"' in helper
    assert "dependabot_policy" in helper
    docs = (ROOT / "docs" / "branch_protection.md").read_text(encoding="utf-8")
    assert "required" in docs.lower()
    assert "force push" in docs.lower() or "force pushes" in docs.lower()
