"""CI security workflow, pre-commit hygiene and README flow tests."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_security_workflow_covers_scans_and_hygiene() -> None:
    workflow_path = ROOT / ".github" / "workflows" / "security.yml"
    assert workflow_path.exists()
    text = workflow_path.read_text(encoding="utf-8")
    assert "pull_request:" in text
    assert "schedule:" in text
    for scanner in ("pip-audit", "npm audit", "gitleaks", "bandit", "trivy"):
        assert scanner in text
    assert "pre-commit run --all-files" in text
    assert "name: Repo Hygiene" in text
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "pre-commit run --all-files" in ci
    for action in ("actions/checkout@", "actions/setup-python@", "astral-sh/setup-uv@"):
        lines = [line for line in text.splitlines() if action in line]
        assert lines
        for line in lines:
            ref = line.split("@")[1].split()[0]
            assert len(ref) == 40 and all(c in "0123456789abcdef" for c in ref)


def test_pre_commit_blocks_large_files_and_secrets() -> None:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks = {hook["id"]: hook for repo in config["repos"] for hook in repo.get("hooks", [])}
    assert "check-added-large-files" in hooks
    assert "--maxkb=1000" in hooks["check-added-large-files"].get("args", [])
    assert "detect-private-key" in hooks
    assert "gitleaks" in hooks
    gitleaks_config = (ROOT / ".gitleaks.toml").read_text(encoding="utf-8")
    assert "useDefault = true" in gitleaks_config


def test_readme_has_single_setup_run_test_deploy_flow() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "## Setup, run, test and deploy (single flow)" in readme
    for section in ("### 1. Setup and run locally", "### 2. Serve the API", "### 3. Deploy"):
        assert section in readme
    assert "make setup" in readme and "make pipeline" in readme and "make test" in readme
    assert "npm test" in readme and "npm run build" in readme
    assert "docker compose up -d --build" in readme
    assert "kubectl apply -k deploy/k8s" in readme
    assert "docs/operations_runbook.md" in readme
    assert "docs/release_process.md" in readme


def test_dependabot_policy_reviews_security_updates() -> None:
    config = (ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8")
    assert config.count("security-updates") >= 3
    policy = (ROOT / "docs" / "branch_protection.md").read_text(encoding="utf-8")
    assert "Security updates are grouped separately" in policy
    assert "manual" in policy.lower()
    workflow = (ROOT / ".github" / "workflows" / "dependabot-auto-merge.yml").read_text(
        encoding="utf-8"
    )
    assert "pull_request:" in workflow
    assert "pull_request_target" not in workflow
    assert "dependabot_auto_merge.py" in workflow


def test_dependabot_auto_merge_policy_fallback() -> None:
    from scripts.dependabot_auto_merge import apply_decision

    class Result:
        def __init__(self, returncode: int) -> None:
            self.returncode = returncode

    pr = {
        "author": {"login": "dependabot[bot]"},
        "labels": [{"name": "dependencies"}],
        "title": "Bump foo from 1.2.3 to 1.2.4",
        "body": "",
        "url": "https://github.com/example/repo/pull/1",
    }
    blocked = apply_decision(
        pr,
        run=lambda *args, **kwargs: Result(1),
    )
    assert blocked["approved"] is False
    assert blocked["fallback"] == "manual_approval_required"
    major = dict(pr, title="Bump foo from 2.0.0 to 3.0.0")
    skipped = apply_decision(
        major,
        run=lambda *args, **kwargs: Result(0),
    )
    assert skipped["decision"]["allowed"] is False
    assert skipped["approved"] is False


def test_security_workflow_audits_on_supported_python() -> None:
    security = (ROOT / ".github" / "workflows" / "security.yml").read_text(encoding="utf-8")
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for text in (security, ci):
        assert "uvx --python 3.12 pip-audit" in text
        assert "--ignore-vuln CVE-2026-92786" in text
        assert "--ignore-vuln CVE-2026-137940" in text
        assert "gitleaks:v8.30.1" in text
        assert "gitleaks:v8.28" not in text
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "setuptools>=78.1.1" in dockerfile
    assert "site-packages/pip" in dockerfile


def test_pre_commit_gitleaks_revision_exists_in_workflow() -> None:
    config = yaml.safe_load((ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    gitleaks_repo = [repo for repo in config["repos"] if "gitleaks" in repo["repo"]][0]
    assert gitleaks_repo["rev"] == "v8.30.1"


def test_dependabot_auto_merge_script_runs_as_file(tmp_path) -> None:
    import json
    import subprocess
    import sys

    payload = {
        "author": {"login": "dependabot[bot]"},
        "labels": [{"name": "dependencies"}],
        "title": "Bump foo from 2.0.0 to 3.0.0",
        "body": "",
        "url": "https://github.com/example/repo/pull/1",
    }
    pr_path = tmp_path / "pr.json"
    pr_path.write_text(json.dumps(payload), encoding="utf-8")
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "dependabot_auto_merge.py"),
            "--pr-json",
            str(pr_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert '"allowed": false' in proc.stdout
