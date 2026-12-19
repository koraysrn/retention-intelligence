"""Apply the GitHub branch protection policy for ``main`` from JSON config."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "branch_protection.json"


def validate_policy(policy: dict) -> dict:
    """Validate that protections meet the repository quality policy."""
    if policy.get("branch") != "main":
        raise ValueError("Branch protection must target main")
    checks = policy.get("required_status_checks") or {}
    contexts = checks.get("contexts") or []
    required = {
        "Lint & Typecheck",
        "Tests (3.12)",
        "Tests (3.15)",
        "dbt",
        "Frontend Build",
        "Frontend Tests",
        "Security Scans",
    }
    missing = sorted(required - set(contexts))
    if missing:
        raise ValueError(f"Missing required status checks: {missing}")
    reviews = policy.get("required_pull_request_reviews") or {}
    if int(reviews.get("required_approving_review_count", 0)) < 1:
        raise ValueError("At least one approving review is required")
    if policy.get("allow_force_pushes") is not False:
        raise ValueError("Force pushes must be disabled")
    if policy.get("allow_deletions") is not False:
        raise ValueError("Branch deletions must be disabled")
    if policy.get("enforce_admins") is not True:
        raise ValueError("Protection must also apply to administrators")
    return policy


def build_payload(policy: dict) -> dict:
    validate_policy(policy)
    return {key: value for key, value in policy.items() if key != "branch"}


def _repo_from_git() -> str:
    url = subprocess.run(
        ["git", "remote", "get-url", "origin"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if url.startswith("git@github.com:"):
        path = url.split("git@github.com:", 1)[1]
    else:
        path = url.split("github.com/", 1)[-1]
    return path.removesuffix(".git").strip("/")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--repo", default=None)
    parser.add_argument("--apply", action="store_true", help="Call gh api to apply the policy")
    args = parser.parse_args(argv)
    policy = validate_policy(json.loads(args.config.read_text(encoding="utf-8")))
    payload = build_payload(policy)
    branch = policy["branch"]
    repo = args.repo or _repo_from_git()
    rendered = json.dumps(payload, indent=2)
    if not args.apply:
        print(f"Dry run for {repo}@{branch}:\n{rendered}")
        return 0
    subprocess.run(
        [
            "gh",
            "api",
            "-X",
            "PUT",
            f"repos/{repo}/branches/{branch}/protection",
            "--input",
            "-",
        ],
        input=rendered,
        text=True,
        check=True,
    )
    print(f"Applied branch protection to {repo}@{branch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
