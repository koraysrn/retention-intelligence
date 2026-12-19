"""Dependabot PR policy evaluation helper used by the auto-merge workflow."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.dependabot_policy import auto_merge_decision

APPROVAL_BODY = "Safe dependency update policy: patch/minor only."


def evaluate_pr(pr: dict[str, Any]) -> dict[str, Any]:
    """Return the merge policy decision for a Dependabot pull request."""
    return auto_merge_decision(pr)


def apply_decision(
    pr: dict[str, Any],
    *,
    run: Any = subprocess.run,
) -> dict[str, Any]:
    """Attempt approval and auto-merge when the policy allows it.

    Read-only tokens (Dependabot PRs on ``pull_request`` events) cannot approve
    or merge; in that case report the fallback instead of failing the check.
    """
    decision = evaluate_pr(pr)
    result = {"decision": decision, "approved": False, "auto_merge_requested": False}
    if not decision["allowed"]:
        return result
    review = run(
        [
            "gh",
            "pr",
            "review",
            str(pr.get("url", "")),
            "--approve",
            "--body",
            APPROVAL_BODY,
        ],
        check=False,
    )
    if getattr(review, "returncode", 1) != 0:
        result["fallback"] = "manual_approval_required"
        return result
    result["approved"] = True
    merge = run(
        [
            "gh",
            "pr",
            "merge",
            "--auto",
            "--squash",
            "--delete-branch",
            str(pr.get("url", "")),
        ],
        check=False,
    )
    result["auto_merge_requested"] = getattr(merge, "returncode", 1) == 0
    if not result["auto_merge_requested"]:
        result["fallback"] = "manual_merge_required"
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Apply the Dependabot merge policy.")
    parser.add_argument("--pr-json", required=True)
    args = parser.parse_args(argv)
    with Path(args.pr_json).open(encoding="utf-8") as fh:
        pr = json.load(fh)
    result = apply_decision(pr)
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())
