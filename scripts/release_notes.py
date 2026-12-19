"""Generate release notes from Conventional Commits and optional PR metadata."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path

COMMIT_RE = re.compile(r"^(?P<type>[a-z]+)(?:\((?P<scope>[^)]+)\))?!?:\s*(?P<subject>.+)$")
REF_RE = re.compile(r"#(\d+)")
GROUP_ORDER = [
    ("Security", "security"),
    ("Added", "feat"),
    ("Fixed", "fix"),
    ("Performance", "perf"),
    ("Changed", "refactor"),
    ("Documentation", "docs"),
    ("Tests", "test"),
    ("Build & CI", "build"),
    ("Other", "chore"),
]


def parse_commit(subject: str, body: str = "", sha: str = "") -> dict:
    """Parse one Conventional Commit into a release-note structure."""
    match = COMMIT_RE.match(subject.strip())
    if match:
        commit_type = match.group("type").lower()
        if commit_type in {"ci"}:
            commit_type = "build"
        text = match.group("subject").strip()
        scope = match.group("scope") or ""
    else:
        commit_type = "chore"
        text = subject.strip()
        scope = ""
    refs = sorted(set(REF_RE.findall(f"{subject} {body}")))
    return {
        "sha": sha[:7],
        "type": commit_type,
        "scope": scope,
        "subject": text,
        "refs": refs,
    }


def collect_git_commits(from_ref: str | None, to_ref: str = "HEAD") -> list[dict]:
    """Read commits from git between two refs."""
    revision = f"{from_ref}..{to_ref}" if from_ref else to_ref
    output = subprocess.run(
        ["git", "log", revision, "--format=%h%x1f%s%x1f%b%x1e"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    commits: list[dict] = []
    for raw in output.split("\x1e"):
        raw = raw.strip("\n")
        if not raw:
            continue
        parts = raw.split("\x1f")
        if len(parts) < 2:
            continue
        sha, subject = parts[0], parts[1]
        body = parts[2] if len(parts) > 2 else ""
        commits.append(parse_commit(subject, body, sha))
    return commits


def generate_release_notes(
    commits: list[dict],
    version: str,
    date: str | None = None,
    pull_requests: list[dict] | None = None,
) -> str:
    """Render grouped Markdown release notes from commits and PRs."""
    released = date or datetime.now(UTC).date().isoformat()
    title = version if version.startswith("v") else f"v{version}"
    lines = [f"# Release {title}", "", f"Released: {released}", ""]
    grouped: dict[str, list[dict]] = {}
    for commit in commits:
        grouped.setdefault(commit["type"], []).append(commit)
    for heading, commit_type in GROUP_ORDER:
        items = grouped.get(commit_type)
        if not items:
            continue
        lines.append(f"## {heading}")
        lines.append("")
        for item in items:
            scope = f"**{item['scope']}**: " if item.get("scope") else ""
            refs = " ".join(f"(#{ref})" for ref in item.get("refs", []))
            suffix = f" {refs}" if refs else ""
            sha = f" ({item['sha']})" if item.get("sha") else ""
            lines.append(f"- {scope}{item['subject']}{suffix}{sha}")
        lines.append("")
    if pull_requests:
        lines.append("## Pull requests")
        lines.append("")
        for pr in pull_requests:
            number = pr.get("number")
            name = pr.get("title", "")
            lines.append(f"- #{number}: {name}" if number else f"- {name}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: list[str] | None = None) -> str:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-tag", default=None)
    parser.add_argument("--to-ref", default="HEAD")
    parser.add_argument("--version", required=True)
    parser.add_argument("--date", default=None)
    parser.add_argument("--pr-json", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    commits = collect_git_commits(args.from_tag, args.to_ref)
    prs: list[dict] | None = None
    if args.pr_json and args.pr_json.exists():
        parsed = json.loads(args.pr_json.read_text(encoding="utf-8"))
        if isinstance(parsed, list):
            prs = [item for item in parsed if isinstance(item, dict)]
    notes = generate_release_notes(commits, args.version, args.date, prs)
    if args.out:
        args.out.write_text(notes, encoding="utf-8")
    return notes


if __name__ == "__main__":
    print(main())
