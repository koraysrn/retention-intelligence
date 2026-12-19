# Branch Protection and Dependabot Policy

## Branch protection for `main`

The single source of truth is [`configs/branch_protection.json`](../configs/branch_protection.json).
Apply it with an authenticated GitHub CLI session:

```bash
python -m scripts.apply_branch_protection --repo koraysrn/retention-intelligence --apply
```

Policy summary:

- Direct pushes to `main` are blocked. Every change lands through a pull request.
- Force pushes and branch deletions are disabled, for administrators too.
- At least one approving review is required; stale reviews are dismissed on new pushes.
- Required status checks: `Lint & Typecheck`, `Tests (3.12)`, `Tests (3.15)`, `dbt`,
  `Frontend Build`, `Frontend Tests`, `Security Scans`.
- Linear history and conversation resolution are required before merge.

## Dependabot policy

`.github/dependabot.yml` groups minor/patch updates per ecosystem and keeps the
open PR count bounded. Major version updates stay open for manual review.

`.github/workflows/dependabot-auto-merge.yml` reads each Dependabot PR and:

- confirms the author is `dependabot[bot]` and the PR carries a `dependencies` label;
- parses the version bump from the PR title/body with `scripts/dependabot_policy.py`;
- auto-approves and enables squash auto-merge only for patch and minor updates;
- requests manual review for major or unknown bumps.

Auto-merge still waits for all required checks and the branch protection gate.
Security updates are grouped separately in Dependabot and follow the same rules;
major security upgrades are handled manually and prioritised by severity.
