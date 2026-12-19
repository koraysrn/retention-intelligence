# Documentation Review Process

Documentation is part of the quality gate. Every PR that changes code, model
behavior, configuration, security or deployment must update the matching docs
in the same PR.

## Status label standard

Every component, script, document and diagram node uses one of these labels:

| Label | Meaning |
|---|---|
| `implemented` | Runs in the default repository pipeline and is tested |
| `prototype` | Simplified in-repo implementation with documented limits |
| `planned` | Target design only; not wired into the repository |
| `out-of-scope` | Intentionally excluded and documented as such |

Status labels are mandatory in:

- `README.md` scope and capability tables
- `docs/architecture.md` component matrix and both architecture diagrams
- `docs/scripts_inventory.md` script ownership table
- `docs/agentic_ai_design.md` agent and RAG sections

## Diagram rule

Architecture diagrams are split into two separate Mermaid diagrams:

1. **Target architecture**: planned/prototype enterprise shape, explicitly labeled.
2. **Current implementation**: only what the repository actually runs, grouped by
   implemented, prototype and planned/out-of-scope.

A diagram must not mix target components into the current implementation without
a status label.

## README, ADR and doc reconciliation

Before requesting review, the author and reviewer check:

- Every claim in `README.md` matches `docs/architecture.md` status matrix and ADRs.
- ADR decisions are not contradicted by README or code. Known ADRs:
  ADR 0001 stratified holdout/CV, ADR 0002 three-model ensemble, ADR 0003 Platt
  calibration, ADR 0004 propensity risk instead of uplift.
- New or renamed scripts appear in `docs/scripts_inventory.md`.
- All Markdown links in `README.md` resolve to existing files.
- Run the automated check:
  ```bash
  python -m scripts.check_docs_consistency
  ```
- Any intentional contradiction or deferred doc update is listed as a residual in
  the PR body and tracked in the backlog.

## Reviews

- A documentation contradiction is a blocking review comment, not a nit.
- The reviewer checks the rendered Mermaid blocks for status tags.
- Release notes and `CHANGELOG.md` reference the docs touched by user-visible changes.
