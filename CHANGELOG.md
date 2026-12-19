# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-19

### Added

- Frontend session cookie authentication, typed API errors and explicit dashboard error states.
- Action audit fields for blocked consent, invalid channels, budget caps and per-channel delivery results.
- Serving observability: structured JSON logs, Prometheus metrics and `/health`, `/health/live`, `/health/ready` probes.
- Durable SQLite idempotency store with TTL, file-locked audit log and multi-worker tests.
- Drift monitoring CLI, Kubernetes CronJob, retraining timeout, atomic checksum-verified promotion and rollback history.
- LLM provider timeouts, retries, circuit breaker and explicit mock-fallback metadata.
- Expanded PII masking, minimized LLM context and privacy policy documentation.
- TTL caches for profiles, scores, model outputs and dashboard aggregates.
- Streaming consent enforcement, idempotency, bounded event bus backpressure and configurable discount.
- RAG vector store abstraction, citation verification, evaluation sets and structured LLM output validation.
- Release tooling: semantic versioning script, changelog, tag-driven GitHub Release workflow and branch protection policy.
- Operational runbook and disaster recovery procedures.

### Changed

- Split serving API into auth, profiles, dashboard, inference and chat modules.
- Split frontend App into components, theme, hooks and Vitest tests.
- A/B decision rule uses Holm-adjusted p-values, sequential boundaries and guardrail multiplicity.
- SHAP importance and per-customer explanations compute in a single pass with real holdout labels.
- Action bounds read configurable limits for discount, validity and recipients.
- `walk_forward_cv` renamed to `stratified_cv` with documented script ownership.

### Fixed

- Coupon sends fail closed when marketing consent data is missing or unreadable.
- LLM tool arguments cannot override server `confirm` or `idempotency_key`.
- Chat replies pass output guardrails before returning to the user.
- SQL table identifiers and file paths are validated or parameterized; dataset downloads require HTTPS, size caps and SHA-256.
- README, architecture and ADR documentation aligned with implementation status labels.

### Security

- Hardened API auth with hashed rotation keys, signed session cookies, rate limiting and security headers.
- Added dependency, secret, SAST and container scanning workflows plus repository hygiene checks.

### Tests

- Expanded security, consent, guardrail, caching, drift, streaming, privacy, release and frontend Vitest coverage.
- Added coverage gates: 70% floor for `src/`, separate coverage target for `scripts/`, and global state reset fixtures.

[Unreleased]: https://github.com/koraysrn/retention-intelligence/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/koraysrn/retention-intelligence/releases/tag/v0.2.0
