# Monitoring and Alerting Plan

The serving API exposes liveness at `GET /health`, readiness (model artifact,
serving config and data checks) at `GET /health/ready`, and Prometheus-format
counters at `GET /metrics`. Structured JSON access logs include `request_id`,
`correlation_id`, `path`, `status_code` and `duration_ms`.

This plan covers the minimum operational alarms. Alert definitions live in
[`configs/alerts.yaml`](../configs/alerts.yaml).

## 1. API error rate

- **Signal:** `api_requests_total{status=...}`, `api_server_errors_total`,
  `api_request_duration_seconds` and the structured access log.
- **Alert:** 5xx ratio above 2 percent over 5 minutes, or readiness failing for
  2 consecutive probes.
- **Response:** inspect recent `response` log events by `request_id`, verify
  `/health/ready`, roll back the last model version or restart the worker.

## 2. Model score and drift

- **Signal:** daily `scores.parquet` churn probability distribution compared
  with the training reference; PSI via `src/monitoring/drift.py`.
- **Alert:** PSI above 0.2 or mean score shift above 0.10 versus the previous
  day, plus risk tier share moving by more than 10 percentage points.
- **Response:** check data freshness first, then run the drift report and use
  the retrain validation gate in `src/monitoring/retrain.py`.

## 3. Action sends and budget

- **Signal:** `artifacts/action_audit.jsonl` records include `sent`,
  `budget_limit`, `discount_pct`, `consent_source` and `idempotency_key`.
- **Alert:** daily sent volume above 2x the trailing baseline, hourly coupon
  spend above 80 percent of `ACTION_BUDGET_LIMIT`, or any audit record with
  `blocked_reason` other than expected policy refusals.
- **Response:** pause coupon automation, verify consent source and idempotency
  store health, and confirm no duplicate sends occurred.

## 4. Data freshness

- **Signal:** modification times and row counts for `customer_features.parquet`,
  `scores.parquet` and `serving_config.json`; feature metadata `as_of_date`.
- **Alert:** latest processed data older than 26 hours or row count dropping
  more than 20 percent versus the previous batch.
- **Response:** inspect the upstream ingest and dbt jobs, then rerun
  `make ingest && make features && make score`.

## 5. Batch job failure

- **Signal:** scheduler/job exit status for `scripts/download_data`,
  `scripts/ingest`, `dbt build`, `scripts.build_features`,
  `scripts.train_ensemble` and `src.serving.batch_score`.
- **Alert:** non-zero exit or a missing successful run inside the scheduled
  window.
- **Response:** rerun the failed step manually, check artifact signature
  verification, and confirm `current` still points at the last valid version.

## 6. Security signals

- **Signal:** `api_auth_failures_total`, rate limit 429 count and access log
  `event="auth_failure"` records.
- **Alert:** sustained authentication failures from one origin or spikes in
  rate-limited requests.
- **Response:** inspect key rotation metadata and origin logs, revoke a
  compromised key by removing its hash entry from `API_KEY_HASHES`.
