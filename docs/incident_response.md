# Incident Response and Alert Triage Runbook

Alerts are defined in `configs/alerts.yaml`; thresholds and Prometheus metric
names are exposed at `/metrics`.

## Severity levels

| Severity | Examples | Response |
|---|---|---|
| SEV1 | PII exposure, credential leak, full API outage | Page on-call, incident commander, privacy/DPO notification |
| SEV2 | Elevated 5xx rate, action send budget breach, readiness failure | Page on-call during business hours, 30 min response |
| SEV3 | Drift warning, stale data warning, single dependency alert | Ticket and next business day response |

## Alert triage matrix

| Alert id | First checks | Immediate mitigation |
|---|---|---|
| `api_error_rate_high` | `/metrics` error counter, JSON logs by `request_id`, `/health/ready` | Rollback deployment, scale pods, inspect dependency health |
| `model_score_distribution_drift` | `artifacts/model_ecommerce_ensemble/metrics.json`, `python -m scripts.check_drift --reference ... --current ... --dry-run` | Run retraining gate; rollback model if candidate fails gate |
| `action_send_rate_or_budget` | `artifacts/action_audit.jsonl` recent records, budget settings, `channel_results` | Ensure `confirm=false` for chat, revoke compromised key, rollback model if needed |
| `data_freshness_stale` | `data/processed` timestamps, `/health/ready` `raw_data`/`scores` checks | Re-run `make pipeline`, restore backup, check scheduler |
| `batch_job_failed` | CI/workflow and batch logs, `scores.parquet` timestamp | Re-run batch scoring, rollback to last good scores |

## Response steps

1. **Detect and acknowledge**: capture alert id, timestamp, request ids and affected endpoints.
2. **Contain**: for suspected data exposure, revoke API keys and session cookies,
   disable outbound action sends, preserve logs and audit files.
3. **Diagnose**: use `/health/ready`, `/metrics`, `docs/monitoring_plan.md` and
   model version/serving config state.
4. **Recover**: apply rollback steps from `docs/operations_runbook.md` or DR plan
   in `docs/disaster_recovery.md`.
5. **Notify**: SEV1 privacy incidents go to DPO/legal within policy deadlines;
   status updates every 30 minutes until resolved.
6. **Postmortem**: blameless report within 48 hours with timeline, root cause,
   impact, remediation actions and test additions.

## Privacy incident addendum

If raw PII appears in logs, prompts, or audit records: stop the affected
pipeline, delete/redact the file according to retention policy, verify masking
with `python -m pytest tests/test_privacy.py`, rotate provider/API credentials,
and document the KVKK/GDPR notification decision with the DPO.
