# Operations Runbook

This runbook covers day-to-day operation, rollback, backup, privacy requests
and incident response for the prototype and its deployment manifests.

## 1. Start, stop and health checks

### Local / staging (docker compose)

```bash
docker compose up -d --build
docker compose ps
curl -fsS http://127.0.0.1:8010/health/live
curl -fsS http://127.0.0.1:8010/health/ready
docker compose logs -f api
# Stop without deleting volumes
docker compose stop
# Stop and remove containers (data volumes are kept)
docker compose down
```

### Kubernetes (production manifest)

```bash
kubectl apply -k deploy/k8s
kubectl -n retention rollout status deployment/retention-intelligence-api
kubectl -n retention port-forward svc/retention-intelligence-api 8010:8010
curl -fsS http://127.0.0.1:8010/health/ready
# Stop traffic / scale to zero
kubectl -n retention scale deployment/retention-intelligence-api --replicas=0
# Restore desired replicas
kubectl -n retention scale deployment/retention-intelligence-api --replicas=2
```

Readiness check returns 503 when raw data, scores, serving config, model
artifact or signature is missing; inspect `checks` in the response before
restarting.

### Service rollback

1. Application/image rollback:
   ```bash
   kubectl -n retention rollout undo deployment/retention-intelligence-api
   kubectl -n retention rollout status deployment/retention-intelligence-api
   ```
2. Confirm `/health/ready` is 200 and `/metrics` shows expected traffic.
3. Record the rollback reason and time in the incident ticket.

## 2. Model rollback procedure

Promotions are recorded in
`artifacts/model_ecommerce_ensemble/promotion_history.jsonl`.

```bash
# Inspect current and previous version
readlink artifacts/model_ecommerce_ensemble/current
tail -5 artifacts/model_ecommerce_ensemble/promotion_history.jsonl
# Switch current symlink atomically back to the previous promoted version
python -m scripts.check_drift --rollback-previous
# Verify the serving contract and readiness
python -m src.serving.batch_score --help
curl -fsS http://127.0.0.1:8010/health/ready
```

If the artifact checksum or signature is invalid, restore the last verified
backup (section 3) and run the rollback command again. Never copy an unsigned
joblib file over `current`.

## 3. Artifact and data backup procedure

```bash
# Create backup with checksum manifest and metadata
python -m scripts.backup_artifacts --backup
# Verify archive integrity before restore
python -m scripts.backup_artifacts --verify artifacts/backups/retention-backup-<timestamp>.tar.gz
# Restore into an isolated directory first, then promote verified artifacts
python -m scripts.backup_artifacts --restore artifacts/backups/retention-backup-<timestamp>.tar.gz --dest /tmp/retention-restore
```

Backups include `artifacts/model_ecommerce_ensemble`, `action_audit.jsonl`,
`idempotency.sqlite3`, `data/processed` and `data/raw`. Store archives off-host
with encryption at rest and a retention window agreed with compliance.
Model promotion remains atomic and checksum-verified via `src/monitoring/retrain.py`.

## 4. KVKK/GDPR access and deletion procedures

Data subject requests are handled by the DPO within legal deadlines:

1. Verify identity and record the request in the DPO register.
2. Export the data held for the customer:
   ```bash
   python -m scripts.dsar --customer-id <id> --access --out access-<id>.json
   ```
3. Erasure dry-run first, then apply:
   ```bash
   python -m scripts.dsar --customer-id <id> --erase
   python -m scripts.dsar --customer-id <id> --erase --apply
   ```
4. Confirm removed row counts, note that audit records keep pseudonymous
   customer IDs, and remove any backups per the retention policy.
5. Audit records include `dsar_audit.jsonl` entries with no raw PII.

See also `docs/privacy_policy.md`.

## 5. Incident response and alert triage

Signals and thresholds live in `configs/alerts.yaml`; detailed triage is in
`docs/incident_response.md`.

1. Acknowledge the alert and assign a severity (SEV1 data exposure or
   production outage, SEV2 degraded API/action issue, SEV3 drift or warning).
2. Triage using `/health/ready`, `/metrics`, structured JSON logs filtered by
   `request_id` and `action_audit.jsonl`.
3. Mitigate: scale up, disable actions (`confirm` remains false), rollback the
   model or revert the deployment, rotate API/session keys if compromised.
4. Communicate status to stakeholders and open a postmortem within 48 hours.
