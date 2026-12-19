# Disaster Recovery Plan

## Objectives and assumptions

| Area | Target RTO | Target RPO | Notes |
|---|---|---|---|
| Serving API | 30 minutes | 0 for stateless API; artifacts from backup | Redeploy image from last good tag |
| Model artifacts | 30 minutes | Last promoted version or scheduled backup | Checksum and signature verified before loading |
| Processed data / warehouse | 2 hours | Rebuild from raw data + dbt | Raw CSV/orders are source of truth |
| Audit and idempotency state | 1 hour | Daily backup; accept small window | Restore from backup archive |

## Recovery scenarios

### A. Corrupted or invalid model artifact

1. `/health/ready` reports `model_artifact` or `artifact_signature` false.
2. Run `python -m scripts.check_drift --rollback-previous`.
3. If no previous version exists, restore the latest verified backup:
   ```bash
   python -m scripts.backup_artifacts --verify artifacts/backups/<archive>.tar.gz
   python -m scripts.backup_artifacts --restore artifacts/backups/<archive>.tar.gz --dest /tmp/retention-restore
   ```
4. Copy the restored `model_ecommerce_ensemble` into place with its `.sha256`
   and `.sig` sidecars, then re-run `readlink artifacts/model_ecommerce_ensemble/current`
   and `curl -fsS http://127.0.0.1:8010/health/ready`.
5. If integrity still fails, retrain with `make pipeline` and promote only after
   the validation gate passes.

### B. Data loss or corrupted warehouse

1. Restore raw inputs from backup or `python -m scripts.download_data` with
   `DATA_URL` and `DATA_SHA256`.
2. Rebuild: `python -m scripts.ingest && dbt build --project-dir dbt --profiles-dir dbt`.
3. Rebuild features and models: `make pipeline`.
4. Verify parity and readiness tests: `pytest tests/test_feature_parity.py tests/test_mart_integration.py`.

### C. Lost configuration or secrets

1. Restore `.env` from the secret manager, not from a repository backup.
2. Rotate `API_KEY_HASHES`, `SESSION_SECRET` and `ARTIFACT_SIGNING_KEY` if exposure is suspected.
3. Re-sign artifacts if the signing key changed (`src/serving/artifacts.py` sidecars).
4. Restart API pods and verify `/health/ready`.

### D. Full region / host loss

1. Provision a new host from the pinned image tag and `deploy/k8s` manifests.
2. Restore the latest verified backup of artifacts and processed data.
3. Point DNS/load balancer to the new deployment only after readiness is green.
4. Run smoke tests: `/health`, `/api/session`, `/api/summary`, `/api/chat` with a read key.

## Backup schedule and drills

- Daily automated backup at 02:00 UTC via `python -m scripts.backup_artifacts --backup`.
- Monthly restore drill into an isolated directory with checksum verification;
  record restored file counts and exercise the model rollback command.
- Retain daily backups for 30 days, weekly for 12 weeks, and privacy-deletion
  exceptions only as required by legal retention policy.
