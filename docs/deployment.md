# Secure Deployment Notes

## Local development

`docker-compose.yml` is for local development only. It expects secrets from the
shell or an external env file:

```bash
export POSTGRES_PASSWORD=... MINIO_ROOT_USER=... MINIO_ROOT_PASSWORD=...
export API_KEY=... API_READ_KEY=... SESSION_SECRET=... ARTIFACT_SIGNING_KEY=...
docker compose up -d
```

Ports bind to `127.0.0.1` only. The API container runs as uid/gid `10001` with a
read-only root filesystem, dropped capabilities, a tmpfs for `/tmp`, and CPU and
memory limits.

## Production

Production uses Kubernetes manifests under `deploy/k8s/` (or an equivalent
GitOps pipeline), not `docker compose`.

1. Create `retention-intelligence-secrets` with `API_KEY`, `API_READ_KEY`,
   `API_KEY_HASHES`, `SESSION_SECRET`, `ARTIFACT_SIGNING_KEY` and
   `CORS_ALLOWED_ORIGINS` as needed.
2. Mount signed model artifacts and processed data through a read-only volume
   or init container instead of the emptyDir placeholders in the sample.
3. Run behind an ingress that terminates TLS and preserves `/health/live` and
   `/health/ready` probes.
4. Keep the pod security context: `runAsNonRoot`, `readOnlyRootFilesystem`,
   `allowPrivilegeEscalation: false`, seccomp `RuntimeDefault`, all
   capabilities dropped, and CPU/memory limits.
