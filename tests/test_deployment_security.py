"""Docker and deployment hardening tests."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_runs_as_non_root() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER 10001:10001" in dockerfile
    assert "useradd" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "readOnlyRootFilesystem" not in dockerfile  # enforced by compose/k8s


def test_compose_has_no_hardcoded_secrets_and_hardens_api() -> None:
    text = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "rag_password" not in text
    assert "minioadmin" not in text
    compose = yaml.safe_load(text)
    services = compose["services"]
    for name in ("postgres", "minio", "mlflow"):
        ports = services[name].get("ports", [])
        assert ports and all(str(port).startswith("127.0.0.1:") for port in ports)
    api = services["api"]
    assert api["read_only"] is True
    assert api["user"] == "10001:10001"
    assert api.get("cap_drop") == ["ALL"]
    assert "no-new-privileges:true" in api["security_opt"]
    assert api["deploy"]["resources"]["limits"]["memory"]
    assert "/tmp" in api["tmpfs"]


def test_kubernetes_manifest_has_security_contexts_and_probes() -> None:
    docs = list(
        yaml.safe_load_all(
            (ROOT / "deploy" / "k8s" / "app-deployment.yaml").read_text(encoding="utf-8")
        )
    )
    kinds = {doc["kind"] for doc in docs}
    assert {"ServiceAccount", "Deployment", "Service", "NetworkPolicy"}.issubset(kinds)
    deployment = next(doc for doc in docs if doc["kind"] == "Deployment")
    pod_spec = deployment["spec"]["template"]["spec"]
    assert pod_spec["securityContext"]["runAsNonRoot"] is True
    container = pod_spec["containers"][0]
    security = container["securityContext"]
    assert security["readOnlyRootFilesystem"] is True
    assert security["allowPrivilegeEscalation"] is False
    assert security["capabilities"]["drop"] == ["ALL"]
    assert container["resources"]["limits"]["memory"]
    assert container["livenessProbe"]["httpGet"]["path"] == "/health/live"
    assert container["readinessProbe"]["httpGet"]["path"] == "/health/ready"
    assert container["envFrom"][0]["secretRef"]["name"] == "retention-intelligence-secrets"
    sa = next(doc for doc in docs if doc["kind"] == "ServiceAccount")
    assert sa["automountServiceAccountToken"] is False
