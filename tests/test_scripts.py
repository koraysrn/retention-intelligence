"""Unit tests for the scripts/ layer (separate coverage target)."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
from pathlib import Path

import pandas as pd
import pytest
from scripts import (
    audit_versions,
    build_features,
    download_data,
    generate_fixture,
    run_pipeline,
    train_ensemble,
)

ROOT = Path(__file__).resolve().parents[1]


def test_audit_versions_fetch_json_and_main(monkeypatch, capsys) -> None:
    payload = {"info": {"version": "1.2.3", "requires_python": ">=3.12"}}

    class FakeResponse(io.StringIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(req, timeout=30):
        assert timeout == 30
        return FakeResponse(json.dumps(payload))

    monkeypatch.setattr(audit_versions.urllib.request, "urlopen", fake_urlopen)
    assert audit_versions.fetch_json("https://example.test") == payload
    audit_versions.audit_pypi()
    audit_versions.audit_github()
    audit_versions.audit_docker()
    audit_versions.main()
    output = capsys.readouterr().out
    assert "PYPI" in output


def test_coverage_gates_are_configured() -> None:
    import tomllib

    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["tool"]["coverage"]["report"]["fail_under"] >= 70
    assert pyproject["tool"]["coverage"]["run"]["source"] == ["src"]
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "--cov=scripts" in makefile
    assert "--cov-fail-under=" in makefile
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "--cov=scripts" in workflow
    assert "--cov-fail-under=" in workflow


def test_global_state_has_reset_hooks() -> None:
    from src.serving import dashboard, inference, middleware, observability, profiles

    for module in (profiles, dashboard, inference):
        assert hasattr(module, "reset_caches") or hasattr(module, "reset_dashboard_caches")
    assert hasattr(middleware, "reset_rate_limiter")
    assert hasattr(observability, "reset_metrics")
    conftest = (ROOT / "tests" / "conftest.py").read_text(encoding="utf-8")
    assert "_reset_global_state" in conftest
    assert "reset_rate_limiter" in conftest
    assert "_IDEMPOTENCY_STORE" not in conftest


def test_download_data_sha256(tmp_path) -> None:
    path = tmp_path / "blob.bin"
    content = b"retention-intelligence"
    path.write_bytes(content)
    assert download_data._sha256(path) == hashlib.sha256(content).hexdigest()


def test_download_data_requires_https_and_verifies_checksum(monkeypatch, tmp_path) -> None:
    import io

    with pytest.raises(ValueError, match="https"):
        download_data.validate_https_url("http://example.com/data.csv")
    with pytest.raises(ValueError):
        download_data.validate_https_url("https://user:pass@example.com/data.csv")
    assert download_data.safe_filename("ecommerce_data.csv") == "ecommerce_data.csv"
    with pytest.raises(ValueError):
        download_data.safe_filename("../evil.csv")
    with pytest.raises(ValueError):
        download_data.safe_filename("/etc/passwd")

    payload = b"a,b\n1,2\n"
    digest = hashlib.sha256(payload).hexdigest()

    class FakeResponse:
        headers = {"Content-Length": str(len(payload))}

        def __init__(self, data: bytes) -> None:
            self._stream = io.BytesIO(data)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def geturl(self) -> str:
            return "https://example.com/ecommerce_data.csv"

        def read(self, n: int = -1) -> bytes:
            return self._stream.read(n)

    monkeypatch.setattr(
        download_data.urllib.request, "urlopen", lambda request, timeout=30: FakeResponse(payload)
    )
    target = tmp_path / "ecommerce_data.csv"
    assert (
        download_data.download_file(
            "https://example.com/ecommerce_data.csv", target, digest, max_bytes=1024
        )
        == digest
    )
    assert target.read_bytes() == payload

    with pytest.raises(ValueError, match="Checksum mismatch"):
        download_data.download_file(
            "https://example.com/ecommerce_data.csv", target, "0" * 64, max_bytes=1024
        )
    with pytest.raises(ValueError, match="size limit"):
        download_data.download_file(
            "https://example.com/ecommerce_data.csv", target, digest, max_bytes=2
        )


def test_generate_fixture_helpers() -> None:
    assert generate_fixture._age_group(22) == "18-24"
    assert generate_fixture._age_group(60) == "55+"
    assert generate_fixture._clv_tier(1, 10.0) == "low"
    assert generate_fixture._clv_tier(10, 5000.0) == "vip"
    customers = generate_fixture.generate(rows=20, seed=7)
    assert len(customers) == 20
    assert {"customer_id", "name", "email", "marketing_opt_in"}.issubset(customers.columns)


def test_run_pipeline_run_step(monkeypatch) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd, check=False, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

    monkeypatch.setattr(run_pipeline.subprocess, "run", fake_run)
    assert run_pipeline.run_step("demo", ["echo", "hi"]) is True
    assert calls == [["echo", "hi"]]

    def failing_run(cmd, check=False, **kwargs):
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="boom")

    monkeypatch.setattr(run_pipeline.subprocess, "run", failing_run)
    assert run_pipeline.run_step("demo", ["false"]) is False


def test_build_features_default_orders_path() -> None:
    result = build_features._default_orders_path()
    assert result is None or isinstance(result, Path)


def test_train_ensemble_helpers(tmp_path) -> None:
    assert train_ensemble._is_imbalanced(pd.Series([0] * 95 + [1] * 5)) is True
    assert train_ensemble._is_imbalanced(pd.Series([0] * 50 + [1] * 50)) is False
    assert train_ensemble._clean_feature_name("num__age") == "age"
    assert train_ensemble._clean_feature_name("cat__country") == "country"
    assert train_ensemble._clean_feature_name("age") == "age"

    data_path = tmp_path / "data.bin"
    data_path.write_bytes(b"abc")
    assert train_ensemble._data_hash(data_path) == hashlib.sha256(b"abc").hexdigest()

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "metrics.json").write_text("{}", encoding="utf-8")
    version_dir = train_ensemble._promote(out_dir, "v-test", ["metrics.json"])
    assert version_dir.exists()
    assert (out_dir / "current").is_symlink()
    assert train_ensemble._git_sha()


def test_customer_models_pipeline_is_wired_into_make_and_ci() -> None:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    assert "customer-models:" in makefile
    pipeline_section = makefile.split("pipeline:", 1)[1].split("\n\n", 1)[0]
    assert "scripts.train_customer_models" in pipeline_section
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "scripts.train_customer_models" in workflow
    script = (ROOT / "scripts" / "train_customer_models.py").read_text(encoding="utf-8")
    assert "sign_model_artifact" in script


def test_train_customer_models_math_helpers() -> None:
    import numpy as np
    from scripts import train_customer_models as tcm

    params = np.asarray([1.0, 1.0, 1.0, 1.0])
    x = np.asarray([1.0, 2.0, 3.0])
    tx = np.asarray([0.5, 1.0, 2.0])
    t = np.asarray([2.0, 2.0, 2.0])
    assert np.isfinite(tcm.bg_nbd_loglike(params, x, tx, t))
    expected = tcm.bg_nbd_expected_transactions(params, 12.0, x, tx, t)
    assert expected.shape == (3,)
    assert (expected >= 0).all()
    assert np.isfinite(tcm.gamma_gamma_loglike(np.asarray([1.0, 1.0, 1.0]), x, x * 10))
    assert (tcm.gamma_gamma_expected_monetary(np.asarray([1.0, 1.0, 1.0]), x, x * 10) > 0).all()


def test_shap_fallback_uses_real_holdout_labels(monkeypatch) -> None:
    import sys

    import numpy as np
    import pandas as pd
    import sklearn.inspection

    captured: dict[str, object] = {}

    class FakeImportance:
        importances_mean = np.asarray([0.1, 0.2])

    def fake_permutation(estimator, x_t, y, n_repeats, random_state):
        captured["y"] = np.asarray(y)
        return FakeImportance()

    monkeypatch.setitem(sys.modules, "shap", None)
    monkeypatch.setattr(sklearn.inspection, "permutation_importance", fake_permutation)

    class FakePre:
        def transform(self, frame):
            return np.zeros((len(frame), 2))

        def get_feature_names_out(self):
            return ["num__a", "cat__b"]

    pipeline = type(
        "Pipe",
        (),
        {"named_steps": {"pre": FakePre(), "clf": object()}},
    )()
    x = pd.DataFrame({"a": [1, 2, 3]}, index=[10, 11, 12])
    y = pd.Series([0, 1, 0], index=[10, 11, 12])
    importance, explanations, method = train_ensemble._compute_shap_details(
        pipeline, x, pd.Series(["C1", "C2", "C3"]), y_eval=y
    )
    assert method == "permutation"
    assert explanations == {}
    assert list(importance["feature"]) == ["b", "a"]
    assert captured["y"].tolist() == [0, 1, 0]

    _, _, no_label_method = train_ensemble._compute_shap_details(
        pipeline, x, pd.Series(["C1", "C2", "C3"]), y_eval=None
    )
    assert no_label_method == "unavailable"


def test_audit_versions_error_paths(monkeypatch) -> None:
    def broken_urlopen(req, timeout=30):
        raise RuntimeError("network down")

    monkeypatch.setattr(audit_versions.urllib.request, "urlopen", broken_urlopen)
    # Error paths print the error and continue instead of raising.
    audit_versions.audit_pypi()
    audit_versions.audit_github()
    audit_versions.audit_docker()
