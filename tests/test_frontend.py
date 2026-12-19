"""Frontend build presence test.

This is skipped only because `frontend/dist` is not built in headless test
runs. It is **not** a data-related skip.
"""

from __future__ import annotations

from pathlib import Path

import pytest

DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"


@pytest.mark.skipif(
    not DIST.exists(),
    reason="frontend/dist not built; this is not a data-related skip",
)
def test_frontend_dist_exists() -> None:
    assert (DIST / "index.html").exists()


def test_frontend_client_has_auth_timeout_retry_and_states() -> None:
    root = Path(__file__).resolve().parents[1] / "frontend"
    api_source = (root / "src" / "api.ts").read_text(encoding="utf-8")
    app_source = (root / "src" / "App.tsx").read_text(encoding="utf-8")
    vite_source = (root / "vite.config.ts").read_text(encoding="utf-8")
    assert 'credentials: "same-origin"' in api_source
    assert "AbortController" in api_source
    assert "MAX_GET_RETRIES" in api_source
    assert "buildHeaders" in api_source
    assert "dashboardLoading" in app_source
    assert "dashboardError" in app_source
    assert "authRequired" in app_source
    # Dev proxy injects the API key server-side and never exposes a VITE_ key.
    assert "X-API-Key" in vite_source
    assert "loadEnv" in vite_source
    assert "VITE_API_KEY" not in vite_source
    assert "localStorage" not in api_source
    for module in (
        "components/ui.tsx",
        "components/CustomerPanel.tsx",
        "components/ChatPanel.tsx",
        "components/InsightList.tsx",
        "hooks/useDashboardData.ts",
        "hooks/useCustomerProfile.ts",
        "hooks/useChat.ts",
        "theme.ts",
    ):
        assert (root / "src" / module).exists(), module
    assert "useDashboardData" in app_source
    assert "ChatPanel" in app_source
    assert "CustomerPanel" in app_source
    assert "InsightList" in app_source
    assert "KpiCard" in app_source
    assert (root / "vitest.config.ts").exists()
    assert (root / "src" / "__tests__" / "api.test.ts").exists()
    assert (root / "src" / "__tests__" / "App.test.tsx").exists()
    package_json = (root / "package.json").read_text(encoding="utf-8")
    assert '"test": "vitest run"' in package_json
