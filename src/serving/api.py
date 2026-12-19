"""Online serving API routes (FastAPI).

Endpoint handlers only route requests; authentication lives in ``auth``,
profile data in ``profiles``, dashboard aggregates in ``dashboard``, inference
in ``inference`` and the agent loop in ``chat``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

from fastapi import Depends, FastAPI, Header, HTTPException, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.agents.llm import LLMClient  # noqa: F401 - re-exported for test patching
from src.config import settings
from src.serving.auth import (
    SESSION_COOKIE,
    SESSION_TTL_SECONDS,
    SessionResponse,
    _create_session_token,
    _role_for_key,
    hash_api_key,
    require_admin,
    require_auth,
)
from src.serving.batch_score import DEFAULT_MODEL_PATH
from src.serving.chat import ChatRequest, ChatResponse, handle_chat
from src.serving.dashboard import (
    business_metrics_data,
    experiments_data,
    insights_data,
    model_metrics_data,
    population_data,
    readiness_status,
    summary_data,
)
from src.serving.inference import CustomerRequest, RiskResponse, predict_risk
from src.serving.middleware import HardeningMiddleware, configure_cors, parse_cors_origins
from src.serving.observability import ObservabilityMiddleware, configure_logging, metrics
from src.serving.profiles import customer_profile

__all__ = [
    "app",
    "run",
    "LLMClient",
    "SESSION_COOKIE",
    "SESSION_TTL_SECONDS",
    "hash_api_key",
]

configure_logging()

FRONTEND_DIST = Path(__file__).resolve().parents[2] / "frontend" / "dist"

app = FastAPI(title="Churn Risk API", version="0.1.0")
app.add_middleware(HardeningMiddleware)
app.add_middleware(ObservabilityMiddleware)
configure_cors(app, parse_cors_origins(settings.cors_allowed_origins))

# The frontend build is optional at import time (e.g. CI test jobs do not
# build the dashboard); mount it only when present.
if FRONTEND_DIST.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIST), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND_DIST / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness probe: the process is running and able to answer requests."""
    return {"status": "ok"}


@app.get("/health/live")
def health_live() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready")
def health_ready(response: Response) -> dict[str, Any]:
    """Readiness probe: model artifact, serving config and data are usable."""
    result = readiness_status(DEFAULT_MODEL_PATH)
    if result["status"] != "ok":
        response.status_code = 503
    return result


@app.get("/metrics")
def prometheus_metrics() -> Response:
    """Expose basic in-process metrics in Prometheus text format."""
    return Response(
        content=metrics.render_prometheus(),
        media_type="text/plain; version=0.0.4; charset=utf-8",
    )


@app.post("/api/session", response_model=SessionResponse)
def create_session(
    response: Response,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> SessionResponse:
    """Exchange an API key for a signed, HttpOnly same-origin session cookie."""
    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing X-API-Key header")
    resolved = _role_for_key(x_api_key)
    if resolved is None:
        raise HTTPException(status_code=401, detail="Invalid API key")
    role, key_id = resolved
    response.set_cookie(
        key=SESSION_COOKIE,
        value=_create_session_token(role, key_id),
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="strict",
        secure=settings.environment == "prod",
        path="/",
    )
    return SessionResponse(role=role)


@app.get("/api/session", response_model=SessionResponse)
def get_session(auth: dict = Depends(require_auth)) -> SessionResponse:
    return SessionResponse(role=auth["role"])


@app.delete("/api/session")
def delete_session(response: Response) -> dict[str, str]:
    response.delete_cookie(SESSION_COOKIE, path="/")
    return {"status": "ok"}


@app.post("/predict", response_model=RiskResponse, dependencies=[Depends(require_auth)])
def predict(req: CustomerRequest) -> RiskResponse:
    return predict_risk(req)


@app.get("/api/summary", dependencies=[Depends(require_auth)])
def summary() -> dict:
    return summary_data()


@app.get("/api/model-metrics", dependencies=[Depends(require_auth)])
def model_metrics() -> dict:
    return model_metrics_data()


@app.get("/api/business-metrics", dependencies=[Depends(require_auth)])
def business_metrics() -> dict:
    return business_metrics_data()


@app.get("/api/experiments", dependencies=[Depends(require_auth)])
def experiments() -> dict:
    return experiments_data()


@app.get("/api/population", dependencies=[Depends(require_auth)])
def population() -> dict:
    return population_data()


@app.get("/api/insights", dependencies=[Depends(require_auth)])
def insights() -> dict:
    return insights_data()


@app.get("/api/batch-score/{customer_id}")
def batch_score_customer(customer_id: str, auth: dict = Depends(require_auth)) -> dict:
    """Return the stored batch risk score for a customer id."""
    profile = customer_profile(customer_id, role=auth["role"])
    return {
        "customer_id": profile["customer_id"],
        "churn_probability": profile["churn_probability"],
        "risk_tier": profile["risk_tier"],
        "country": profile["country"],
        "total_spend_usd": profile["total_spend_usd"],
    }


@app.get("/api/predict/{customer_id}", deprecated=True)
def predict_customer(customer_id: str, auth: dict = Depends(require_auth)) -> dict:
    """Deprecated alias for /api/batch-score; returns the stored batch score."""
    return cast(dict[str, Any], batch_score_customer(customer_id, auth))


@app.get("/api/customers/{customer_id}")
def customer_detail(customer_id: str, auth: dict = Depends(require_auth)) -> dict:
    return customer_profile(customer_id, role=auth["role"])


@app.post("/api/chat", response_model=ChatResponse)
def chat(req: ChatRequest, auth: dict = Depends(require_admin)) -> ChatResponse:
    return ChatResponse(reply=handle_chat(req, auth["role"]))


def run() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Churn Risk API")
    parser.add_argument("--host", default=settings.serving_host)
    parser.add_argument("--port", type=int, default=settings.serving_port)
    args = parser.parse_args()

    configure_logging()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    run()
