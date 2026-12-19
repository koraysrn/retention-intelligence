# syntax=docker/dockerfile:1

FROM node:22-alpine AS frontend
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.15-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"
WORKDIR /app

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

COPY pyproject.toml uv.lock README.md ./
RUN pip install --no-cache-dir --upgrade pip "setuptools>=78.1.1" \
    && pip install --no-cache-dir uv \
    && uv sync --frozen --no-dev --extra serving --no-install-project

COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev --extra serving \
    && rm -rf /root/.cache/uv \
        /usr/local/lib/python3.15/site-packages/pip \
        /usr/local/lib/python3.15/site-packages/pip-*.dist-info \
        /usr/local/bin/pip \
        /usr/local/bin/pip3

COPY --from=frontend /frontend/dist ./frontend/dist

RUN mkdir -p /app/artifacts /app/data/processed \
    && chown -R app:app /app \
    && chmod -R a-w /app/src /app/configs /app/frontend

USER 10001:10001
EXPOSE 8010

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health/live', timeout=3)"

CMD ["uvicorn", "src.serving.api:app", "--host", "0.0.0.0", "--port", "8010"]
