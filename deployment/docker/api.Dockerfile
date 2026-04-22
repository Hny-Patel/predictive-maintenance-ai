# Multi-stage build for the Flask API.
FROM python:3.11-slim AS builder
ENV POETRY_VERSION=1.8.3 POETRY_VIRTUALENVS_CREATE=false PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl && rm -rf /var/lib/apt/lists/*
RUN pip install "poetry==${POETRY_VERSION}"
WORKDIR /app
COPY pyproject.toml ./
RUN poetry install --no-root --without dev,airflow || pip install \
    flask flask-cors gunicorn marshmallow pydantic pydantic-settings python-json-logger \
    pyyaml numpy pandas scipy scikit-learn xgboost mlflow boto3 prometheus-client \
    pyarrow pandera flask-swagger-ui requests apispec

FROM python:3.11-slim AS runtime
RUN groupadd -g 1000 appuser && useradd -m -u 1000 -g appuser appuser
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src PDM_LOG_FORMAT=json
WORKDIR /app
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin
COPY src ./src
COPY docs ./docs
COPY configs ./configs
RUN mkdir -p /app/artifacts && chown -R appuser:appuser /app
USER appuser
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --retries=3 CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["gunicorn", "-w", "4", "-b", "0.0.0.0:8000", "--access-logfile", "-", "pdm.api.app:create_app()"]
