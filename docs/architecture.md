# Architecture

## System overview

The system implements a five-stage pipeline: **ingest → validate → engineer → score → monitor**. Each stage is a stand-alone Python module with a stable interface, allowing components to be swapped (e.g. replay PI client → real PI Web API) without touching downstream code.

## Data flow

1. **Ingestion** (`pdm.data.ingestion`) — `PIHistorianClient` exposes a `get_recorded(tag, start, end)` interface. The `ReplayPIClient` reads NASA IMS / C-MAPSS Parquet, the `PIWebAPIClient` (stub) hits `/piwebapi/streams/{webId}/recorded`.
2. **Validation** (`pdm.data.validation`) — Pandera schemas reject out-of-range values, wrong dtypes, missing tags. Failures emit Prometheus counters.
3. **Preprocessing** (`pdm.data.preprocessing`) — resampling to a common 1 Hz grid, Hampel outlier filter, missing-value imputation, optional SMOTE on the failure-window labels.
4. **Feature engineering** (`pdm.features`) — rolling mean/std/kurtosis/crest-factor, FFT spectral bands at bearing fault frequencies (BPFO, BPFI, BSF, FTF), cross-sensor rolling correlations, lag features. Persisted to a Parquet feature store.
5. **Modeling** (`pdm.models`) — supervised baselines (XGBoost, RF), unsupervised LSTM Autoencoder, production hybrid that feeds AE reconstruction error + spectral features into XGBoost.
6. **Serving** (`pdm.api`) — Flask app served by Gunicorn, OpenAPI docs at `/docs`, Prometheus metrics at `/metrics`.
7. **Orchestration** (`airflow/dags`) — nightly retrain DAG performs extract → validate → train → register → conditional promote in MLflow.
8. **Monitoring** (`pdm.monitoring`) — PSI / KL / KS drift, latency histograms, model performance gauges, alert rules in `deployment/prometheus/alerts.yml`.

## Component diagram

See [`architecture-diagram.mmd`](architecture-diagram.mmd) (Mermaid C4-style).

## Repository layout

```
src/pdm/
├── config/         Pydantic Settings, JSON logging
├── data/           ingestion, validation, preprocessing
├── features/       rolling, spectral, cross-sensor, lag, feature store
├── models/         base interface, xgb, rf, lstm-ae, hybrid, thresholds
├── training/       train CLI, evaluate, time-series CV, mlflow tracking
├── inference/      predictor, batch scorer, PI Vision payload
├── monitoring/     drift, prometheus metrics, alerting
├── api/            Flask factory, routes, middleware, marshmallow schemas
├── storage/        S3 client, MLflow registry wrapper
└── utils/          timing, exceptions
```

## Deployment topology (docker-compose)

| Service     | Image                          | Purpose                              |
|-------------|--------------------------------|--------------------------------------|
| api         | built from `api.Dockerfile`    | Flask + Gunicorn, exposes /v1/*      |
| nginx       | nginx:alpine                   | Reverse proxy, rate limiting         |
| mlflow      | ghcr.io/mlflow/mlflow:v2.14    | Experiment tracking + registry       |
| postgres    | postgres:15                    | MLflow + Airflow metadata            |
| minio       | minio/minio                    | S3-compatible artifact store         |
| airflow-*   | built from `airflow.Dockerfile`| Scheduler + webserver + worker       |
| prometheus  | prom/prometheus                | Metrics scraping                     |
| grafana     | grafana/grafana                | Dashboards (pre-provisioned)         |

## Security posture

- Non-root container users (`appuser`, UID 1000).
- Secrets via env only (`.env` is gitignored, `.env.example` documents shape).
- `detect-secrets` pre-commit hook + GitHub `dependency-review-action`.
- API enforces request-size limit (1 MB), CORS allowlist, JSON-only content type.
