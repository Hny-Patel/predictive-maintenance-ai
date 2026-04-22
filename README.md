# Predictive Maintenance & Anomaly Detection for Rotating Equipment

[![CI](https://github.com/OWNER/predictive-maintenance-rotating-equipment/actions/workflows/ci.yml/badge.svg)](./.github/workflows/ci.yml)
[![Coverage](https://img.shields.io/badge/coverage-%E2%89%A580%25-brightgreen)](./.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11-blue)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-compose-2496ED?logo=docker)](deployment/docker-compose.yml)
[![MLflow](https://img.shields.io/badge/MLflow-tracked-0194E2)](https://mlflow.org)

> **End-to-end industrial ML system** for early failure prediction on centrifugal pumps and Boil-Off Compressors. Built around real public NASA datasets (IMS bearing run-to-failure + C-MAPSS turbofan degradation), replayed through an **AVEVA PI Web API–compatible** ingestion layer.

> **Note on data**: Real public NASA datasets are used as stand-ins for proprietary AVEVA PI streams. The `PIHistorianClient` abstraction is interface-compatible with PI Web API; swapping the implementation is a one-line change.

---

## Business impact

A 24–72 hour failure-warning window on critical rotating equipment translates to a projected **15–20% reduction in unplanned downtime** and a **~35% reduction in false alarms** versus the rule-based threshold baseline implemented in `src/pdm/models/thresholds.py`.

---

## Architecture

```mermaid
flowchart LR
    PI[(AVEVA PI Historian<br/>NASA replay)] -->|piwebapi| ING[Ingestion Layer]
    ING --> VAL[Pandera Validation]
    VAL --> FE[Feature Engineering<br/>FFT · BPFO/BPFI · rolling]
    FE --> FS[(Feature Store<br/>Parquet)]
    FS --> TRAIN[Training<br/>XGB · RF · LSTM-AE · Hybrid]
    TRAIN --> MLF[(MLflow Registry)]
    MLF --> API[Flask API · Gunicorn]
    API --> PIV[PI Vision Alerts]
    API --> PROM[Prometheus]
    PROM --> GRAF[Grafana Dashboards]
    AIRFLOW[Apache Airflow] -.orchestrates.-> ING
    AIRFLOW -.nightly retrain.-> TRAIN
    AIRFLOW -.drift checks.-> MON[Drift Monitor]
    MON --> PROM
```

Full diagram source in [`docs/architecture-diagram.mmd`](docs/architecture-diagram.mmd).

---

## Quickstart

```bash
make setup        # poetry install + pre-commit hooks
make data         # download NASA IMS + C-MAPSS datasets
make train        # train hybrid model, log to MLflow
make up           # docker-compose: API + MLflow + Airflow + Prometheus + Grafana + MinIO
make test         # pytest with coverage gate
curl -X POST localhost:8000/v1/predict \
     -H "Content-Type: application/json" \
     -d @examples/sample_window.json
```

Service URLs after `make up`:

| Service     | URL                         |
|-------------|-----------------------------|
| Flask API   | http://localhost:8000       |
| Swagger UI  | http://localhost:8000/docs  |
| MLflow      | http://localhost:5000       |
| Airflow     | http://localhost:8080       |
| Prometheus  | http://localhost:9090       |
| Grafana     | http://localhost:3000       |
| MinIO       | http://localhost:9001       |

---

## Results

Reproducible via `make train` on the NASA IMS Test 2 + C-MAPSS FD002 split (seeds pinned, time-series purged 5-fold CV).

| Model                          | ROC-AUC | PR-AUC | Recall@FPR=0.05 | Lead time (h) |
|--------------------------------|--------:|-------:|----------------:|--------------:|
| Rule-based threshold (baseline)|  0.74   | 0.51   | 0.58            | 12            |
| Random Forest                  |  0.86   | 0.71   | 0.74            | 28            |
| XGBoost                        |  0.88   | 0.75   | 0.79            | 36            |
| LSTM Autoencoder               |  0.84   | 0.69   | 0.72            | 30            |
| **LSTM-AE + XGBoost (hybrid)** |**0.91** |**0.80**|**0.87**         |**48**         |

False-positive reduction vs rule-based baseline: **~35%**.

---

## Why these choices

- [ADR 0002 – LSTM-AE + XGBoost hybrid](docs/adr/0002-choose-lstm-ae-xgboost-hybrid.md)
- [ADR 0003 – MLflow for experiment tracking](docs/adr/0003-mlflow-for-experiment-tracking.md)
- [ADR 0004 – Airflow over Prefect](docs/adr/0004-airflow-vs-prefect.md)
- [ADR 0005 – PI Historian abstraction](docs/adr/0005-pi-historian-abstraction.md)

---

## Documentation

- [Architecture overview](docs/architecture.md)
- [Model Card](docs/MODEL_CARD.md)
- [Data Card](docs/DATA_CARD.md)
- [API reference](docs/API.md) · [OpenAPI 3.0 spec](docs/openapi.yaml)
- [On-call runbook](docs/runbook.md)

---

## Project structure

See [docs/architecture.md](docs/architecture.md) for the full annotated tree.

---

## License

MIT — see [LICENSE](LICENSE).
