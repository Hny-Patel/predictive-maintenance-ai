# Changelog

All notable changes to this project will be documented here. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versioning follows [SemVer](https://semver.org).

## [Unreleased]

## [0.1.0] - 2025-01-15
### Added
- Initial scaffold with `src/pdm` package layout.
- NASA IMS + C-MAPSS dataset loaders.
- `PIHistorianClient` abstraction with replay implementation.
- XGBoost, Random Forest, LSTM Autoencoder model implementations.
- Hybrid LSTM-AE + XGBoost production model.
- Flask REST API with Prometheus metrics endpoint.
- Airflow DAGs: nightly retrain, data quality, drift monitoring.
- docker-compose stack: API + MLflow + Airflow + Prometheus + Grafana + MinIO.
- Pre-provisioned Grafana dashboards.
- ADRs 0001–0005, MODEL_CARD, DATA_CARD, OpenAPI 3.0 spec, runbook.
