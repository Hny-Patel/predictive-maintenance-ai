# ADR 0003: Use MLflow for experiment tracking and model registry

- **Status**: Accepted
- **Date**: 2025-01-12

## Context
We need (a) reproducible experiment logs with git SHA, params, metrics, and artifacts, and (b) a model registry with stages (`Staging`, `Production`, `Archived`) to gate deployment. Candidates: MLflow, Weights & Biases, DVC + custom registry.

## Decision
Use **MLflow** (OSS, self-hosted in compose). Tracking URI from env, backed by Postgres + MinIO (S3-compatible). All training runs log via `pdm.training.mlflow_tracking`.

## Consequences
- Self-hostable, no vendor lock-in.
- W&B has a slicker UI but adds a SaaS dependency.
- DVC is great for data versioning but lacks a stage-based registry; revisit when data versioning becomes a hot need.
