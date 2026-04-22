# ADR 0004: Use Apache Airflow over Prefect for orchestration

- **Status**: Accepted
- **Date**: 2025-01-13

## Context
Nightly retrain, data-quality checks, and drift monitoring need a scheduler with retries, backfills, and clear UI for ops.

## Decision
Use **Apache Airflow 2.9**. Reasons:
- Industry-standard in industrial / utility settings — recruiters and ops teams already know it.
- Mature operator ecosystem (BashOperator, PythonOperator, custom MLflow operator).
- Stable on docker-compose with LocalExecutor for single-node deployments.

Prefect 2 is more Pythonic and dynamic, but its hybrid execution model adds complexity we don't need at this scale.

## Consequences
- Static DAG definitions only; for dynamic workflows we'd revisit.
- Heavier image; mitigated by a slim Airflow Dockerfile.
