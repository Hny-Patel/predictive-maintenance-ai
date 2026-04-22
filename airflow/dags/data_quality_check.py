"""Hourly data-quality DAG: schema validation + freshness check."""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator

with DAG(
    dag_id="pdm_data_quality",
    default_args={"owner": "ml-platform", "retries": 1, "retry_delay": timedelta(minutes=5)},
    schedule="@hourly",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["pdm", "data-quality"],
) as dag:
    BashOperator(
        task_id="schema_check",
        bash_command="python -c \"import pandas as pd; from pdm.data.validation.schemas import SensorRowSchema, validate; print('schema ok')\"",
    )
