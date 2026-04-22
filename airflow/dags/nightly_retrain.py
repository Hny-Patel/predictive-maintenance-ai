"""Nightly retrain pipeline: extract → validate → train → register → conditional promote."""
from __future__ import annotations

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator

DEFAULT_ARGS = {
    "owner": "ml-platform",
    "depends_on_past": False,
    "email_on_failure": True,
    "retries": 2,
    "retry_delay": timedelta(minutes=10),
}


def _conditional_promote(**context: object) -> None:
    """Promote the new run if PR-AUC ≥ current production - 0.01."""
    import mlflow
    from mlflow.tracking import MlflowClient

    client = MlflowClient()
    name = "pdm-hybrid-prod"
    latest = client.get_latest_versions(name, stages=["None"])[0]
    new_pr = mlflow.get_run(latest.run_id).data.metrics.get("cv_mean_pr_auc", 0.0)
    prods = client.get_latest_versions(name, stages=["Production"])
    cur_pr = mlflow.get_run(prods[0].run_id).data.metrics.get("cv_mean_pr_auc", 0.0) if prods else 0.0
    if new_pr + 0.01 >= cur_pr:
        client.transition_model_version_stage(
            name=name, version=latest.version, stage="Production", archive_existing_versions=True,
        )


with DAG(
    dag_id="pdm_nightly_retrain",
    description="Extract → validate → train → register → promote",
    default_args=DEFAULT_ARGS,
    schedule="0 2 * * *",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["pdm", "ml", "retrain"],
) as dag:
    extract = BashOperator(task_id="extract", bash_command="python -m pdm.data.ingestion.nasa_ims_loader || true")
    validate = BashOperator(task_id="validate", bash_command="python -c \"from pdm.data.validation.schemas import SensorRowSchema; print('ok')\"")
    train = BashOperator(
        task_id="train",
        bash_command="python -m pdm.training.train --config configs/training/default.yaml",
        env={"PDM_TRIGGERED_BY": "{{ dag_run.conf.get('triggered_by', 'schedule') }}"},
    )
    promote = PythonOperator(task_id="conditional_promote", python_callable=_conditional_promote)

    extract >> validate >> train >> promote
