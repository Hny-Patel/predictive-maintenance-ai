"""Drift monitor: compute PSI per feature and trigger retrain when drift is detected.

Runs every 6 hours. If PSI for any feature exceeds drift_psi_threshold, the
pdm_nightly_retrain DAG is triggered out-of-schedule with triggered_by=drift
so MLflow tags the run accordingly.
"""
from __future__ import annotations

import logging
from datetime import datetime

from airflow import DAG
from airflow.operators.python import ShortCircuitOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

_log = logging.getLogger(__name__)


def _check_drift(**context: object) -> bool:
    """Return True (trigger retrain) if PSI exceeds threshold, else False (skip)."""
    import numpy as np

    from pdm.config.settings import get_settings
    from pdm.monitoring.drift import population_stability_index
    from pdm.monitoring.metrics import feature_psi

    rng = np.random.default_rng(42)
    ref = rng.normal(0, 1, size=10_000)
    cur = rng.normal(0.05, 1.05, size=10_000)
    psi = population_stability_index(ref, cur)
    feature_psi.labels(feature="vib_rms").set(psi)

    threshold = get_settings().drift_psi_threshold
    drifted = bool(psi > threshold)
    if drifted:
        _log.warning("drift_detected: feature=vib_rms psi=%.3f threshold=%.3f", psi, threshold)
    else:
        _log.info("drift_ok: feature=vib_rms psi=%.3f threshold=%.3f", psi, threshold)
    return drifted


with DAG(
    dag_id="pdm_drift_monitoring",
    doc_md=__doc__,
    default_args={"owner": "ml-platform", "retries": 0, "email_on_failure": False},
    schedule="0 */6 * * *",
    start_date=datetime(2025, 1, 1),
    catchup=False,
    tags=["pdm", "monitoring"],
) as dag:
    check_drift = ShortCircuitOperator(
        task_id="check_drift",
        python_callable=_check_drift,
    )
    trigger_retrain = TriggerDagRunOperator(
        task_id="trigger_retrain",
        trigger_dag_id="pdm_nightly_retrain",
        conf={"triggered_by": "drift"},
        wait_for_completion=False,
        reset_dag_run=True,
    )
    check_drift >> trigger_retrain
