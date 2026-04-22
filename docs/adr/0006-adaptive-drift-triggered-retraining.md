# ADR-0006: Adaptive Drift-Triggered Retraining

**Status**: Accepted
**Date**: 2026-04-21

## Context

The initial retrain pipeline (`pdm_nightly_retrain`) runs on a fixed cron schedule (02:00 UTC daily). This means a model can remain in production for up to ~24 hours after significant data distribution shift is detected — a gap that could degrade prediction accuracy on bearing faults that develop rapidly.

The `pdm_drift_monitoring` DAG already computes PSI every 6 hours and publishes it as a Prometheus metric, but it only raised a `RuntimeError` (which marks the DAG run as failed) without triggering a corrective action.

## Decision

When `pdm_drift_monitoring` detects PSI > `drift_psi_threshold` for any feature, it now triggers `pdm_nightly_retrain` out-of-schedule via Airflow's `TriggerDagRunOperator` with `conf={"triggered_by": "drift"}`.

The `nightly_retrain` DAG passes `PDM_TRIGGERED_BY` as an environment variable to its `train` BashOperator. `mlflow_tracking.start_run()` reads this env var and tags every MLflow run with `triggered_by=drift` (or `schedule` for normal runs). This allows post-hoc analysis of model quality differences between scheduled and drift-triggered retrains.

Implementation details:
- `ShortCircuitOperator` on `check_drift` — no downstream task is created when PSI is within threshold, keeping DAG history clean
- `wait_for_completion=False` on `TriggerDagRunOperator` — drift monitor does not block waiting for the retrain to finish
- `reset_dag_run=True` — prevents duplicate active runs if drift fires multiple consecutive times

## Consequences

**Positive**:
- Model is retrained within one drift-monitoring cycle (≤6 hours) after distribution shift, versus up to 24 hours previously
- MLflow history distinguishes scheduled vs. drift-triggered runs for auditing
- No change to the existing nightly schedule — it continues as a safety net

**Negative**:
- A sufficiently noisy PSI estimate could trigger spurious retrains; the `drift_psi_threshold` default (0.2) is conservative but should be tuned per deployment
- Concurrent retrain runs are possible if nightly schedule fires while a drift-triggered run is in progress; MLflow's conditional-promote logic handles this safely (promotes only the best PR-AUC)
