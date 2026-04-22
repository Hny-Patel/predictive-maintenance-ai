"""MLflow tracking helpers (thin wrapper)."""
from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager
from typing import Any

import mlflow

from pdm.config.logging_config import get_logger
from pdm.config.settings import get_settings

_log = get_logger(__name__)


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return os.environ.get("GIT_SHA", "unknown")


@contextmanager
def start_run(run_name: str, tags: dict[str, str] | None = None) -> Any:
    s = get_settings()
    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    mlflow.set_experiment(s.mlflow_experiment_name)
    base_tags = {
        "git_sha": _git_sha(),
        "env": s.env,
        "triggered_by": os.environ.get("PDM_TRIGGERED_BY", "schedule"),
    }
    if tags:
        base_tags.update(tags)
    with mlflow.start_run(run_name=run_name, tags=base_tags) as run:
        _log.info("mlflow_run_started: run_id=%s name=%s", run.info.run_id, run_name)
        yield run


def log_params(params: dict[str, Any]) -> None:
    mlflow.log_params(params)


def log_metrics(metrics: dict[str, float]) -> None:
    mlflow.log_metrics(metrics)


def log_artifact(path: str) -> None:
    mlflow.log_artifact(path)
