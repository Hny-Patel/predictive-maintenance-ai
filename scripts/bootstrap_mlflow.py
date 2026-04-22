"""Create the MLflow experiment + ensure the registered model name exists."""
from __future__ import annotations

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from pdm.config.logging_config import configure_logging, get_logger
from pdm.config.settings import get_settings


def main() -> None:
    configure_logging()
    log = get_logger(__name__)
    s = get_settings()
    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    mlflow.set_experiment(s.mlflow_experiment_name)
    client = MlflowClient()
    try:
        client.create_registered_model(s.mlflow_registered_model)
        log.info("created registered model: %s", s.mlflow_registered_model)
    except MlflowException as exc:
        log.info("model exists or registry not ready: %s", exc)


if __name__ == "__main__":
    main()
