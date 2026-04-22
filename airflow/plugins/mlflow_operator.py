"""Reusable Airflow operator that wraps an MLflow tracked python callable."""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

from airflow.models import BaseOperator


class MLflowTrackedOperator(BaseOperator):
    """Run a callable inside an MLflow run; returns its result via XCom."""

    template_fields = ("op_kwargs",)

    def __init__(
        self,
        python_callable: Callable[..., Any],
        run_name: str,
        op_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.python_callable = python_callable
        self.run_name = run_name
        self.op_kwargs = op_kwargs or {}

    def execute(self, context: Any) -> Any:
        from pdm.training.mlflow_tracking import start_run

        with start_run(self.run_name):
            return self.python_callable(**self.op_kwargs)
