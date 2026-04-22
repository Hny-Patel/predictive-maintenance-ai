"""MLflow Model Registry helpers."""
from __future__ import annotations

import argparse

from pdm.config.logging_config import configure_logging, get_logger
from pdm.config.settings import get_settings

_log = get_logger(__name__)


def promote(name: str, version: int, stage: str = "Production", archive_existing: bool = True) -> None:  # pragma: no cover
    import mlflow
    from mlflow.tracking import MlflowClient

    mlflow.set_tracking_uri(get_settings().mlflow_tracking_uri)
    client = MlflowClient()
    client.transition_model_version_stage(
        name=name, version=str(version), stage=stage,
        archive_existing_versions=archive_existing,
    )
    _log.info("promoted name=%s v=%s stage=%s", name, version, stage)


def rollback(name: str, to_version: int) -> None:  # pragma: no cover
    promote(name=name, version=to_version, stage="Production", archive_existing=True)


def main() -> None:  # pragma: no cover
    configure_logging()
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("promote"); pp.add_argument("--name", required=True); pp.add_argument("--version", type=int, required=True)
    rb = sub.add_parser("rollback"); rb.add_argument("--name", required=True); rb.add_argument("--to-version", type=int, required=True)
    args = p.parse_args()
    if args.cmd == "promote":
        promote(args.name, args.version)
    else:
        rollback(args.name, args.to_version)


if __name__ == "__main__":  # pragma: no cover
    main()
