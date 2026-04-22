"""Materialize the failure_within_{24,72}h label columns from RUL data."""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pdm.config.constants import FAILURE_HORIZONS_HOURS
from pdm.config.logging_config import configure_logging, get_logger

_log = get_logger(__name__)


def label_from_rul(df: pd.DataFrame, rul_col: str = "rul_hours") -> pd.DataFrame:
    out = df.copy()
    for h in FAILURE_HORIZONS_HOURS:
        out[f"failure_within_{h}h"] = (out[rul_col] <= h).astype("int8")
    return out


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    df = pd.read_parquet(args.input)
    out = label_from_rul(df)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output)
    _log.info("labels written rows=%d -> %s", len(out), args.output)


if __name__ == "__main__":
    main()
