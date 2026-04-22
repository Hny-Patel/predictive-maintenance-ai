"""Load the NASA C-MAPSS turbofan dataset (FD001–FD004).

Each file is whitespace-separated:
    unit_number  time_in_cycles  op_setting_1..3  sensor_1..21
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from pdm.config.logging_config import get_logger, log_extra
from pdm.utils.exceptions import DataValidationError

_log = get_logger(__name__)

OP_SETTINGS = [f"op_setting_{i}" for i in range(1, 4)]
SENSORS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *OP_SETTINGS, *SENSORS]


def load_subset(path: Path) -> pd.DataFrame:
    """Load one C-MAPSS train/test file."""
    if not path.exists():
        raise DataValidationError(f"C-MAPSS file missing: {path}")
    df = pd.read_csv(path, sep=r"\s+", header=None, engine="python")
    if df.shape[1] != len(COLUMNS):
        raise DataValidationError(
            f"{path.name} has {df.shape[1]} cols, expected {len(COLUMNS)}"
        )
    df.columns = COLUMNS
    df["unit"] = df["unit"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    _log.info("cmapss_load", **log_extra(file=path.name, rows=len(df), units=df["unit"].nunique()))
    return df


def add_remaining_useful_life(df: pd.DataFrame) -> pd.DataFrame:
    """Append a ``rul`` column = max_cycle_per_unit - cycle (training files only)."""
    max_cycles = df.groupby("unit")["cycle"].transform("max")
    return df.assign(rul=(max_cycles - df["cycle"]).astype(int))
