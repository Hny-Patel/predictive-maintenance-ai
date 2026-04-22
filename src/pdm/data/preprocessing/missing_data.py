"""Missing-value imputation strategies."""
from __future__ import annotations

import pandas as pd


def forward_then_backward(df: pd.DataFrame, limit: int = 60) -> pd.DataFrame:
    """ffill then bfill with a per-gap limit (default 60 samples ~ 1 minute @ 1 Hz)."""
    return df.ffill(limit=limit).bfill(limit=limit)


def interpolate_time(df: pd.DataFrame) -> pd.DataFrame:
    """Time-aware linear interpolation; preserves NaNs for very long gaps."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame must have a DatetimeIndex for time interpolation")
    return df.interpolate(method="time", limit_direction="both")
