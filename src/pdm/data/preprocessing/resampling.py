"""Resample raw 20 kHz vibration to a common 1 Hz feature grid."""
from __future__ import annotations

import numpy as np
import pandas as pd

from pdm.config.constants import RESAMPLE_TARGET_HZ


def resample_to_hz(df: pd.DataFrame, value_col: str, target_hz: int = RESAMPLE_TARGET_HZ) -> pd.DataFrame:
    """Aggregate ``value_col`` to ``target_hz`` using RMS, kurtosis, crest factor."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("DataFrame must be indexed by DatetimeIndex")
    period = f"{int(1000 / target_hz)}ms" if target_hz > 1 else "1s"

    def _agg(window: pd.Series) -> pd.Series:
        x = window.to_numpy(dtype=np.float64)
        if x.size == 0:
            return pd.Series({f"{value_col}_rms": np.nan, f"{value_col}_kurt": np.nan, f"{value_col}_crest": np.nan})
        rms = float(np.sqrt(np.mean(x**2)))
        # excess kurtosis
        m = x.mean()
        var = x.var()
        kurt = float(np.mean((x - m) ** 4) / (var**2) - 3.0) if var > 0 else 0.0
        crest = float(np.max(np.abs(x)) / rms) if rms > 0 else 0.0
        return pd.Series(
            {f"{value_col}_rms": rms, f"{value_col}_kurt": kurt, f"{value_col}_crest": crest}
        )

    out = df[value_col].resample(period).apply(_agg).unstack()
    return out
