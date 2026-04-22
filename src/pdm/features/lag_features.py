"""Lag and difference features."""
from __future__ import annotations

import numpy as np
import pandas as pd


def lag_features(df: pd.DataFrame, columns: list[str], lags: list[int]) -> pd.DataFrame:
    out: dict[str, pd.Series] = {}
    for col in columns:
        for lag in lags:
            out[f"{col}_lag_{lag}"] = df[col].shift(lag)
            out[f"{col}_diff_{lag}"] = df[col].diff(lag)
    return pd.DataFrame(out).astype(np.float32)
