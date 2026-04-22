"""Outlier detection / treatment: IQR clipping and Hampel filter."""
from __future__ import annotations

import numpy as np
import pandas as pd


def iqr_clip(s: pd.Series, k: float = 1.5) -> pd.Series:
    """Clip values outside [Q1 - k*IQR, Q3 + k*IQR]."""
    q1, q3 = np.nanpercentile(s, [25, 75])
    iqr = q3 - q1
    return s.clip(lower=q1 - k * iqr, upper=q3 + k * iqr)


def hampel_filter(s: pd.Series, window: int = 9, n_sigmas: float = 3.0) -> pd.Series:
    """Replace points farther than ``n_sigmas`` MAD from rolling median."""
    if window % 2 == 0:
        raise ValueError("window must be odd")
    rolling_median = s.rolling(window, center=True).median()
    mad = (s - rolling_median).abs().rolling(window, center=True).median()
    threshold = n_sigmas * 1.4826 * mad
    deviation = (s - rolling_median).abs()
    out = s.copy()
    mask = deviation > threshold
    out[mask] = rolling_median[mask]
    return out
