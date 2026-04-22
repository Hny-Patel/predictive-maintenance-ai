"""Cross-sensor rolling correlations."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd


def rolling_correlations(df: pd.DataFrame, columns: list[str], window: int = 60) -> pd.DataFrame:
    """Pairwise rolling Pearson correlation for the given columns."""
    out: dict[str, pd.Series] = {}
    for a, b in combinations(columns, 2):
        out[f"corr_{a}_{b}_{window}"] = df[a].rolling(window).corr(df[b])
    return pd.DataFrame(out).astype(np.float32)
