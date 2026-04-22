"""Rolling statistical features."""
from __future__ import annotations

import numpy as np
import pandas as pd


def rolling_features(s: pd.Series, windows: list[int], prefix: str) -> pd.DataFrame:
    """Compute mean / std / min / max / kurt over each window size (in samples)."""
    out: dict[str, pd.Series] = {}
    for w in windows:
        r = s.rolling(window=w, min_periods=max(1, w // 4))
        out[f"{prefix}_mean_{w}"] = r.mean()
        out[f"{prefix}_std_{w}"] = r.std()
        out[f"{prefix}_min_{w}"] = r.min()
        out[f"{prefix}_max_{w}"] = r.max()
        out[f"{prefix}_kurt_{w}"] = r.kurt()
        out[f"{prefix}_p2p_{w}"] = r.max() - r.min()
    return pd.DataFrame(out).astype(np.float32)
