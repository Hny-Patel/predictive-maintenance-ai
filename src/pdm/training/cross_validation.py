"""Time-series cross-validation with purging to prevent label leakage."""
from __future__ import annotations

from collections.abc import Iterator

import numpy as np


def purged_time_series_splits(
    n_samples: int,
    n_splits: int = 5,
    embargo: int = 0,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield expanding-window train/val index pairs, embargoing rows around the split."""
    if n_splits < 2:
        raise ValueError("n_splits >= 2")
    fold = n_samples // (n_splits + 1)
    for k in range(1, n_splits + 1):
        train_end = k * fold
        val_start = train_end + embargo
        val_end = val_start + fold
        if val_end > n_samples:
            return
        yield np.arange(0, train_end), np.arange(val_start, val_end)
