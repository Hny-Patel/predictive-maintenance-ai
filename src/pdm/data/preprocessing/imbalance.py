"""Class-imbalance handling. Applied only to the supervised training fold."""
from __future__ import annotations

from typing import cast

import numpy as np
from imblearn.over_sampling import SMOTE

from pdm.config.constants import DEFAULT_RANDOM_SEED


def smote_resample(
    x: np.ndarray, y: np.ndarray, k_neighbors: int = 5, random_state: int = DEFAULT_RANDOM_SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE; returns (x_res, y_res)."""
    sampler = SMOTE(k_neighbors=k_neighbors, random_state=random_state)
    x_res, y_res = sampler.fit_resample(x, y)
    return cast(np.ndarray, x_res), cast(np.ndarray, y_res)
