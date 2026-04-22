"""Random Forest baseline."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from pdm.config.constants import DEFAULT_RANDOM_SEED
from pdm.models.base import Model


class RandomForestModel(Model):
    name = "random_forest"

    def __init__(self, **kwargs: Any) -> None:
        params = dict(
            n_estimators=400,
            max_depth=None,
            min_samples_leaf=10,
            n_jobs=-1,
            class_weight="balanced",
            random_state=DEFAULT_RANDOM_SEED,
        )
        params.update(kwargs)
        self._clf = RandomForestClassifier(**params)

    def fit(self, x: np.ndarray, y: np.ndarray | None = None, **kwargs: Any) -> "RandomForestModel":
        if y is None:
            raise ValueError("RandomForestModel requires labels")
        self._clf.fit(x, y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(x)[:, 1]

    def save(self, path: str | Path) -> None:
        joblib.dump(self._clf, path)

    @classmethod
    def load(cls, path: str | Path) -> "RandomForestModel":
        obj = cls()
        obj._clf = joblib.load(path)
        return obj
