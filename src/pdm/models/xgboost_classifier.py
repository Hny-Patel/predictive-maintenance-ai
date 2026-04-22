"""XGBoost classifier."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

from pdm.config.constants import DEFAULT_RANDOM_SEED
from pdm.models.base import Model


class XGBoostClassifier(Model):
    name = "xgboost"

    def __init__(self, **kwargs: Any) -> None:
        params = dict(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            n_jobs=-1,
            random_state=DEFAULT_RANDOM_SEED,
        )
        params.update(kwargs)
        self._clf = xgb.XGBClassifier(**params)

    def fit(self, x: np.ndarray, y: np.ndarray | None = None, **kwargs: Any) -> "XGBoostClassifier":
        if y is None:
            raise ValueError("XGBoostClassifier requires labels")
        pos = float((y == 1).sum())
        neg = float((y == 0).sum())
        if pos > 0:
            self._clf.set_params(scale_pos_weight=max(1.0, neg / pos))
        self._clf.fit(x, y, **kwargs)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self._clf.predict_proba(x)[:, 1]

    def feature_importance(self) -> np.ndarray:
        return self._clf.feature_importances_

    def save(self, path: str | Path) -> None:
        self._clf.save_model(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "XGBoostClassifier":
        obj = cls()
        obj._clf.load_model(str(path))
        return obj
