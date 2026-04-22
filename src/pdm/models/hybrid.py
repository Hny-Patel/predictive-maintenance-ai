"""Production hybrid: LSTM-AE reconstruction error + spectral features → XGBoost."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from pdm.config.logging_config import get_logger
from pdm.models.base import Model
from pdm.models.lstm_autoencoder import LSTMAutoencoder
from pdm.models.xgboost_classifier import XGBoostClassifier

_log = get_logger(__name__)


class HybridLSTMAEXGBoost(Model):
    """Two-stage: AE on healthy windows, then XGBoost on [AE-error || features]."""

    name = "hybrid_lstm_ae_xgboost"

    def __init__(self, ae: LSTMAutoencoder | None = None, xgb_kwargs: dict[str, Any] | None = None) -> None:
        self.ae = ae or LSTMAutoencoder()
        self.xgb = XGBoostClassifier(**(xgb_kwargs or {}))

    def fit(  # type: ignore[override]
        self,
        x_windows: np.ndarray,
        y: np.ndarray | None = None,
        *,
        x_features: np.ndarray | None = None,
        healthy_mask: np.ndarray | None = None,
        ae_epochs: int = 30,
    ) -> "HybridLSTMAEXGBoost":
        if y is None or x_features is None:
            raise ValueError("hybrid.fit requires y and x_features")
        if healthy_mask is None:
            healthy_mask = (y == 0)

        _log.info("hybrid_fit_ae: healthy=%d", int(healthy_mask.sum()))
        self.ae.fit(x_windows[healthy_mask], epochs=ae_epochs)

        ae_err = self.ae.reconstruction_error(x_windows).reshape(-1, 1)
        stacked = np.hstack([ae_err, x_features])
        _log.info("hybrid_fit_xgb: shape=%s", stacked.shape)
        self.xgb.fit(stacked, y)
        return self

    def predict_proba(  # type: ignore[override]
        self,
        x_windows: np.ndarray,
        x_features: np.ndarray | None = None,
    ) -> np.ndarray:
        if x_features is None:
            raise ValueError("hybrid.predict_proba requires x_features")
        ae_err = self.ae.reconstruction_error(x_windows).reshape(-1, 1)
        return self.xgb.predict_proba(np.hstack([ae_err, x_features]))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.ae.save(path / "ae.keras")
        self.xgb.save(path / "xgb.json")
        (path / "manifest.json").write_text(json.dumps({"name": self.name, "version": "0.1.0"}))

    @classmethod
    def load(cls, path: str | Path) -> "HybridLSTMAEXGBoost":
        path = Path(path)
        ae = LSTMAutoencoder.load(path / "ae.keras")
        obj = cls(ae=ae)
        obj.xgb = XGBoostClassifier.load(path / "xgb.json")
        return obj
