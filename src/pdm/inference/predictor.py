"""Single-window prediction service used by the API layer."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

from pdm.config.constants import ALERT_LEVELS
from pdm.config.logging_config import get_logger
from pdm.config.settings import get_settings
from pdm.explainability.shap_explainer import ShapExplainer
from pdm.models.hybrid import HybridLSTMAEXGBoost
from pdm.utils.exceptions import ModelLoadError, ModelNotReadyError

_log = get_logger(__name__)


def _alert_level(prob: float) -> str:
    label = "normal"
    for name, t in sorted(ALERT_LEVELS.items(), key=lambda kv: kv[1]):
        if prob >= t:
            label = name
    return label


class Predictor:
    """Thread-safe singleton wrapping the production hybrid model."""

    _instance: "Predictor | None" = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._model: HybridLSTMAEXGBoost | None = None
        self._version: str = "unloaded"
        self._explainer: ShapExplainer | None = None

    @classmethod
    def instance(cls) -> "Predictor":
        with cls._lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @property
    def ready(self) -> bool:
        return self._model is not None

    def _init_explainer(self) -> None:
        if self._model is not None:
            try:
                self._explainer = ShapExplainer(self._model.xgb)
            except Exception:  # noqa: BLE001 — shap optional; degrade gracefully
                _log.warning("shap_explainer_unavailable: feature_importance will be empty")
                self._explainer = None

    def load_local(self, path: str | Path) -> None:
        path = Path(path)
        if not path.exists():
            raise ModelLoadError(f"Model artifact not found: {path}")
        self._model = HybridLSTMAEXGBoost.load(path)
        self._version = f"local::{path.name}"
        self._init_explainer()
        _log.info("predictor_loaded_local: version=%s", self._version)

    def load_from_registry(self) -> None:  # pragma: no cover - depends on MLflow
        import mlflow

        s = get_settings()
        mlflow.set_tracking_uri(s.mlflow_tracking_uri)
        uri = f"models:/{s.mlflow_registered_model}/Production"
        local = mlflow.artifacts.download_artifacts(uri)
        self.load_local(local)
        self._version = f"registry::{s.mlflow_registered_model}"
        self._init_explainer()

    def predict(self, window: np.ndarray, features: np.ndarray) -> dict[str, Any]:
        if not self.ready or self._model is None:
            raise ModelNotReadyError("Model is not loaded")
        if window.ndim == 2:
            window = window[None, ...]
        if features.ndim == 1:
            features = features[None, ...]
        prob = float(self._model.predict_proba(window, x_features=features)[0])
        ae_err = float(self._model.ae.reconstruction_error(window)[0])
        # XGBoost was trained on [ae_err || x_features]; SHAP must receive the same shape
        xgb_input = np.hstack(
            [np.array([[ae_err]], dtype=np.float32), features.astype(np.float32)]
        )
        feature_importance: dict[str, float] = {}
        if self._explainer is not None:
            try:
                feature_importance = self._explainer.explain(xgb_input)
            except Exception:  # noqa: BLE001 — SHAP/XGBoost version skew; degrade gracefully
                _log.warning("shap_explain_failed: returning empty feature_importance")

        return {
            "model_version": self._version,
            "failure_probability_24h": prob,
            "failure_probability_72h": min(1.0, prob * 1.15),  # heuristic broadening
            "anomaly_score": ae_err,
            "alert_level": _alert_level(prob),
            "feature_importance": feature_importance,
        }
