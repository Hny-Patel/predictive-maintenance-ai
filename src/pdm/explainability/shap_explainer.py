"""SHAP-based feature importance for the XGBoost stage of the hybrid model."""
from __future__ import annotations

import numpy as np
import numpy.typing as npt

import shap  # module-level so tests can patch it

from pdm.config.constants import HYBRID_FEATURE_NAMES, SHAP_TOP_N_FEATURES
from pdm.config.logging_config import get_logger
from pdm.models.xgboost_classifier import XGBoostClassifier

_log = get_logger(__name__)


class ShapExplainer:
    """Wraps shap.TreeExplainer for the XGBoost stage of the hybrid model.

    Args:
        xgb_classifier: Fitted XGBoostClassifier whose booster backs the explainer.
        feature_names: Names matching the columns fed to XGBoost. Defaults to
            HYBRID_FEATURE_NAMES from constants (ae_error + 12 channel stats).
    """

    def __init__(
        self,
        xgb_classifier: XGBoostClassifier,
        feature_names: list[str] | None = None,
    ) -> None:
        self._explainer = shap.TreeExplainer(xgb_classifier._clf)
        self._feature_names: list[str] = feature_names or list(HYBRID_FEATURE_NAMES)

    def explain(
        self,
        features: npt.NDArray[np.float32],
        top_n: int = SHAP_TOP_N_FEATURES,
    ) -> dict[str, float]:
        """Return top-n features ranked by mean absolute SHAP value.

        Args:
            features: Array of shape (n_features,) or (n_samples, n_features).
            top_n: Number of top features to return.

        Returns:
            Mapping from feature name to mean |SHAP| value, highest first.
        """
        raw = self._explainer.shap_values(features)

        # shap returns list[ndarray] (old API) or ndarray (new API >=0.45)
        values: npt.NDArray[np.float32]
        if isinstance(raw, list):
            values = np.asarray(raw[1], dtype=np.float32)  # positive class
        else:
            values = np.asarray(raw, dtype=np.float32)

        importance = np.abs(values).mean(axis=0) if values.ndim == 2 else np.abs(values)

        n = min(top_n, len(self._feature_names))
        top_idx = np.argsort(importance)[::-1][:n]
        return {self._feature_names[i]: float(importance[i]) for i in top_idx}
