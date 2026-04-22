"""Unit tests for ShapExplainer."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from pdm.config.constants import HYBRID_FEATURE_NAMES, SHAP_TOP_N_FEATURES


@pytest.fixture
def fitted_xgb() -> MagicMock:
    """Stub XGBoostClassifier with a mock internal clf."""
    xgb = MagicMock()
    xgb._clf = MagicMock()
    return xgb


@pytest.fixture
def fake_shap_values() -> np.ndarray:
    rng = np.random.default_rng(42)
    return rng.uniform(-1.0, 1.0, size=(1, len(HYBRID_FEATURE_NAMES))).astype(np.float32)


@pytest.mark.unit
def test_explain_returns_top_n_keys(fitted_xgb: MagicMock, fake_shap_values: np.ndarray) -> None:
    with patch("pdm.explainability.shap_explainer.shap") as mock_shap:
        mock_shap.TreeExplainer.return_value.shap_values.return_value = fake_shap_values
        from pdm.explainability.shap_explainer import ShapExplainer

        explainer = ShapExplainer(fitted_xgb)
        result = explainer.explain(np.zeros((1, len(HYBRID_FEATURE_NAMES)), dtype=np.float32))

    assert len(result) == SHAP_TOP_N_FEATURES
    assert all(k in HYBRID_FEATURE_NAMES for k in result)


@pytest.mark.unit
def test_explain_values_are_non_negative(fitted_xgb: MagicMock, fake_shap_values: np.ndarray) -> None:
    with patch("pdm.explainability.shap_explainer.shap") as mock_shap:
        mock_shap.TreeExplainer.return_value.shap_values.return_value = fake_shap_values
        from pdm.explainability.shap_explainer import ShapExplainer

        explainer = ShapExplainer(fitted_xgb)
        result = explainer.explain(np.zeros((1, len(HYBRID_FEATURE_NAMES)), dtype=np.float32))

    assert all(v >= 0.0 for v in result.values())


@pytest.mark.unit
def test_explain_sorted_descending(fitted_xgb: MagicMock, fake_shap_values: np.ndarray) -> None:
    with patch("pdm.explainability.shap_explainer.shap") as mock_shap:
        mock_shap.TreeExplainer.return_value.shap_values.return_value = fake_shap_values
        from pdm.explainability.shap_explainer import ShapExplainer

        explainer = ShapExplainer(fitted_xgb)
        result = explainer.explain(np.zeros((1, len(HYBRID_FEATURE_NAMES)), dtype=np.float32))

    values = list(result.values())
    assert values == sorted(values, reverse=True)


@pytest.mark.unit
def test_explain_handles_old_shap_list_api(fitted_xgb: MagicMock) -> None:
    """shap <0.45 returns a list [neg_class, pos_class]; we take index 1."""
    rng = np.random.default_rng(0)
    pos_class_shap = rng.uniform(0, 1, size=(1, len(HYBRID_FEATURE_NAMES))).astype(np.float32)

    with patch("pdm.explainability.shap_explainer.shap") as mock_shap:
        mock_shap.TreeExplainer.return_value.shap_values.return_value = [
            np.zeros_like(pos_class_shap),
            pos_class_shap,
        ]
        from pdm.explainability.shap_explainer import ShapExplainer

        explainer = ShapExplainer(fitted_xgb)
        result = explainer.explain(np.zeros((1, len(HYBRID_FEATURE_NAMES)), dtype=np.float32))

    assert len(result) == SHAP_TOP_N_FEATURES


@pytest.mark.unit
def test_explain_custom_top_n(fitted_xgb: MagicMock, fake_shap_values: np.ndarray) -> None:
    with patch("pdm.explainability.shap_explainer.shap") as mock_shap:
        mock_shap.TreeExplainer.return_value.shap_values.return_value = fake_shap_values
        from pdm.explainability.shap_explainer import ShapExplainer

        explainer = ShapExplainer(fitted_xgb)
        result = explainer.explain(
            np.zeros((1, len(HYBRID_FEATURE_NAMES)), dtype=np.float32),
            top_n=3,
        )

    assert len(result) == 3


@pytest.mark.unit
def test_explain_1d_features(fitted_xgb: MagicMock) -> None:
    """Single-sample 1D features (shape (n_features,)) should work."""
    rng = np.random.default_rng(7)
    shap_1d = rng.uniform(-1, 1, size=len(HYBRID_FEATURE_NAMES)).astype(np.float32)

    with patch("pdm.explainability.shap_explainer.shap") as mock_shap:
        mock_shap.TreeExplainer.return_value.shap_values.return_value = shap_1d
        from pdm.explainability.shap_explainer import ShapExplainer

        explainer = ShapExplainer(fitted_xgb)
        result = explainer.explain(np.zeros(len(HYBRID_FEATURE_NAMES), dtype=np.float32))

    assert len(result) == SHAP_TOP_N_FEATURES
