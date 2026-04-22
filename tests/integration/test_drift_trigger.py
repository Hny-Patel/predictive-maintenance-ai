"""Integration tests for drift-triggered retraining logic."""
from __future__ import annotations

from unittest.mock import MagicMock, patch


@patch("pdm.monitoring.metrics.feature_psi")
@patch("pdm.monitoring.drift.population_stability_index")
@patch("pdm.config.settings.get_settings")
def test_check_drift_returns_true_when_psi_exceeds_threshold(
    mock_settings: MagicMock,
    mock_psi: MagicMock,
    mock_metric: MagicMock,
) -> None:
    """_check_drift returns True when PSI > threshold, signalling downstream trigger."""
    mock_settings.return_value.drift_psi_threshold = 0.2
    mock_psi.return_value = 0.35  # above threshold

    # import after patching so module-level get_settings() picks up mock
    from airflow.dags.drift_monitoring import _check_drift  # type: ignore[import]

    result = _check_drift()

    assert result is True


@patch("pdm.monitoring.metrics.feature_psi")
@patch("pdm.monitoring.drift.population_stability_index")
@patch("pdm.config.settings.get_settings")
def test_check_drift_returns_false_when_psi_below_threshold(
    mock_settings: MagicMock,
    mock_psi: MagicMock,
    mock_metric: MagicMock,
) -> None:
    """_check_drift returns False when PSI <= threshold; ShortCircuitOperator skips trigger."""
    mock_settings.return_value.drift_psi_threshold = 0.2
    mock_psi.return_value = 0.10  # below threshold

    from airflow.dags.drift_monitoring import _check_drift  # type: ignore[import]

    result = _check_drift()

    assert result is False


@patch("pdm.monitoring.metrics.feature_psi")
@patch("pdm.monitoring.drift.population_stability_index")
@patch("pdm.config.settings.get_settings")
def test_check_drift_at_exact_threshold_does_not_trigger(
    mock_settings: MagicMock,
    mock_psi: MagicMock,
    mock_metric: MagicMock,
) -> None:
    """PSI exactly equal to threshold is not considered drift (strict >)."""
    mock_settings.return_value.drift_psi_threshold = 0.2
    mock_psi.return_value = 0.2

    from airflow.dags.drift_monitoring import _check_drift  # type: ignore[import]

    result = _check_drift()

    assert result is False
