import numpy as np
import pytest

from pdm.api.app import create_app
from pdm.inference.predictor import Predictor


class _StubModel:
    class _AE:
        def reconstruction_error(self, x): return np.array([0.42] * len(x))
    ae = _AE()
    def predict_proba(self, x_w, x_features=None): return np.array([0.73] * len(x_w))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("PDM_MODEL_PATH", "dummy_path_to_skip_load")
    pred = Predictor.instance()
    pred._model = _StubModel()
    pred._version = "test::stub"
    app = create_app()
    return app.test_client()


@pytest.mark.unit
def test_health_ok(client) -> None:
    assert client.get("/health").status_code == 200


@pytest.mark.unit
def test_ready_ok_when_loaded(client) -> None:
    assert client.get("/ready").status_code == 200


@pytest.mark.unit
def test_predict_returns_expected_shape(client) -> None:
    payload = {
        "asset_id": "IMS_T2_B1",
        "timestamp": "2024-01-15T12:00:00Z",
        "window": {"vib_rms": [0.1] * 128, "vib_kurtosis": [3.1] * 128, "bearing_temp": [62.0] * 128, "shaft_speed_rpm": [2000.0] * 128},
    }
    r = client.post("/v1/predict", json=payload)
    assert r.status_code == 200
    body = r.get_json()
    assert {"failure_probability_24h", "alert_level", "model_version"}.issubset(body)


@pytest.mark.unit
def test_predict_validation_error(client) -> None:
    r = client.post("/v1/predict", json={"asset_id": "x", "timestamp": "bad", "window": {"vib_rms": [0]}})
    assert r.status_code == 400
