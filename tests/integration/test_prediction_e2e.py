import pytest


@pytest.mark.integration
def test_e2e_predict(tmp_path) -> None:
    pytest.importorskip("tensorflow")
    from pdm.api.app import create_app
    from pdm.inference.predictor import Predictor
    from pdm.models.hybrid import HybridLSTMAEXGBoost
    from pdm.training.train import _synthetic_demo_data

    x_w, y, x_f = _synthetic_demo_data(n=200, timesteps=32)
    m = HybridLSTMAEXGBoost()
    m.fit(x_w, y, x_features=x_f, ae_epochs=1)
    out = tmp_path / "hybrid"
    m.save(out)
    Predictor.instance().load_local(out)
    client = create_app().test_client()
    payload = {"asset_id": "X1", "timestamp": "2024-01-01T00:00:00Z",
               "window": {"vib_rms": [0.1] * 64, "vib_kurtosis": [3.0] * 64, "bearing_temp": [60.0] * 64, "shaft_speed_rpm": [2000.0] * 64}}
    r = client.post("/v1/predict", json=payload)
    assert r.status_code == 200
