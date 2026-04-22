import sys

import pytest


@pytest.mark.integration
def test_training_smoke(tmp_path, monkeypatch) -> None:
    pytest.importorskip("tensorflow")
    monkeypatch.setattr(sys, "argv", ["pdm-train", "--config", "configs/training/default.yaml", "--demo", "--output", str(tmp_path / "hybrid")])
    from pdm.training.train import main
    main()
    assert (tmp_path / "hybrid" / "ae.keras").exists()
    assert (tmp_path / "hybrid" / "xgb.json").exists()
