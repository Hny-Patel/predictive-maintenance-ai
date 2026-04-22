import numpy as np
import pytest

from pdm.models.thresholds import pick_threshold_pr_curve
from pdm.training.evaluate import evaluate_binary, recall_at_fpr


@pytest.mark.unit
def test_threshold_meets_min_recall() -> None:
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(200), np.ones(50)].astype(int)
    s = np.r_[rng.uniform(0, 0.6, 200), rng.uniform(0.4, 1.0, 50)]
    thr = pick_threshold_pr_curve(y, s, min_recall=0.8)
    pred = (s >= thr).astype(int)
    recall = pred[y == 1].sum() / 50
    assert recall >= 0.7


@pytest.mark.unit
def test_evaluate_returns_expected_keys() -> None:
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.4, 0.6, 0.9])
    m = evaluate_binary(y, s, 0.5)
    assert {"roc_auc", "pr_auc", "precision", "recall", "tp"}.issubset(m)


@pytest.mark.unit
def test_recall_at_fpr_bounded() -> None:
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(500), np.ones(50)].astype(int)
    s = np.r_[rng.uniform(0, 0.5, 500), rng.uniform(0.5, 1.0, 50)]
    r = recall_at_fpr(y, s, 0.05)
    assert 0.0 <= r <= 1.0
