"""Operating-point selection from a precision-recall curve."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve


def pick_threshold_pr_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    min_recall: float = 0.85,
) -> float:
    """Lowest threshold whose recall meets ``min_recall``; falls back to argmax F1."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    # thresholds has len(precision) - 1
    eligible = np.where(recall[:-1] >= min_recall)[0]
    if eligible.size:
        # among those, pick highest precision → highest threshold
        idx = eligible[np.argmax(precision[eligible])]
        return float(thresholds[idx])
    f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    return float(thresholds[int(np.argmax(f1))])
