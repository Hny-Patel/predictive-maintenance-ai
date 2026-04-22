"""Metric helpers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)


def evaluate_binary(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> dict[str, float]:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "precision": float(tp / (tp + fp + 1e-12)),
        "recall": float(tp / (tp + fn + 1e-12)),
        "fpr": float(fp / (fp + tn + 1e-12)),
        "threshold": float(threshold),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def recall_at_fpr(y_true: np.ndarray, y_score: np.ndarray, max_fpr: float = 0.05) -> float:
    """Recall at the largest threshold that keeps FPR <= ``max_fpr``."""
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    pos = float(y_true.sum()); neg = float(len(y_true) - pos)
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    fpr = fp / max(neg, 1.0)
    tpr = tp / max(pos, 1.0)
    idx = np.searchsorted(fpr, max_fpr, side="right") - 1
    return float(tpr[idx]) if idx >= 0 else 0.0
