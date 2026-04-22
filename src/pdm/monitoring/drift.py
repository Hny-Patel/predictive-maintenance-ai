"""Drift metrics: PSI, KL divergence, KS test."""
from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp


def population_stability_index(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI: standard banking risk-monitoring metric."""
    edges = np.histogram_bin_edges(expected, bins=bins)
    e_hist, _ = np.histogram(expected, bins=edges)
    a_hist, _ = np.histogram(actual, bins=edges)
    e = np.where(e_hist == 0, 1e-9, e_hist / max(e_hist.sum(), 1))
    a = np.where(a_hist == 0, 1e-9, a_hist / max(a_hist.sum(), 1))
    return float(np.sum((a - e) * np.log(a / e)))


def kl_divergence(expected: np.ndarray, actual: np.ndarray, bins: int = 30) -> float:
    edges = np.histogram_bin_edges(expected, bins=bins)
    e, _ = np.histogram(expected, bins=edges, density=True)
    a, _ = np.histogram(actual, bins=edges, density=True)
    e = np.where(e == 0, 1e-9, e); a = np.where(a == 0, 1e-9, a)
    return float(np.sum(a * np.log(a / e)))


def ks_pvalue(expected: np.ndarray, actual: np.ndarray) -> float:
    return float(ks_2samp(expected, actual).pvalue)
