"""FFT-based spectral features for vibration signals.

Includes bearing characteristic frequencies (BPFO, BPFI, BSF, FTF) for
the Rexnord ZA-2115 used in the IMS dataset.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.signal import welch

from pdm.config.constants import (
    BEARING_CONTACT_ANGLE_RAD,
    BEARING_PITCH_DIAMETER_MM,
    BEARING_ROLLER_COUNT,
    BEARING_ROLLER_DIAMETER_MM,
    IMS_SAMPLE_RATE_HZ,
)


def bearing_fault_frequencies(shaft_speed_rpm: float) -> dict[str, float]:
    """Return {BPFO, BPFI, BSF, FTF} for the configured bearing geometry."""
    fr = shaft_speed_rpm / 60.0
    n = BEARING_ROLLER_COUNT
    bd = BEARING_ROLLER_DIAMETER_MM
    pd_ = BEARING_PITCH_DIAMETER_MM
    cos_a = math.cos(BEARING_CONTACT_ANGLE_RAD)
    bpfo = (n / 2.0) * fr * (1.0 - (bd / pd_) * cos_a)
    bpfi = (n / 2.0) * fr * (1.0 + (bd / pd_) * cos_a)
    bsf = (pd_ / (2.0 * bd)) * fr * (1.0 - ((bd / pd_) * cos_a) ** 2)
    ftf = 0.5 * fr * (1.0 - (bd / pd_) * cos_a)
    return {"BPFO": bpfo, "BPFI": bpfi, "BSF": bsf, "FTF": ftf}


def spectral_band_energies(
    signal: np.ndarray,
    fs: int = IMS_SAMPLE_RATE_HZ,
    bands_hz: tuple[tuple[float, float], ...] = ((0, 100), (100, 500), (500, 2000), (2000, 5000)),
) -> dict[str, float]:
    """PSD band energies via Welch."""
    if signal.size < 64:
        return {f"band_{lo}_{hi}": 0.0 for lo, hi in bands_hz}
    f, pxx = welch(signal, fs=fs, nperseg=min(1024, signal.size))
    out: dict[str, float] = {}
    for lo, hi in bands_hz:
        mask = (f >= lo) & (f < hi)
        out[f"band_{lo}_{hi}"] = float(getattr(np, "trapezoid", np.trapz)(pxx[mask], f[mask])) if mask.any() else 0.0
    return out


def bearing_band_energy(
    signal: np.ndarray,
    shaft_speed_rpm: float,
    fs: int = IMS_SAMPLE_RATE_HZ,
    bandwidth_hz: float = 5.0,
) -> dict[str, float]:
    """Energy in narrow bands around BPFO/BPFI/BSF/FTF."""
    freqs = bearing_fault_frequencies(shaft_speed_rpm)
    if signal.size < 64:
        return {f"bearing_{k}": 0.0 for k in freqs}
    f, pxx = welch(signal, fs=fs, nperseg=min(1024, signal.size))
    out: dict[str, float] = {}
    for name, fc in freqs.items():
        mask = (f >= fc - bandwidth_hz) & (f <= fc + bandwidth_hz)
        out[f"bearing_{name}"] = float(getattr(np, "trapezoid", np.trapz)(pxx[mask], f[mask])) if mask.any() else 0.0
    return out


def aggregate_spectral_features(
    df: pd.DataFrame,
    signal_col: str = "vib_rms",
    speed_col: str = "shaft_speed_rpm",
) -> pd.DataFrame:
    """Apply band energies + bearing energies row-wise (using per-row signal arrays)."""
    rows: list[dict[str, float]] = []
    for _, r in df.iterrows():
        sig = np.asarray(r[signal_col], dtype=np.float64) if hasattr(r[signal_col], "__len__") else np.array([r[signal_col]])
        speed = float(r.get(speed_col, 2000.0) or 2000.0)
        rows.append({**spectral_band_energies(sig), **bearing_band_energy(sig, speed)})
    return pd.DataFrame(rows, index=df.index).astype(np.float32)
