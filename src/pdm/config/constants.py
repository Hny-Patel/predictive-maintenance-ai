"""Domain constants. No magic numbers in business logic — import from here."""
from __future__ import annotations

# Sampling
IMS_SAMPLE_RATE_HZ: int = 20_000
RESAMPLE_TARGET_HZ: int = 1
WINDOW_LENGTH_SAMPLES: int = 1024  # ~51 ms at 20 kHz

# Bearing geometry (Rexnord ZA-2115, IMS bearings)
BEARING_PITCH_DIAMETER_MM: float = 71.501
BEARING_ROLLER_DIAMETER_MM: float = 8.407
BEARING_ROLLER_COUNT: int = 16
BEARING_CONTACT_ANGLE_RAD: float = 0.0  # deep groove

# Modeling
FAILURE_HORIZONS_HOURS: tuple[int, ...] = (24, 72)
DEFAULT_RANDOM_SEED: int = 42

# Alert thresholds (probability of failure within 24 h)
ALERT_LEVELS: dict[str, float] = {
    "normal": 0.0,
    "info": 0.30,
    "warning": 0.55,
    "critical": 0.80,
}

# Explainability
SHAP_TOP_N_FEATURES: int = 5

# Feature names for the hybrid model's XGBoost stage.
# Order must match: [ae_reconstruction_error, then 3 stats per channel in _window_to_arrays order]
HYBRID_FEATURE_NAMES: list[str] = [
    "ae_reconstruction_error",
    "vib_rms_mean",
    "vib_rms_std",
    "vib_rms_range",
    "vib_kurtosis_mean",
    "vib_kurtosis_std",
    "vib_kurtosis_range",
    "bearing_temp_mean",
    "bearing_temp_std",
    "bearing_temp_range",
    "shaft_speed_rpm_mean",
    "shaft_speed_rpm_std",
    "shaft_speed_rpm_range",
]
