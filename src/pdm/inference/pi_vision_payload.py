"""Format predictions as PI Vision-compatible alert payloads."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def to_pi_vision_alert(asset_id: str, prediction: dict[str, Any]) -> dict[str, Any]:
    """Shape a prediction into the alert envelope a PI Vision symbol expects."""
    return {
        "Source": "pdm-hybrid",
        "AssetID": asset_id,
        "Timestamp": datetime.now(timezone.utc).isoformat(),
        "Severity": prediction["alert_level"].upper(),
        "Probability24h": prediction["failure_probability_24h"],
        "Probability72h": prediction["failure_probability_72h"],
        "AnomalyScore": prediction["anomaly_score"],
        "ModelVersion": prediction["model_version"],
        "RecommendedAction": _recommend(prediction["alert_level"]),
    }


def _recommend(level: str) -> str:
    return {
        "normal": "No action.",
        "info": "Monitor; review next inspection cycle.",
        "warning": "Schedule inspection within 7 days.",
        "critical": "Inspect within 24 hours; prepare standby unit.",
    }.get(level, "No action.")
