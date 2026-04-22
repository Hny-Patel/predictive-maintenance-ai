"""Prediction endpoints."""
from __future__ import annotations

from typing import Any

import numpy as np
from flask import Blueprint, g, jsonify, request
from marshmallow import ValidationError

from pdm.api.schemas import BatchPredictRequestSchema, PredictRequestSchema
from pdm.config.logging_config import get_logger
from pdm.inference.predictor import Predictor
from pdm.monitoring.metrics import predict_probability
from pdm.utils.exceptions import DataValidationError

_log = get_logger(__name__)
bp = Blueprint("predict", __name__, url_prefix="/v1")


def _window_to_arrays(payload: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Build the (window, features) tensors expected by the hybrid model."""
    win = payload["window"]
    vib = np.asarray(win["vib_rms"], dtype=np.float32)
    timesteps = 64
    if vib.size < timesteps:
        raise DataValidationError(f"vib_rms must have >= {timesteps} samples, got {vib.size}")
    seq = vib[-timesteps:].reshape(timesteps, 1)
    # Lightweight engineered features for the demo: simple stats per channel
    def _stats(name: str) -> list[float]:
        a = np.asarray(win.get(name, []), dtype=np.float32)
        if a.size == 0:
            return [0.0, 0.0, 0.0]
        return [float(a.mean()), float(a.std()), float(a.max() - a.min())]
    feats = np.asarray(
        _stats("vib_rms") + _stats("vib_kurtosis") + _stats("bearing_temp") + _stats("shaft_speed_rpm"),
        dtype=np.float32,
    )
    return seq, feats


@bp.post("/predict")
def predict() -> tuple:
    try:
        payload = PredictRequestSchema().load(request.get_json(force=True))
    except ValidationError as exc:
        raise DataValidationError("Invalid request payload", detail=str(exc.messages)) from exc

    seq, feats = _window_to_arrays(payload)
    pred = Predictor.instance().predict(seq, feats)
    predict_probability.observe(pred["failure_probability_24h"])
    top_features = [
        {"name": name, "contribution": val}
        for name, val in pred.pop("feature_importance", {}).items()
    ]
    return jsonify(
        asset_id=payload["asset_id"],
        request_id=getattr(g, "request_id", None),
        explanation={"top_features": top_features},
        **pred,
    ), 200


@bp.post("/predict/batch")
def predict_batch() -> tuple:
    try:
        payload = BatchPredictRequestSchema().load(request.get_json(force=True))
    except ValidationError as exc:
        raise DataValidationError("Invalid request payload", detail=str(exc.messages)) from exc

    pred_svc = Predictor.instance()
    out = []
    for item in payload["windows"]:
        seq, feats = _window_to_arrays(item)
        pred = pred_svc.predict(seq, feats)
        predict_probability.observe(pred["failure_probability_24h"])
        out.append({"timestamp": item["timestamp"].isoformat(), **pred})
    return jsonify(asset_id=payload["asset_id"], predictions=out), 200
