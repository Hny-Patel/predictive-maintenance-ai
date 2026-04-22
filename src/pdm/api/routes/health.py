"""Liveness and readiness probes."""
from __future__ import annotations

from flask import Blueprint, jsonify

from pdm.inference.predictor import Predictor

bp = Blueprint("health", __name__)


@bp.get("/health")
def health() -> tuple:
    return jsonify(status="ok", version="0.1.0"), 200


@bp.get("/ready")
def ready() -> tuple:
    if Predictor.instance().ready:
        return jsonify(status="ready"), 200
    return jsonify(status="model_not_loaded"), 503
