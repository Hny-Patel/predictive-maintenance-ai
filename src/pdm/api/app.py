"""Flask application factory."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
from flask_swagger_ui import get_swaggerui_blueprint

from pdm.api import middleware
from pdm.api.routes import health_bp, metrics_bp, predict_bp
from pdm.config.logging_config import configure_logging, get_logger
from pdm.config.settings import get_settings
from pdm.inference.predictor import Predictor
from pdm.utils.exceptions import PDMException

_log = get_logger(__name__)


def _register_error_handlers(app: Flask) -> None:
    @app.errorhandler(PDMException)
    def _on_domain(exc: PDMException) -> tuple:
        from flask import g
        body = {
            "type": exc.problem_type,
            "title": exc.message,
            "status": exc.http_status,
            "detail": exc.detail,
            "request_id": getattr(g, "request_id", None),
        }
        return jsonify(body), exc.http_status

    @app.errorhandler(404)
    def _on_404(_: Any) -> tuple:
        return jsonify(type="https://pdm/errors/not-found", title="Not Found", status=404), 404

    @app.errorhandler(500)
    def _on_500(exc: Any) -> tuple:
        _log.exception("unhandled_exception: %s", exc)
        return jsonify(type="https://pdm/errors/internal", title="Internal Server Error", status=500), 500


def create_app() -> Flask:
    configure_logging()
    settings = get_settings()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = settings.api_max_content_length
    CORS(app, origins=settings.api_cors_origins.split(","))

    middleware.register(app)
    app.register_blueprint(health_bp)
    app.register_blueprint(predict_bp)
    app.register_blueprint(metrics_bp)
    _register_error_handlers(app)

    # Swagger UI
    swagger_bp = get_swaggerui_blueprint("/docs", "/openapi.yaml", config={"app_name": "Predictive Maintenance API"})
    app.register_blueprint(swagger_bp, url_prefix="/docs")

    @app.get("/openapi.yaml")
    def _spec() -> Any:
        spec_path = Path(__file__).resolve().parents[3] / "docs"
        return send_from_directory(spec_path, "openapi.yaml")

    # Best-effort model load on boot. Failure is non-fatal so /health stays green.
    artifact = os.environ.get("PDM_MODEL_PATH", "artifacts/hybrid")
    try:
        Predictor.instance().load_local(artifact)
    except Exception as exc:  # pragma: no cover
        _log.warning("model_load_skipped: %s", exc)

    return app


app = create_app() if os.environ.get("PDM_EAGER_APP") == "1" else None
