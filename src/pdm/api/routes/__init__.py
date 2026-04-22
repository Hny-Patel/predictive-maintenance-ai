"""HTTP routes."""
from pdm.api.routes.health import bp as health_bp
from pdm.api.routes.metrics import bp as metrics_bp
from pdm.api.routes.predict import bp as predict_bp

__all__ = ["health_bp", "predict_bp", "metrics_bp"]
