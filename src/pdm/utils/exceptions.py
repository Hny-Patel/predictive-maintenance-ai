"""Domain exceptions. Map to HTTP problem details in the API layer."""
from __future__ import annotations


class PDMException(Exception):
    """Base class for all project-specific errors."""

    http_status: int = 500
    problem_type: str = "https://pdm/errors/internal"

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail or message


class DataValidationError(PDMException):
    """Raised when input data fails schema validation."""

    http_status = 400
    problem_type = "https://pdm/errors/validation"


class PIHistorianError(PDMException):
    """Raised when the PI Historian client fails to fetch data."""

    http_status = 502
    problem_type = "https://pdm/errors/pi-historian"


class ModelLoadError(PDMException):
    """Raised when the production model cannot be loaded from the registry."""

    http_status = 503
    problem_type = "https://pdm/errors/model-load"


class ModelNotReadyError(PDMException):
    """Raised when /predict is hit before the model is loaded."""

    http_status = 503
    problem_type = "https://pdm/errors/model-not-ready"
