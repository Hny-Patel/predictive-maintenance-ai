"""Structured JSON logging with correlation-ID propagation.

Use ``get_logger(__name__)`` everywhere; never call ``print``. Correlation IDs
are stored in a context var and added to every log record by ``CorrelationFilter``.
"""
from __future__ import annotations

import contextvars
import logging
import logging.config
import sys
import uuid
from typing import Any

from pythonjsonlogger import jsonlogger

from pdm.config.settings import get_settings

_correlation_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "correlation_id", default=None
)

_CONFIGURED = False


def set_correlation_id(value: str | None = None) -> str:
    """Set (or generate) the correlation ID for the current context."""
    cid = value or uuid.uuid4().hex[:12]
    _correlation_id.set(cid)
    return cid


def get_correlation_id() -> str | None:
    """Return the current correlation ID, if any."""
    return _correlation_id.get()


class CorrelationFilter(logging.Filter):
    """Inject correlation_id into every record."""

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003
        record.correlation_id = get_correlation_id() or "-"
        return True


def configure_logging() -> None:
    """Configure root logging once. Safe to call multiple times."""
    global _CONFIGURED
    if _CONFIGURED:
        return

    settings = get_settings()
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(CorrelationFilter())

    if settings.log_format == "json":
        formatter: logging.Formatter = jsonlogger.JsonFormatter(
            "%(asctime)s %(levelname)s %(name)s %(correlation_id)s %(message)s",
            rename_fields={"levelname": "level", "asctime": "ts", "name": "logger"},
        )
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s [%(correlation_id)s] %(name)s - %(message)s"
        )

    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(settings.log_level)

    # Quiet noisy third-party loggers
    for noisy in ("urllib3", "botocore", "s3transfer", "werkzeug"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Return a configured logger."""
    configure_logging()
    return logging.getLogger(name)


def log_extra(**fields: Any) -> dict[str, Any]:
    """Helper to emit structured key/value pairs with a log call."""
    return {"extra": fields}
