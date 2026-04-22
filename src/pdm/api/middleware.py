"""Request-ID + timing + structured access logging middleware."""
from __future__ import annotations

import time
from typing import Any

from flask import Flask, g, request

from pdm.config.logging_config import get_logger, log_extra, set_correlation_id
from pdm.monitoring.metrics import predict_latency_seconds, predict_requests_total

_log = get_logger("pdm.api.access")


def register(app: Flask) -> None:
    @app.before_request
    def _start() -> None:
        cid = request.headers.get("X-Request-ID") or set_correlation_id()
        set_correlation_id(cid)
        g.start_time = time.perf_counter()
        g.request_id = cid

    @app.after_request
    def _end(response: Any) -> Any:
        elapsed = time.perf_counter() - getattr(g, "start_time", time.perf_counter())
        response.headers["X-Request-ID"] = getattr(g, "request_id", "-")
        if request.path.startswith("/v1/predict"):
            predict_latency_seconds.observe(elapsed)
            predict_requests_total.labels(status=str(response.status_code)).inc()
        _log.info(
            "access",
            **log_extra(
                method=request.method,
                path=request.path,
                status=response.status_code,
                elapsed_ms=round(elapsed * 1000, 2),
            ),
        )
        return response
