"""Lightweight alert dispatcher (logs + webhook stub)."""
from __future__ import annotations

from typing import Any

import requests

from pdm.config.logging_config import get_logger, log_extra

_log = get_logger(__name__)


def emit_alert(payload: dict[str, Any], webhook_url: str | None = None, timeout: float = 3.0) -> None:
    _log.warning("alert", **log_extra(**payload))
    if not webhook_url:
        return
    try:
        requests.post(webhook_url, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        _log.error("alert_webhook_failed: %s", exc)
