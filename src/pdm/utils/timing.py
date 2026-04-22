"""Timing helpers for instrumentation."""
from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import ContextDecorator
from functools import wraps
from typing import Any, ParamSpec, TypeVar

from pdm.config.logging_config import get_logger, log_extra

P = ParamSpec("P")
R = TypeVar("R")
_log = get_logger(__name__)


class Timer(ContextDecorator):
    """Context manager that records elapsed wall-clock seconds."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.elapsed_s: float = 0.0
        self._start: float = 0.0

    def __enter__(self) -> "Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc: Any) -> None:  # noqa: ANN401
        self.elapsed_s = time.perf_counter() - self._start
        _log.debug("timer", **log_extra(label=self.label, elapsed_s=round(self.elapsed_s, 6)))


def timed(label: str) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorator that times function execution and logs via the project logger."""

    def deco(fn: Callable[P, R]) -> Callable[P, R]:
        @wraps(fn)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
            with Timer(label):
                return fn(*args, **kwargs)

        return wrapper

    return deco
