"""Abstract :class:`Model` interface used by the training and inference layers."""
from __future__ import annotations

import abc
from pathlib import Path
from typing import Any

import numpy as np


class Model(abc.ABC):
    """All production models implement this contract."""

    name: str = "base"

    @abc.abstractmethod
    def fit(self, x: np.ndarray, y: np.ndarray | None = None, **kwargs: Any) -> "Model":
        """Train the model in-place; return ``self`` for chaining."""

    @abc.abstractmethod
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return failure probability in [0, 1]; shape (n_samples,)."""

    @abc.abstractmethod
    def save(self, path: str | Path) -> None: ...

    @classmethod
    @abc.abstractmethod
    def load(cls, path: str | Path) -> "Model": ...
