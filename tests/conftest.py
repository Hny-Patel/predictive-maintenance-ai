"""Shared pytest fixtures."""
from __future__ import annotations

import numpy as np
import pytest

from pdm.config.constants import DEFAULT_RANDOM_SEED


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(DEFAULT_RANDOM_SEED)


@pytest.fixture
def healthy_signal(rng: np.random.Generator) -> np.ndarray:
    return rng.normal(0, 0.5, size=20_000).astype(np.float32)


@pytest.fixture
def faulty_signal(rng: np.random.Generator) -> np.ndarray:
    t = np.linspace(0, 1, 20_000)
    return (0.5 * np.sin(2 * np.pi * 236 * t) + rng.normal(0, 0.5, 20_000)).astype(np.float32)
