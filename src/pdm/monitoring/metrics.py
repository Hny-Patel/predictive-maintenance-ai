"""Prometheus metric registry shared across the API and workers."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REGISTRY_PREFIX = "pdm"

predict_requests_total = Counter(
    f"{REGISTRY_PREFIX}_predict_requests_total",
    "Total /v1/predict requests by status",
    labelnames=("status",),
)

predict_latency_seconds = Histogram(
    f"{REGISTRY_PREFIX}_predict_latency_seconds",
    "Latency of /v1/predict requests",
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
)

predict_probability = Histogram(
    f"{REGISTRY_PREFIX}_predict_probability",
    "Distribution of failure_probability_24h returned",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)

feature_psi = Gauge(
    f"{REGISTRY_PREFIX}_feature_psi",
    "Population Stability Index per feature vs training reference",
    labelnames=("feature",),
)

model_load_seconds = Gauge(
    f"{REGISTRY_PREFIX}_model_load_seconds",
    "Unix epoch seconds when the production model was last loaded",
)
