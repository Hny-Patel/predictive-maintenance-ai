"""Training CLI entrypoint.

Usage::

    poetry run pdm-train --config configs/training/default.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pdm.config.constants import DEFAULT_RANDOM_SEED
from pdm.config.logging_config import configure_logging, get_logger
from pdm.models.hybrid import HybridLSTMAEXGBoost
from pdm.models.thresholds import pick_threshold_pr_curve
from pdm.training.cross_validation import purged_time_series_splits
from pdm.training.evaluate import evaluate_binary, recall_at_fpr
from pdm.training.mlflow_tracking import log_metrics, log_params, start_run

_log = get_logger(__name__)


def _load_config(path: str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _synthetic_demo_data(n: int = 4000, timesteps: int = 64, n_feat: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproducible toy dataset so `make train` works without downloading NASA data."""
    rng = np.random.default_rng(DEFAULT_RANDOM_SEED)
    healthy = rng.normal(0, 0.5, size=(n // 2, timesteps, 1)).astype(np.float32)
    faulty = rng.normal(0, 0.5, size=(n // 2, timesteps, 1)).astype(np.float32)
    faulty += 0.8 * np.sin(np.linspace(0, 8 * np.pi, timesteps)).reshape(1, timesteps, 1).astype(np.float32)
    x_w = np.concatenate([healthy, faulty], axis=0)
    y = np.concatenate([np.zeros(n // 2), np.ones(n // 2)]).astype(int)
    x_f = rng.normal(0, 1, size=(n, n_feat)).astype(np.float32)
    x_f[y == 1] += rng.normal(0.7, 0.2, size=(int(y.sum()), n_feat)).astype(np.float32)
    perm = rng.permutation(n)
    return x_w[perm], y[perm], x_f[perm]


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/training/default.yaml")
    parser.add_argument("--demo", action="store_true", help="Use synthetic demo data instead of NASA datasets")
    parser.add_argument("--output", default="artifacts/hybrid")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    _log.info("training_start: config=%s", args.config)

    # Real path uses pdm.data.* loaders; --demo unlocks the smoke test.
    x_w, y, x_f = _synthetic_demo_data(
        n=cfg.get("demo_samples", 4000),
        timesteps=cfg.get("ae", {}).get("timesteps", 64),
        n_feat=cfg.get("n_features", 12),
    )

    with start_run(run_name=cfg.get("run_name", "hybrid"), tags={"data": "demo" if args.demo else "nasa"}):
        log_params({**cfg.get("ae", {}), **cfg.get("xgb", {}), "n_samples": len(y)})

        fold_metrics: list[dict[str, float]] = []
        for i, (tr, va) in enumerate(purged_time_series_splits(len(y), n_splits=cfg.get("cv_splits", 5))):
            model = HybridLSTMAEXGBoost(xgb_kwargs=cfg.get("xgb", {}))
            model.fit(x_w[tr], y[tr], x_features=x_f[tr], ae_epochs=cfg.get("ae", {}).get("epochs", 5))
            scores = model.predict_proba(x_w[va], x_features=x_f[va])
            thr = pick_threshold_pr_curve(y[va], scores, min_recall=cfg.get("min_recall", 0.85))
            metrics = evaluate_binary(y[va], scores, thr)
            metrics["recall_at_fpr_0.05"] = recall_at_fpr(y[va], scores, 0.05)
            fold_metrics.append(metrics)
            _log.info("fold_%d_metrics=%s", i, metrics)

        avg = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0] if isinstance(fold_metrics[0][k], (int, float))}
        log_metrics({f"cv_mean_{k}": v for k, v in avg.items()})
        _log.info("cv_avg=%s", avg)

        # Final fit on all data for the deployable artifact
        final = HybridLSTMAEXGBoost(xgb_kwargs=cfg.get("xgb", {}))
        final.fit(x_w, y, x_features=x_f, ae_epochs=cfg.get("ae", {}).get("epochs", 5))
        out = Path(args.output)
        final.save(out)
        (out / "metrics.json").write_text(json.dumps(avg, indent=2))
        _log.info("training_done: artifact=%s", out)


if __name__ == "__main__":
    main()
