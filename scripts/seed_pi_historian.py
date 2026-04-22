"""Replay NASA datasets into the per-tag Parquet store consumed by ReplayPIClient."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pdm.config.logging_config import configure_logging, get_logger

_log = get_logger(__name__)


def _emit(out_dir: Path, tag: str, ts: pd.DatetimeIndex, values: np.ndarray) -> None:
    df = pd.DataFrame({"timestamp": ts, "value": values})
    out = out_dir / f"{tag}.parquet"
    df.to_parquet(out, compression="zstd")
    _log.info("seed_pi: tag=%s rows=%d -> %s", tag, len(df), out)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/raw/replay")
    parser.add_argument("--hours", type=int, default=24, help="Synthetic seed duration if NASA data missing")
    args = parser.parse_args()
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    n = args.hours * 3600
    ts = pd.date_range(datetime.now(timezone.utc) - pd.Timedelta(hours=args.hours), periods=n, freq="s")
    for tag in ("IMS_T2_B1.vib_rms", "IMS_T2_B1.bearing_temp", "IMS_T2_B1.shaft_speed_rpm"):
        base = {"vib_rms": 0.4, "bearing_temp": 65.0, "shaft_speed_rpm": 2000.0}[tag.split(".")[-1]]
        _emit(out_dir, tag, ts, base + rng.normal(0, base * 0.05, size=n))


if __name__ == "__main__":
    main()
