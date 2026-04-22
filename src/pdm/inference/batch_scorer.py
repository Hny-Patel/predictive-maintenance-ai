"""Batch scorer CLI: read a Parquet of feature rows, write scored Parquet."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pdm.config.logging_config import configure_logging, get_logger
from pdm.inference.predictor import Predictor

_log = get_logger(__name__)


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Parquet of feature rows")
    parser.add_argument("--windows", required=True, help="NPZ of windows; key='x'")
    parser.add_argument("--model", required=True, help="Path to saved hybrid model dir")
    parser.add_argument("--output", required=True, help="Output Parquet path")
    args = parser.parse_args()

    pred = Predictor.instance()
    pred.load_local(args.model)
    df = pd.read_parquet(args.input)
    windows = np.load(args.windows)["x"]

    if len(df) != len(windows):
        raise ValueError(f"Row count mismatch: features={len(df)}, windows={len(windows)}")

    feats = df.select_dtypes(include=[np.number]).to_numpy(dtype=np.float32)
    probs = []
    for i in range(len(df)):
        out = pred.predict(windows[i], feats[i])
        probs.append(out["failure_probability_24h"])
    df["failure_probability_24h"] = probs
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output)
    _log.info("batch_scoring_done rows=%d output=%s", len(df), args.output)


if __name__ == "__main__":
    main()
