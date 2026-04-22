"""Parquet-backed feature store. Partitioned by ``asset_id`` and ``date``."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from pdm.config.logging_config import get_logger, log_extra

_log = get_logger(__name__)


class FeatureStore:
    """Minimal local feature store. Swap for Feast / Tecton in production."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def write(self, df: pd.DataFrame, asset_id: str) -> Path:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("Feature frame must have DatetimeIndex")
        path = self.root / f"asset_id={asset_id}"
        path.mkdir(parents=True, exist_ok=True)
        date = df.index[0].strftime("%Y-%m-%d")
        out = path / f"date={date}.parquet"
        df.to_parquet(out, compression="zstd")
        _log.info("feature_store_write", **log_extra(asset_id=asset_id, rows=len(df), path=str(out)))
        return out

    def read(self, asset_id: str) -> pd.DataFrame:
        path = self.root / f"asset_id={asset_id}"
        if not path.exists():
            raise FileNotFoundError(f"No features for asset {asset_id}")
        return pd.concat([pd.read_parquet(p) for p in sorted(path.glob("date=*.parquet"))])
