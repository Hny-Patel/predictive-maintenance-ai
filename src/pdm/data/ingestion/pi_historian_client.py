"""AVEVA PI Historian client abstraction.

Two implementations:

- :class:`ReplayPIClient` reads NASA IMS / C-MAPSS Parquet from disk.
- :class:`PIWebAPIClient` is a thin stub for the real PI Web API; the contract
  is identical so swapping backends is a one-line change driven by
  ``PI_HISTORIAN_BACKEND``.
"""
from __future__ import annotations

import abc
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from pdm.config.logging_config import get_logger, log_extra
from pdm.config.settings import get_settings
from pdm.utils.exceptions import PIHistorianError

if TYPE_CHECKING:
    from collections.abc import Iterable

_log = get_logger(__name__)


class PIHistorianClient(abc.ABC):
    """Abstract historian client. Concrete subclasses must implement
    :meth:`get_recorded`."""

    @abc.abstractmethod
    def get_recorded(
        self,
        tag: str,
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        """Return a DataFrame indexed by UTC timestamp with one ``value`` column."""

    def get_many(
        self,
        tags: "Iterable[str]",
        start: datetime,
        end: datetime,
    ) -> pd.DataFrame:
        """Default: serial fetch then outer-join on timestamp."""
        frames = {tag: self.get_recorded(tag, start, end)["value"].rename(tag) for tag in tags}
        return pd.concat(frames.values(), axis=1).sort_index()


class ReplayPIClient(PIHistorianClient):
    """Reads pre-materialized NASA Parquet shards keyed by tag.

    Layout::

        {data_dir}/replay/{tag}.parquet  -- columns: timestamp, value
    """

    def __init__(self, data_dir: str | Path | None = None) -> None:
        self.data_dir = Path(data_dir or get_settings().pi_replay_data_dir) / "replay"
        _log.info("replay_pi_client_init", **log_extra(data_dir=str(self.data_dir)))

    def get_recorded(self, tag: str, start: datetime, end: datetime) -> pd.DataFrame:
        path = self.data_dir / f"{tag}.parquet"
        if not path.exists():
            raise PIHistorianError(
                f"Tag '{tag}' not found in replay store",
                detail=f"Expected file: {path}",
            )
        df = pd.read_parquet(path)
        if "timestamp" not in df.columns or "value" not in df.columns:
            raise PIHistorianError(
                f"Replay parquet for '{tag}' missing required columns",
                detail="Expected columns: timestamp, value",
            )
        df = df.assign(timestamp=pd.to_datetime(df["timestamp"], utc=True)).set_index("timestamp")
        return df.loc[(df.index >= start) & (df.index <= end), ["value"]]


class PIWebAPIClient(PIHistorianClient):  # pragma: no cover - networked stub
    """Production client for AVEVA PI Web API.

    Implementation hits ``GET /piwebapi/streams/{webId}/recorded`` with
    bearer auth. Kept as a structural stub for the public repo.
    """

    def __init__(self) -> None:
        s = get_settings()
        if not s.pi_webapi_url:
            raise PIHistorianError("PI_WEBAPI_URL not configured")
        self.base_url = s.pi_webapi_url.rstrip("/")
        self._auth = (s.pi_webapi_username, s.pi_webapi_password)

    def get_recorded(self, tag: str, start: datetime, end: datetime) -> pd.DataFrame:
        raise NotImplementedError(
            "PIWebAPIClient is a structural stub. Wire `requests` against "
            "/piwebapi/streams/{webId}/recorded in your fork."
        )


def build_client() -> PIHistorianClient:
    """Factory selecting the implementation based on settings."""
    backend = get_settings().pi_backend
    if backend == "replay":
        return ReplayPIClient()
    if backend == "piwebapi":
        return PIWebAPIClient()
    raise PIHistorianError(f"Unknown PI backend: {backend}")
