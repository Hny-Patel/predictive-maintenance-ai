"""Load the NASA IMS bearing dataset into a tidy DataFrame.

Source: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/
Format: Each "file" is a 1-second snapshot at 20 kHz, ASCII columns per bearing.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from pdm.config.constants import IMS_SAMPLE_RATE_HZ
from pdm.config.logging_config import get_logger, log_extra
from pdm.utils.exceptions import DataValidationError

_log = get_logger(__name__)

# IMS test → number of vibration channels per snapshot
_TEST_CHANNELS: dict[str, int] = {"1st_test": 8, "2nd_test": 4, "3rd_test": 4}


def parse_filename_timestamp(name: str) -> datetime:
    """Filenames look like ``2003.10.22.12.06.24``."""
    try:
        return datetime.strptime(name, "%Y.%m.%d.%H.%M.%S")
    except ValueError as exc:
        raise DataValidationError(f"Bad IMS filename: {name}") from exc


def load_snapshot(path: Path, channels: int) -> pd.DataFrame:
    """Load one IMS ASCII snapshot. Returns shape (20000, channels)."""
    arr = np.loadtxt(path)
    if arr.ndim != 2 or arr.shape[1] != channels:
        raise DataValidationError(
            f"Snapshot {path.name} shape {arr.shape}, expected (*, {channels})"
        )
    cols = [f"ch{i + 1}" for i in range(channels)]
    return pd.DataFrame(arr, columns=cols)


def load_test(test_dir: Path) -> pd.DataFrame:
    """Load every snapshot in a test directory as a long DataFrame.

    Returns columns: ``timestamp``, ``sample_idx``, ``ch1..chN``.
    """
    test_name = test_dir.name
    channels = _TEST_CHANNELS.get(test_name)
    if channels is None:
        raise DataValidationError(f"Unknown IMS test directory: {test_name}")

    files = sorted(p for p in test_dir.iterdir() if p.is_file())
    _log.info("ims_load_start", **log_extra(test=test_name, files=len(files)))

    frames: list[pd.DataFrame] = []
    for f in files:
        ts = parse_filename_timestamp(f.name)
        snap = load_snapshot(f, channels)
        snap["timestamp"] = pd.to_datetime(ts, utc=True) + pd.to_timedelta(
            np.arange(IMS_SAMPLE_RATE_HZ) / IMS_SAMPLE_RATE_HZ, unit="s"
        )
        snap["sample_idx"] = np.arange(IMS_SAMPLE_RATE_HZ)
        frames.append(snap)

    out = pd.concat(frames, ignore_index=True)
    _log.info("ims_load_done", **log_extra(test=test_name, rows=len(out)))
    return out
