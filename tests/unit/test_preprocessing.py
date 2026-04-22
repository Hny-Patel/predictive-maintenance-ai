import numpy as np
import pandas as pd
import pytest

from pdm.data.preprocessing.missing_data import forward_then_backward
from pdm.data.preprocessing.outlier_treatment import hampel_filter, iqr_clip


@pytest.mark.unit
def test_iqr_clip_bounds() -> None:
    s = pd.Series([1, 2, 3, 4, 5, 100])
    out = iqr_clip(s)
    assert out.max() < 100


@pytest.mark.unit
def test_hampel_filter_replaces_spike() -> None:
    s = pd.Series(np.r_[np.zeros(20), 100.0, np.zeros(20)])
    out = hampel_filter(s, window=9)
    assert out.iloc[20] < 50


@pytest.mark.unit
def test_forward_backward_fills_gaps() -> None:
    df = pd.DataFrame({"a": [1.0, np.nan, np.nan, 4.0]})
    out = forward_then_backward(df)
    assert not out["a"].isna().any()
