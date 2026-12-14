"""Unit tests for the formulas in lemon.model_selection (no model training)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lemon import model_selection as ms  # noqa: E402

WEEKS = pd.date_range("2024-01-08", periods=160, freq="7D")


def test_seasonal_baselines_use_only_history_up_to_origin():
    y = pd.Series(np.arange(160, dtype=float), index=WEEKS)
    origin = WEEKS[90]
    targets = pd.DatetimeIndex([origin + pd.Timedelta(weeks=h) for h in (53, 65)])
    m0, m1 = ms.seasonal_baselines(y, origin, targets)
    assert list(m0) == [90 + 53 - 104, 90 + 65 - 104]                        # T - 728 days
    assert np.isclose(m1[0], np.mean([38, 39, 40, 90]))                       # k=2 triple + (k=1, j=-1) = the origin week itself, h=53 only
    y2 = y.copy(); y2[y2.index > origin] += 1000                              # future values must not matter
    assert all(np.array_equal(a, b, equal_nan=True) for a, b in zip((m0, m1), ms.seasonal_baselines(y2, origin, targets)))


def test_missing_history_is_not_zero_filled():
    y = pd.Series(np.arange(160, dtype=float), index=WEEKS); y.iloc[39] = np.nan
    m0, m1 = ms.seasonal_baselines(y, WEEKS[90], pd.DatetimeIndex([WEEKS[90 + 53]]))
    assert np.isnan(m0[0]) and np.isclose(m1[0], np.mean([38, 40, 90]))


def test_metrics():
    m = ms.metrics([10, 20, 0, 30], [12, 18, 1, 30])
    assert np.isclose(m["seasonal_wape"], abs(61 - 60) / 60) and np.isclose(m["weekly_wape"], 5 / 60)
    assert np.isclose(m["bias_units"], 1) and np.isclose(m["mae"], 1.25) and np.isclose(m["rmse"], np.sqrt(9 / 4))
    assert np.isclose(m["mape_nonzero"], np.mean([0.2, 0.1, 0.0])) and m["coverage"] == 1.0
