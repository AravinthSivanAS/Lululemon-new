"""Tests for diagnostics.yoy_growth (calendar alignment, missing data, denominators, leakage, determinism)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lemon import diagnostics as dg  # noqa: E402

WEEKS = pd.date_range("2024-01-08", periods=120, freq="7D")


def series(f=lambda i: 100.0 + i):
    return pd.Series([f(i) for i in range(len(WEEKS))], index=WEEKS)


def test_window_alignment_and_value():
    o = WEEKS[90]
    s = series(lambda i: 100.0 if i <= 64 else 150.0)       # prior window = weeks 13..38, recent = weeks 65..90
    g = dg.yoy_growth(s, o, WEEKS)
    assert g["n_pairs"] == 26 and g["quality"] == "FULL" and np.isclose(g["yoy_growth"], 0.5)
    assert g["recent_26w_units"] == 26 * 150 and g["prior_year_26w_units"] == 26 * 100


def test_insufficient_history_and_no_imputation():
    g = dg.yoy_growth(series(), WEEKS[60], WEEKS)           # needs origin index >= 77
    assert g["quality"] == "UNAVAILABLE" and g["reason"] == "INSUFFICIENT_HISTORY" and np.isnan(g["yoy_growth"])


def test_missing_weeks_use_pairs_only():
    s = series(lambda i: 100.0); s.iloc[[70, 71, 20]] = np.nan          # one prior-window and two recent-window gaps
    g = dg.yoy_growth(s, WEEKS[90], WEEKS)
    assert g["n_pairs"] == 23 and g["quality"] == "PARTIAL" and np.isclose(g["yoy_growth"], 0.0)
    s.iloc[65:80] = np.nan                                          # too few pairs -> unavailable, not zero-filled
    g = dg.yoy_growth(s, WEEKS[90], WEEKS)
    assert g["reason"] == "INSUFFICIENT_VALID_PAIRS" and np.isnan(g["yoy_growth"])


def test_zero_denominator():
    s = series(lambda i: 0.0 if i < 65 else 5.0)
    g = dg.yoy_growth(s, WEEKS[90], WEEKS)
    assert g["reason"] == "ZERO_OR_NEGATIVE_PRIOR" and np.isnan(g["yoy_growth"])


def test_partial_totals_are_missing_inputs():
    from lemon import model_selection as ms
    d = pd.DataFrame(dict(store_id="S", class_id="C", week_start_date=WEEKS, observed_units=100.0, complete_actual_flag=True))
    d.loc[75, "complete_actual_flag"] = False; d.loc[75, "observed_units"] = 40.0     # partial total
    v = ms.series_values({"class": d}, "class", "S|C")
    assert np.isnan(v.iloc[75]) and dg.yoy_growth(v, WEEKS[90], WEEKS)["n_pairs"] == 25


def test_no_future_leakage_and_deterministic():
    o = WEEKS[90]; s = series(); a = dg.yoy_growth(s, o, WEEKS)
    s2 = s.copy(); s2[s2.index > o] = s2[s2.index > o] * 9 + 5
    assert a == dg.yoy_growth(s2, o, WEEKS) == dg.yoy_growth(s, o, WEEKS)
