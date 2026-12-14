"""Unit tests for lemon.feature_engineering on tiny hand-built prepared frames."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lemon import feature_engineering as fe  # noqa: E402

WEEKS = pd.date_range("2024-01-08", periods=100, freq="7D")
CFG = fe.FeatureConfig()


def make_frames(values=None, partial_weeks=(), null_weeks=()):
    """One store, one class/subclass/style.  values[i] = sales in week i."""
    v = np.arange(1, 101, dtype=float) if values is None else np.asarray(values, float)
    ms = pd.DataFrame(dict(
        series_id="S1_MS1", store_id="S1", master_style_id="MS1", subclass_id="SC1", class_id="C1",
        department_id="D1", division_id="V1", week_start_date=WEEKS, units_sold_original=v,
        target_available_flag=True, observation_status="OBSERVED_POSITIVE", correction_quality_flag="NOT_REQUIRED",
        adjusted_demand_units=v))
    for i in null_weeks:
        ms.loc[i, ["units_sold_original", "adjusted_demand_units", "target_available_flag", "observation_status"]] = [np.nan, np.nan, False, "NULL_SALES"]
    agg = lambda key, parents: pd.DataFrame({"store_id": "S1", key: key[0].upper() + "1", **{p: p[0].upper() + "1" for p in parents},
        "week_start_date": WEEKS, "observed_units": v, "adjusted_demand_units": v, "valid_child_count": 3,
        "expected_child_count": 3, "complete_actual_flag": True, "partial_total_flag": False})
    cl, sc = agg("class_id", ["department_id", "division_id"]), agg("subclass_id", ["class_id", "department_id", "division_id"])
    for i in partial_weeks:
        for d in (cl, sc):
            d.loc[i, ["complete_actual_flag", "partial_total_flag", "valid_child_count"]] = [False, True, 2]
    mf = pd.DataFrame(dict(forecast_origin=[WEEKS[60], WEEKS[80]]))
    reg = pd.DataFrame(dict(forecast_origin=[WEEKS[60], WEEKS[80]], store_id="S1", master_style_id="MS1", subclass_id="SC1",
                            eligibility_status="ELIGIBLE", min_training_feasible=True))
    return dict(**{"class": cl, "subclass": sc, "master_style": ms, "registry": reg, "manifest": mf})


def origins(frames):
    return list(frames["manifest"].forecast_origin)


def level(frames, lvl, cfg=CFG):
    return fe.run_level(frames, cfg, origins(frames), lvl)[0]


@pytest.mark.parametrize("lvl", ["class", "subclass", "master_style"])
def test_features_match_hand_calculation_and_calendar(lvl):
    fr = make_frames()
    f = level(fr, lvl)
    p = f[(f.row_type == "PREDICT") & (f.forecast_origin == WEEKS[80]) & (f.horizon == 53)].iloc[0]
    s = np.arange(1, 101, dtype=float)[: 81]
    assert p.rolling_mean_4 == s[-4:].mean() and p.rolling_mean_13 == s[-13:].mean()
    assert p.rolling_mean_52 == s[-52:].mean() and np.isclose(p.rolling_std_13, s[-13:].std(ddof=1))
    t = WEEKS[80] + pd.Timedelta(weeks=53)
    assert (p.target_week, p.target_week_of_year, p.target_month, p.target_quarter) == (t, t.isocalendar().week, t.month, t.quarter)


def test_horizons_and_row_types():
    f = level(make_frames(), "master_style")
    tr, pr = f[f.row_type == "TRAIN"], f[f.row_type == "PREDICT"]
    assert set(tr.horizon) == set(range(1, 66)) and set(pr.horizon) == set(range(53, 66))
    assert f.example_id.is_unique
    assert ((tr.feature_cutoff < tr.target_week) & (tr.target_week <= tr.forecast_origin)).all()
    assert (pr.feature_cutoff == pr.forecast_origin).all()
    assert ((f.target_week - f.feature_cutoff).dt.days == f.horizon * 7).all()


def test_52_week_mean_needs_only_13_valid_weeks():
    f = level(make_frames(), "class")
    p = f[(f.row_type == "PREDICT") & (f.forecast_origin == WEEKS[60]) & (f.horizon == 53)].iloc[0]
    assert not np.isnan(p.rolling_mean_52) and p.valid_obs_52 == 52
    early = f[(f.row_type == "TRAIN") & (f.feature_cutoff == WEEKS[11])].iloc[0]       # 12 valid weeks only
    assert np.isnan(early.rolling_mean_52) and early.feature_quality_flag == "INSUFFICIENT_HISTORY"


def test_nulls_not_zero_filled_and_excluded_from_training():
    f = level(make_frames(null_weeks=[30, 31]), "master_style")
    tr = f[f.row_type == "TRAIN"]
    assert not tr.target_week.isin([WEEKS[30], WEEKS[31]]).any()
    assert tr.target_units.notna().all() and (tr.target_complete_flag == 1).all()
    p = f[(f.row_type == "TRAIN") & (f.feature_cutoff == WEEKS[31])].iloc[0]           # window ends on a null week
    expected = np.mean([29.0, 30.0])                                                    # weeks 28,29 -> values 29,30
    assert np.isclose(p.rolling_mean_4, expected)


def test_partial_aggregate_totals_are_not_complete_targets_or_inputs():
    fr = make_frames(partial_weeks=[40])
    f = level(fr, "subclass")
    tr = f[f.row_type == "TRAIN"]
    assert not (tr.target_week == WEEKS[40]).any()
    ex = fe.build_level_features(fr, "subclass", CFG, origins(fr))[1]
    assert (ex.reason == "PARTIAL_TOTAL").any()
    r = f[(f.row_type == "TRAIN") & (f.feature_cutoff == WEEKS[40])].iloc[0]
    assert np.isclose(r.rolling_mean_4, np.mean([38.0, 39.0, 40.0])) and r.feature_quality_flag in ("MISSING_IN_WINDOW", "INSUFFICIENT_HISTORY")
    legacy = fe.FeatureConfig(rolling_input_policy="v3_legacy")
    g = level(fr, "subclass", legacy)
    r2 = g[(g.row_type == "TRAIN") & (g.feature_cutoff == WEEKS[40])].iloc[0]
    assert np.isclose(r2.rolling_mean_4, np.mean([38.0, 39.0, 40.0, 41.0]))


@pytest.mark.parametrize("o", [60, 80])
@pytest.mark.parametrize("lvl", ["class", "subclass", "master_style"])
def test_no_future_leakage(lvl, o):
    fr = make_frames()
    res = fe.leakage_replay(fr, CFG, origins(fr), WEEKS[o], lvl)
    assert res["predict_unchanged"] and res["train_unchanged"] and res["predict_rows"] > 0 and res["train_rows"] > 0


def test_origin_aware_master_style_scope_and_pending_selection():
    fr = make_frames()
    fr["registry"].loc[0, "eligibility_status"] = "NOT_ELIGIBLE"
    f = level(fr, "master_style")
    pr = f[f.row_type == "PREDICT"]
    assert set(pr.forecast_origin) == {WEEKS[80]}
    assert (f.direct_selection_status == "PENDING_CLIENT_SELECTION").all()
    sel = level(fr, "master_style", fe.FeatureConfig(direct_subclasses=("SC9",)))
    assert sel[sel.row_type == "PREDICT"].empty            # SC1 not in the selected list -> no direct candidates


def test_independent_recompute_agrees():
    fr = make_frames(values=np.random.default_rng(1).integers(1, 50, 100), null_weeks=[20])
    f = level(fr, "master_style")
    assert fe.independent_recompute(fr, CFG, "master_style", f, n=200)["mismatches"] == 0


def test_rerun_identical():
    fr = make_frames()
    a, b = level(fr, "class"), level(fr, "class")
    assert fe._fingerprint(a, a.columns) == fe._fingerprint(b, b.columns)


def test_output_dir_guard():
    with pytest.raises(ValueError):
        fe.run(fe.FeatureConfig(output_dir=fe.ROOT / "Data" / "processed" / "x"))
