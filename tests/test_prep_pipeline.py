"""Lightweight tests for lemon.prep_pipeline. Unit tests use tiny hand-built frames; one integration test uses the real source.

Run:  py -m pytest tests -q
"""
import hashlib
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from lemon import prep_pipeline as pp  # noqa: E402

CFG = pp.PrepConfig()
START = pd.Timestamp("2024-01-01")  # a Monday


def make_source(styles: dict, n_weeks: int = 20) -> pd.DataFrame:
    """styles: id -> dict(launch=int, first=int, units={week: value or None}, stock={week: dict(overrides)}, promo={weeks})."""
    rows = []
    for sid, sp in styles.items():
        for w in range(sp.get("first", sp.get("launch", 0)), n_weeks):
            r = dict(week_start_date=START + pd.Timedelta(weeks=w), store_id="ST01", master_style_id=sid, series_id=f"ST01_{sid}",
                     subclass_id=sp.get("sub", "SC01"), class_id="CL01", department_id="DP01", division_id="DV01",
                     launch_date=START + pd.Timedelta(weeks=sp.get("launch", 0)), store_open_date=START - pd.Timedelta(weeks=100),
                     eligibility_start_date=START + pd.Timedelta(weeks=sp.get("launch", 0)), eligibility_end_date=np.nan,
                     units_sold=sp.get("units", {}).get(w, 10), missing_data_flag=0, data_status="Observed", stockout_flag=0, stockout_days=0,
                     availability_pct=100.0, opening_inventory=50.0, received_inventory=0.0, closing_inventory=40.0,
                     product_eligible_flag=1, promotion_flag=1 if w in sp.get("promo", ()) else 0, holiday_flag=0)
            r.update(sp.get("stock", {}).get(w, {}))
            if r["units_sold"] is None:
                r.update(units_sold=np.nan, missing_data_flag=1, data_status="Missing", stockout_flag=np.nan, closing_inventory=np.nan)
            rows.append(r)
    return pd.DataFrame(rows)


def core(df, cfg=CFG):
    return pp.prepare_core(df, cfg)


def at(grid, sid, w):
    return grid[(grid.series_id == f"ST01_{sid}") & (grid.week_start_date == START + pd.Timedelta(weeks=w))].iloc[0]


# ---- 1. missing-observation classification -------------------------------------------------------------------
def test_observation_status_classification():
    df = make_source({"A": dict(launch=0), "B": dict(launch=6), "C": dict(launch=0, first=4),
                      "D": dict(launch=0, units={8: None}), "E": dict(launch=0, units={3: 0, 5: 0}, stock={5: dict(stockout_flag=1, stockout_days=7, availability_pct=0.0, opening_inventory=0.0)})})
    g = core(df)
    assert at(g, "A", 3).observation_status == "OBSERVED_POSITIVE"
    assert all(at(g, "B", w).observation_status == "PRE_LAUNCH" for w in range(6)) and at(g, "B", 6).observation_status == "OBSERVED_POSITIVE"
    assert all(at(g, "C", w).observation_status == "UNEXPLAINED_ABSENCE" for w in range(4))
    assert at(g, "D", 8).observation_status == "NULL_SALES"
    assert at(g, "E", 3).observation_status == "OBSERVED_ZERO" and at(g, "E", 5).observation_status == "STOCKOUT_ZERO"
    assert len(g) == 5 * 20 and not g.duplicated(["series_id", "week_start_date"]).any()
    assert (g.observation_status == "NOT_RANGED").sum() == 0       # no explicit evidence -> never assigned


# ---- 2. null treatment ----------------------------------------------------------------------------------------
def test_null_sales_preserved_not_zero_filled():
    g = core(make_source({"D": dict(launch=0, units={8: None, 9: None})}))
    r = at(g, "D", 8)
    assert np.isnan(r.units_sold_original) and not r.target_available_flag and r.treatment_status == "EXCLUDE_TARGET_NULL_PRESERVED"
    assert r.data_status == "Missing" and r.missing_data_flag == 1 and r.missing_run_weeks == 2
    assert np.isnan(r.adjusted_demand_units)                       # no invented value


# ---- 3. stockout correction -----------------------------------------------------------------------------------
def test_stockout_correction_rules():
    stock = {12: dict(stockout_flag=1, stockout_days=3, availability_pct=57.1), 13: dict(stockout_flag=1, stockout_days=7, availability_pct=0.0, opening_inventory=0.0),
             14: dict(stockout_flag=1, stockout_days=2, availability_pct=71.4), 2: dict(stockout_flag=1, stockout_days=3, availability_pct=57.1),
             15: dict(closing_inventory=0.0)}
    df = make_source({"S": dict(launch=0, units={12: 4, 13: 0, 14: 15, 2: 3}, stock=stock)})
    g = core(df)
    p = at(g, "S", 12)
    assert p.stockout_status == "CONFIRMED_PARTIAL_STOCKOUT" and p.estimated_lost_sales == 6 and p.adjusted_demand_units == 10
    assert p.correction_applied_flag and p.correction_provisional_flag and p.units_sold_original == 4     # original preserved
    f = at(g, "S", 13)
    assert f.stockout_status == "CONFIRMED_FULL_STOCKOUT" and f.estimated_lost_sales == 10             # constrained week 12 excluded from references
    assert at(g, "S", 14).estimated_lost_sales == 0 and not at(g, "S", 14).correction_applied_flag     # never negative
    early = at(g, "S", 2)
    assert early.correction_quality_flag == "INSUFFICIENT_COMPARABLE_HISTORY" and np.isnan(early.adjusted_demand_units)
    s = at(g, "S", 15)
    assert s.stockout_status == "SUSPECTED_STOCKOUT" and not s.correction_applied_flag and s.adjusted_demand_units == s.units_sold_original
    assert (g.estimated_lost_sales.dropna() >= 0).all()


def test_correction_uses_only_prior_weeks():
    stock = {12: dict(stockout_flag=1, stockout_days=3, availability_pct=57.1)}
    base = make_source({"S": dict(launch=0, units={12: 4}, stock=stock)})
    alt = base.copy()
    alt.loc[alt.week_start_date > START + pd.Timedelta(weeks=12), "units_sold"] = 999
    a, b = at(core(base), "S", 12), at(core(alt), "S", 12)
    assert a.estimated_lost_sales == b.estimated_lost_sales and a.adjusted_demand_units == b.adjusted_demand_units


def test_correction_matches_holiday_promotion_state():
    stock = {12: dict(stockout_flag=1, stockout_days=3, availability_pct=57.1)}
    df = make_source({"S": dict(launch=0, units={12: 4, **{w: 30 for w in range(0, 6)}}, stock=stock, promo={12, 0, 1, 2, 3, 4, 5})})
    r = at(core(df), "S", 12)       # promo week: only the 6 promo reference weeks (30 units) are comparable
    assert r.correction_reference_weeks == 6 and r.adjusted_demand_units == 30


# ---- 4. parent completeness -----------------------------------------------------------------------------------
def test_parent_completeness_and_propagation():
    g = core(make_source({"A": dict(launch=0), "B": dict(launch=6), "C": dict(launch=0, first=4)}))
    lv = pp.aggregate_hierarchy_with_completeness(g)
    sub = lv["subclass"].set_index("week_start_date")
    w0 = sub.loc[START]
    assert (w0.expected_child_count, w0.valid_child_count) == (2, 1) and w0.partial_total_flag and w0.completeness_pct == 50
    assert w0.observed_units == 10 and w0.defined_style_count == 3          # partial sum preserved, not scaled
    w4 = sub.loc[START + pd.Timedelta(weeks=4)]                                # B pre-launch, A and C valid
    assert (w4.expected_child_count, w4.valid_child_count) == (2, 2) and w4.complete_actual_flag and w4.styles_not_yet_active_flag
    w8 = sub.loc[START + pd.Timedelta(weeks=8)]
    assert w8.expected_child_count == 3 and w8.complete_actual_flag and w8.observed_units == 30
    cl = lv["class"].set_index("week_start_date")
    assert cl.loc[START].partial_total_flag and not cl.loc[START + pd.Timedelta(weeks=8)].partial_total_flag   # propagated
    for f in lv.values():
        assert (f.partial_total_flag == (f.valid_child_count < f.expected_child_count)).all()


# ---- 5. product age -------------------------------------------------------------------------------------------
def test_product_age_categories_are_separate_from_history():
    origin = pd.Timestamp("2025-01-06")
    ages = [25, 26, 51, 52, None, -3]
    launch = pd.Series([origin - pd.Timedelta(weeks=a) if a is not None else pd.NaT for a in ages])
    hist = pd.DataFrame({"valid_history_weeks": [10, 60, 60, 60, 0, 0], "missing_weeks": [0, 0, 5, 0, 0, 0]})
    out = pp.classify_product_lifecycle(launch, origin, hist, CFG)
    assert out.age_category.tolist() == ["NEW", "RECENTLY_ESTABLISHED", "RECENTLY_ESTABLISHED", "ESTABLISHED", "UNKNOWN", "NOT_YET_LAUNCHED"]
    assert out.history_class.tolist() == ["SHORT_HISTORY", "SUFFICIENT_HISTORY", "MISSING_HISTORY_AFFECTED", "SUFFICIENT_HISTORY", "NO_HISTORY_AT_ORIGIN", "NO_HISTORY_AT_ORIGIN"]


# ---- 6. eligibility and method assignment ---------------------------------------------------------------------
def _registry(cfg, n=70):
    df = make_source({"OLD": dict(launch=0), "NEW": dict(launch=n - 20), "NOHIST": dict(launch=n + 5), "SPARSE": dict(launch=0, units={w: 0 for w in range(0, 60, 2)})}, n_weeks=n + 10)
    g = core(df, cfg)
    o = START + pd.Timedelta(weeks=n - 1)
    sh = pp.calculate_historical_shares(g, o, cfg)
    return pp.evaluate_forecastability(g, o, sh, cfg).set_index("master_style_id")


def test_eligibility_is_configurable_and_method_assignment():
    r = _registry(CFG)
    assert r.loc["OLD", "eligibility_status"] == "ELIGIBLE" and r.loc["OLD", "method_assignment"] == "UNCONFIRMED"   # no client selection yet
    assert "VALID_HISTORY_BELOW_MIN" in r.loc["NEW", "failure_reasons"] and r.loc["NEW", "method_assignment"] == "SHARE_ALLOCATION"
    assert r.loc["NOHIST", "method_assignment"] == "OUT_OF_SCOPE"
    assert "GENUINE_ZERO_SHARE_ABOVE_MAX" in r.loc["SPARSE", "failure_reasons"]
    assert (_registry(replace(CFG, direct_subclasses=("SC01",))).loc["OLD", "method_assignment"] == "DIRECT_STYLE")
    assert _registry(replace(CFG, direct_subclasses=("SC99",))).loc["OLD", "method_assignment"] == "SHARE_ALLOCATION"   # eligible, but subclass not client-selected
    assert r.loc["NEW", "demand_class"] == "INSUFFICIENT_DATA"                                  # 20 weeks < min weeks to classify demand
    loose = _registry(replace(CFG, min_valid_history_weeks=10, min_weeks_for_demand_class=10))
    assert loose.loc["NEW", "eligibility_status"] == "ELIGIBLE"                                 # thresholds are configuration, not policy
    any_class = ("smooth", "erratic", "intermittent", "lumpy")
    assert _registry(replace(CFG, max_genuine_zero_share=0.9, allowed_demand_classes=any_class)).loc["SPARSE", "failure_reasons"] == ""


# ---- 7. historical shares -------------------------------------------------------------------------------------
def test_historical_shares_window_quality_and_no_equal_split():
    df = make_source({"A": dict(launch=0, units={w: 30 for w in range(80)}), "B": dict(launch=0, units={w: 10 for w in range(80)}), "Z": dict(launch=0, units={w: 0 for w in range(80)}),
                      "N": dict(launch=70), "Q": dict(launch=0, sub="SC02", units={w: 0 for w in range(80)})}, n_weeks=80)
    g = core(df)
    o = START + pd.Timedelta(weeks=60)
    s = pp.calculate_historical_shares(g, o, CFG).set_index("master_style_id")
    assert s.loc["A", "historical_share"] == pytest.approx(0.75) and s.loc["B", "historical_share"] == pytest.approx(0.25) and s.loc["Z", "historical_share"] == 0
    assert s.loc["A", "valid_history_weeks"] == 52 and s.loc["A", "window_end"] == o
    assert s.loc["N", "share_quality_flag"] == "NOT_LAUNCHED_AT_ORIGIN" and s.loc["N", "fallback_required_flag"] and np.isnan(s.loc["N", "historical_share"])
    assert s.loc["Q", "share_quality_flag"] == "ZERO_DENOMINATOR" and np.isnan(s.loc["Q", "historical_share"])   # no equal-share fallback
    assert s[s.subclass_id == "SC01"].historical_share.sum() == pytest.approx(1.0)
    assert (s.historical_share.dropna() >= 0).all()


# ---- 8. forecast-origin leakage prevention --------------------------------------------------------------------
def test_origin_outputs_do_not_see_the_future():
    base = make_source({"A": dict(launch=0), "B": dict(launch=0, units={w: 5 for w in range(80)}), "C": dict(launch=0, first=8)}, n_weeks=80)
    o = START + pd.Timedelta(weeks=60)
    pert = pp._perturb_future(base, o)
    g1, g2 = core(base), core(pert)
    s1, s2 = pp.calculate_historical_shares(g1, o, CFG), pp.calculate_historical_shares(g2, o, CFG)
    pd.testing.assert_frame_equal(s1, s2)
    pd.testing.assert_frame_equal(pp.evaluate_forecastability(g1, o, s1, CFG), pp.evaluate_forecastability(g2, o, s2, CFG))
    assert not s1.equals(pp.calculate_historical_shares(g1, o + pd.Timedelta(weeks=10), CFG))     # a later origin does change (sanity)


def test_explicit_origins_require_valid_history():
    weeks = pd.DatetimeIndex([START + pd.Timedelta(weeks=w) for w in range(156)])
    with pytest.raises(ValueError):
        pp.resolve_origins(weeks, replace(CFG, origins=("2024-03-04",)))
    got = pp.resolve_origins(weeks, CFG)
    assert got[-1] == weeks.max() and all(o + pd.Timedelta(weeks=65) <= weeks.max() for o in got[:-1])


# ---- 9. integration: real source, rerun-safe, isolated ----------------------------------------------------------
@pytest.mark.skipif(not CFG.source_path.exists(), reason="source workbook not available")
def test_pipeline_rerun_is_idempotent_and_isolated(tmp_path):
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    proc = ROOT / "Data" / "processed"
    before = {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in proc.rglob("*") if p.is_file()}
    h0 = sha(CFG.source_path)
    cfg = replace(CFG, output_dir=tmp_path / "prepared")
    a, b = pp.run_pipeline(cfg), pp.run_pipeline(cfg)
    for k in a["files"]:
        assert len(a["files"][k]) == len(b["files"][k]) and len(pd.read_csv(cfg.output_dir / f"{k}.csv")) == len(a["files"][k])
    assert not a["files"]["weekly_observation_status"].duplicated(["series_id", "week_start_date"]).any()
    assert not a["files"]["historical_style_shares"].duplicated(["forecast_origin", "store_id", "subclass_id", "master_style_id"]).any()
    assert (a["dq"].status == "BLOCKED").sum() == 0
    assert sha(CFG.source_path) == h0
    assert before == {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in proc.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        pp.run_pipeline(replace(CFG, output_dir=proc / "x"))
