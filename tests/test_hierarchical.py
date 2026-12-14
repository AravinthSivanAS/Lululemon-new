"""Unit tests for reconciliation, roll-ups and share allocation on tiny synthetic hierarchies."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lemon import hierarchical as h  # noqa: E402

O = pd.Timestamp("2025-09-29")
W = [O + pd.Timedelta(weeks=k) for k in (53, 54)]


def row(level, pid, val, week, **par):
    return dict(origin=O, variant="V", store_id="S1", level=level, product_id=pid, target_week=week, raw_prediction=val, horizon=53,
                subclass_id=par.get("sc"), class_id=par.get("cl"), department_id=par.get("dp"), division_id=par.get("dv"))


def build(cls=100.0, subs=(30.0, 50.0), styles=(10.0, 20.0, 30.0, 40.0), drop=()):
    rows = []
    for w in W:
        rows.append(row("class", "CL1", cls, w, dp="DP1", dv="DV1"))
        for i, v in enumerate(subs):
            if ("sub", i) not in drop:
                rows.append(row("subclass", f"SC{i}", v, w, cl="CL1", dp="DP1", dv="DV1"))
        for j, v in enumerate(styles):
            sc = "SC0" if j < 2 else "SC1"
            if ("ms", j) not in drop:
                rows.append(row("master_style", f"MS{j}", v, w, sc=sc, cl="CL1", dp="DP1", dv="DV1"))
    return pd.DataFrame(rows)


def exp(n_styles=2):
    sps = pd.Series(n_styles, index=pd.MultiIndex.from_tuples([(O, "S1", "SC0"), (O, "S1", "SC1")], names=["origin", "store_id", "subclass_id"]))
    return dict(sub_per_class=pd.Series({"CL1": 2}), class_per_dept=pd.Series({"DP1": 1}), dept_per_div=pd.Series({"DV1": 1}), styles_per_sub=sps)


def test_subclass_to_class_and_style_to_subclass_scaling():
    r = h.reconcile(build(), exp())
    sub = r[(r.level == "subclass") & (r.target_week == W[0])].set_index("product_id").reconciled_prediction
    assert np.isclose(sub.sum(), 100.0) and np.isclose(sub["SC0"], 100 * 30 / 80)
    ms_ = r[(r.level == "master_style") & (r.target_week == W[0])].set_index("product_id").reconciled_prediction
    assert np.isclose(ms_[["MS0", "MS1"]].sum(), sub["SC0"]) and np.isclose(ms_[["MS2", "MS3"]].sum(), sub["SC1"])
    assert (r[r.level != "class"].reconciliation_status == "RECONCILED").all()
    assert (r.reconciled_prediction >= 0).all()


def test_missing_child_is_not_scaled_or_fabricated():
    r = h.reconcile(build(drop={("sub", 1)}), exp())
    s = r[r.level == "subclass"]
    assert (s.reconciliation_status == "CHILD_FORECAST_MISSING").all() and np.allclose(s.reconciled_prediction, s.raw_prediction)
    r2 = h.reconcile(build(drop={("ms", 3)}), exp())
    m = r2[(r2.level == "master_style") & (r2.subclass_id == "SC1")]
    assert (m.reconciliation_status == "CHILD_FORECAST_MISSING").all() and len(m) == 2                   # one style missing, none invented
    r3 = h.reconcile(build(drop={("sub", 1)}), exp(), policy="scale_available")
    assert (r3[r3.level == "subclass"].reconciliation_status == "RECONCILED_PARTIAL_CHILDREN").all()


def test_zero_child_total_and_zero_parent():
    r = h.reconcile(build(subs=(0.0, 0.0)), exp())
    assert (r[r.level == "subclass"].reconciliation_status == "ZERO_CHILD_TOTAL").all() and (r[r.level == "subclass"].reconciled_prediction == 0).all()
    r0 = h.reconcile(build(cls=0.0, subs=(0.0, 0.0)), exp())
    assert (r0[r0.level == "subclass"].reconciliation_status == "RECONCILED").all() and np.isfinite(r0.reconciled_prediction).all()


def test_no_class_anchor():
    b = build(); b = b[b.level != "class"]
    r = h.reconcile(b, exp())
    assert (r[r.level == "subclass"].reconciliation_status == "NO_PARENT_ANCHOR").all()


def test_rollups_complete_and_incomplete():
    r = h.reconcile(build(), exp())
    u = h.rollups(r, exp())
    d = u[u.level == "department"]; v = u[u.level == "division"]
    assert np.allclose(d.reconciled_prediction, 100.0) and np.allclose(v.reconciled_prediction, 100.0)
    e2 = exp(); e2["class_per_dept"] = pd.Series({"DP1": 2})                       # a second class never forecast
    u2 = h.rollups(r, e2)
    assert u2[u2.level == "department"].reconciled_prediction.isna().all() and u2[u2.level == "division"].reconciled_prediction.isna().all()
    assert (u2[u2.level == "department"].reconciliation_status == "INCOMPLETE_CHILD_FORECASTS").all()


def test_allocation_no_double_count_and_no_invented_share():
    sub = pd.DataFrame(dict(origin=O, variant="V", store_id="S1", product_id="SC0", target_week=W, horizon=[53, 54], raw_prediction=[100.0, 200.0]))
    sh = pd.DataFrame(dict(forecast_origin=O, store_id="S1", subclass_id="SC0", master_style_id=["MS0", "MS1", "MS2", "MS3"], historical_share=[0.5, 0.3, 0.2, np.nan],
                           share_available_flag=[True, True, True, False], share_quality_flag=["OK", "SHORT_HISTORY", "OK", "OK"], fallback_required_flag=[False, False, False, True]))
    reg = pd.DataFrame(dict(store_id="S1", master_style_id=["MS0", "MS1", "MS2", "MS3"]))
    ok, bad, miss = h.allocate(sub, sh, {"S1|MS0"}, reg, O)                          # MS0 is modelled directly
    assert set(ok.product_id) == {"MS1", "MS2"} and np.isclose(ok[ok.product_id == "MS1"].raw_prediction.iloc[0], 30.0)
    assert list(bad.master_style_id) == ["MS3"] and bad.allocation_status.iloc[0] == "UNRESOLVED_NO_DEFENSIBLE_SHARE" and miss.empty
    assert set(ok.share_quality_flag) == {"SHORT_HISTORY", "OK"}
