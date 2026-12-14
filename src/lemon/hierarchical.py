"""SOW-aligned five-level forecasting workflow: direct LightGBM (class, subclass, selected master styles), historical-share
allocation (other master styles), class-anchored proportional reconciliation and department/division roll-ups.

Reuses model_selection (feature loading, V3 parameters, fit/predict), yoy_experiment (growth factors), feature_engineering and
the prepared data.  Writes only Data/experiments/hierarchical_forecasting.  No model is persisted over V3 artefacts and no
algorithm other than the existing LightGBM M2 is used.  The subclass selection below is PROVISIONAL (technical demonstration),
not client-approved.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lemon import feature_engineering as fe
from lemon import model_selection as ms
from lemon import prep_pipeline as pp
from lemon import yoy_experiment as ye

ROOT = fe.ROOT
KEY = ["origin", "variant", "store_id", "target_week"]
LEVELS5 = ["division", "department", "class", "subclass", "master_style"]
BASE, EXP = "M2_BASELINE", "M2_YOY_EXPERIMENTAL"
TOL = 1e-6


@dataclass(frozen=True)
class ForecastManifest:
    out_dir: Path = ROOT / "Data" / "experiments" / "hierarchical_forecasting"
    holdout_metrics: Path = ROOT / "Data" / "experiments" / "holdout_validation" / "holdout_metrics.csv"
    origins: tuple = ("2025-09-29", "2026-12-28")          # POC-aligned backtest origin + final forecast origin (no actuals)
    evaluation_origin: str = "2025-09-29"
    pred_horizons: tuple = (53, 65)
    train_horizons: tuple = (1, 65)
    selected_subclasses: tuple | None = None                # None -> provisional rule below (NOT client-approved)
    provisional_n_subclasses: int = 2
    share_window_weeks: int = 52
    share_short_history_weeks: int = 26
    reconciliation: str = "class_anchored_proportional"
    partial_children_policy: str = "skip"                   # 'skip': never scale when an expected child forecast is missing
    include_yoy_experimental: bool = True                   # honoured only if the holdout verdict is GENERALIZED
    param_overrides: tuple = ()                             # ((name, value), ...) applied on top of the V3 parameters; () = V3 unchanged


# ------------------------------------------------------------------ pure reconciliation logic (unit-tested)
def reconcile(raw: pd.DataFrame, exp: dict, policy: str = "skip") -> pd.DataFrame:
    """raw: origin, variant, store_id, level, product_id, target_week, raw_prediction (+ parent ids subclass_id/class_id/department_id/division_id).
    exp: sub_per_class, class_per_dept, dept_per_div (Series by id) and styles_per_sub (Series by (origin, store_id, subclass_id)).
    Class forecasts are the anchor; everything else is scaled or rolled up.  Unresolvable cases keep the raw value and are flagged."""
    r = raw.copy()
    r["reconciled_prediction"] = r.raw_prediction.astype(float)
    r["reconciliation_status"] = np.where(r.level == "class", "ANCHOR", "")
    r["parent_status"] = ""

    def step(child_level, parent_df, parent_col, child_parent_col, parent_value_col, expected):
        ch = r[r.level == child_level]
        g = ch.groupby(KEY + [child_parent_col]).agg(sum_raw=("raw_prediction", "sum"), n=("raw_prediction", "size")).reset_index()
        g = g.merge(parent_df[KEY + [parent_col, parent_value_col]].rename(columns={parent_col: child_parent_col, parent_value_col: "parent_pred"}),
                    on=KEY + [child_parent_col], how="left")
        g["expected"] = expected(g)
        miss = g.n < g.expected
        zero = (g.sum_raw <= 0) & (g.parent_pred > 0)
        st = pd.Series(np.where(miss, "RECONCILED_PARTIAL_CHILDREN", "RECONCILED"), index=g.index, dtype=object)
        st[zero] = "ZERO_CHILD_TOTAL"
        if policy == "skip":
            st[miss] = "CHILD_FORECAST_MISSING"
        st[g.parent_pred.isna()] = "NO_PARENT_ANCHOR"
        g["status"] = st
        ok = g.status.str.startswith("RECONCILED")
        g["scale"] = np.where(ok, np.where(g.sum_raw > 0, g.parent_pred / g.sum_raw.where(g.sum_raw > 0, 1.0), 1.0), 1.0)
        m = ch[KEY + [child_parent_col]].reset_index().merge(g[KEY + [child_parent_col, "scale", "status"]], on=KEY + [child_parent_col], how="left").set_index("index")
        r.loc[m.index, "reconciled_prediction"] = r.loc[m.index, "raw_prediction"] * m.scale
        r.loc[m.index, "reconciliation_status"] = m.status

    cls = r[r.level == "class"].assign(class_id=lambda d: d.product_id)
    step("subclass", cls, "class_id", "class_id", "raw_prediction",
         lambda g: g.class_id.map(exp["sub_per_class"]).fillna(np.inf))
    sub = r[r.level == "subclass"].assign(subclass_id=lambda d: d.product_id)
    sub = sub.assign(parent_value=sub.reconciled_prediction)
    step("master_style", sub, "subclass_id", "subclass_id", "parent_value",
         lambda g: g[["origin", "store_id", "subclass_id"]].merge(exp["styles_per_sub"].rename("expected").reset_index(), on=["origin", "store_id", "subclass_id"],
                                                                how="left")["expected"].fillna(np.inf).to_numpy())
    ms_ = r[(r.level == "master_style")]
    sub_status = sub.set_index(["origin", "variant", "store_id", "target_week", "subclass_id"]).reconciliation_status
    idx = pd.MultiIndex.from_frame(ms_[KEY + ["subclass_id"]])
    r.loc[ms_.index, "parent_status"] = sub_status.reindex(idx).fillna("").to_numpy()
    return r


def rollups(r: pd.DataFrame, exp: dict) -> pd.DataFrame:
    """Department = sum of reconciled classes; Division = sum of departments.  Incomplete children -> NaN (never a partial sum)."""
    out = []
    cl = r[r.level == "class"]
    d = cl.groupby(KEY + ["department_id", "division_id"]).agg(raw=("raw_prediction", "sum"), rec=("reconciled_prediction", "sum"), n=("raw_prediction", "size")).reset_index()
    d["expected"] = d.department_id.map(exp["class_per_dept"])
    inc = d.n < d.expected
    dep = d.assign(level="department", product_id=d.department_id, raw_prediction=d.raw.where(~inc), reconciled_prediction=d.rec.where(~inc),
                   reconciliation_status=np.where(inc, "INCOMPLETE_CHILD_FORECASTS", "ROLLUP"), children_available=d.n, children_expected=d.expected)
    v = dep.groupby(KEY + ["division_id"]).agg(raw=("raw_prediction", lambda s: s.sum(min_count=len(s))), rec=("reconciled_prediction", lambda s: s.sum(min_count=len(s))),
                                               n=("raw_prediction", "size")).reset_index()
    v["expected"] = v.division_id.map(exp["dept_per_div"])
    incv = (v.n < v.expected) | v.raw.isna()
    div = v.assign(level="division", product_id=v.division_id, raw_prediction=v.raw.where(~incv), reconciled_prediction=v.rec.where(~incv),
                   reconciliation_status=np.where(incv, "INCOMPLETE_CHILD_FORECASTS", "ROLLUP"), children_available=v.n, children_expected=v.expected)
    keep = KEY + ["level", "product_id", "department_id", "division_id", "raw_prediction", "reconciled_prediction", "reconciliation_status", "children_available", "children_expected"]
    for df in (dep, div):
        out.append(df[[c for c in keep if c in df]])
    return pd.concat(out, ignore_index=True)


def allocate(sub_raw: pd.DataFrame, shares: pd.DataFrame, direct_keys: set, registry_o: pd.DataFrame, origin: pd.Timestamp):
    """Historical-share allocation of the (variant's) raw subclass forecast to non-direct master styles.
    No share -> no forecast (recorded as unresolved); equal shares are never invented."""
    s = shares[shares.forecast_origin == origin].copy()
    s["key"] = s.store_id + "|" + s.master_style_id
    s = s[~s.key.isin(direct_keys)]
    reg = registry_o.assign(key=registry_o.store_id + "|" + registry_o.master_style_id).set_index("key")
    a = sub_raw[["origin", "variant", "store_id", "product_id", "target_week", "horizon", "raw_prediction"]].rename(
        columns={"product_id": "subclass_id", "raw_prediction": "subclass_forecast"})
    m = a.merge(s[["store_id", "subclass_id", "master_style_id", "historical_share", "share_available_flag", "share_quality_flag", "fallback_required_flag"]],
                on=["store_id", "subclass_id"], how="inner")
    status = np.select([m.share_quality_flag.eq("NOT_LAUNCHED_AT_ORIGIN"), (~m.share_available_flag.astype(bool)) | m.fallback_required_flag.astype(bool) | m.historical_share.isna()],
                       ["OUT_OF_SCOPE_NOT_LAUNCHED", "UNRESOLVED_NO_DEFENSIBLE_SHARE"], "ALLOCATED")
    m["allocation_status"] = status
    ok = m[m.allocation_status == "ALLOCATED"].copy()
    ok["raw_prediction"] = ok.subclass_forecast * ok.historical_share
    ok["level"], ok["product_id"] = "master_style", ok.master_style_id
    ok["forecasting_method"], ok["allocation_method"] = "HISTORICAL_SHARE_ALLOCATION", f"trailing_share_window_ending_{origin.date()}"
    bad = m[m.allocation_status != "ALLOCATED"][["origin", "variant", "store_id", "subclass_id", "master_style_id", "allocation_status", "share_quality_flag"]].drop_duplicates(
        ["origin", "variant", "store_id", "master_style_id"])
    missing_sub = s[["store_id", "subclass_id", "master_style_id"]].drop_duplicates().merge(
        a[["store_id", "subclass_id"]].drop_duplicates(), on=["store_id", "subclass_id"], how="left", indicator=True)
    return ok, bad, missing_sub[missing_sub._merge == "left_only"]


# ------------------------------------------------------------------ workflow
def hierarchy_tables(frames: dict) -> tuple[pd.DataFrame, dict]:
    ms_ = frames["master_style"].drop_duplicates("master_style_id")[["master_style_id", "subclass_id", "class_id", "department_id", "division_id"]]
    exp = dict(sub_per_class=ms_.drop_duplicates("subclass_id").groupby("class_id").size(),
               class_per_dept=ms_.drop_duplicates("class_id").groupby("department_id").size(),
               dept_per_div=ms_.drop_duplicates("department_id").groupby("division_id").size())
    return ms_, exp


def provisional_subclasses(feats, registry, origin, n) -> tuple[list, str]:
    """Technical-demonstration rule (NOT client selection): among subclasses whose styles are all registry-eligible in every store at the
    origin, take the n with the highest 52-week volume known at the origin (ties by id)."""
    r = registry[registry.forecast_origin == origin]
    full = r.groupby("subclass_id").apply(lambda d: bool((d.eligibility_status == "ELIGIBLE").all()), include_groups=False)
    cand = list(full[full].index)
    f = feats["subclass"]
    f = f[(f.row_type == "PREDICT") & (f.forecast_origin == origin) & (f.horizon == 53) & f.product_id.isin(cand)]
    vol = f.groupby("product_id").rolling_mean_52.sum().sort_index()
    pick = sorted(vol.sort_values(ascending=False, kind="stable").index[:n])
    return pick, (f"PROVISIONAL (technical demonstration only, not client-approved): subclasses fully registry-eligible in all stores at {origin.date()}, "
                  f"top {n} by 52-week volume known at that origin")


def direct_forecast(cached: dict, level: str, key: str, origin: pd.Timestamp, params: dict, scfg) -> tuple:
    f = cached[level].get(key)
    meta = dict(origin=origin.date().isoformat(), level=level, series=key)
    if f is None:
        return None, meta | dict(status="SKIPPED", reason="NO_FEATURE_ROWS", n_train_rows=0, n_train_targets=0)
    pr = f[(f.row_type == "PREDICT") & (f.forecast_origin == origin)].sort_values("horizon")
    if len(pr) != 13:
        return None, meta | dict(status="SKIPPED", reason="NO_PREDICT_ROWS_AT_ORIGIN", n_train_rows=0, n_train_targets=0)
    if pr.valid_obs_52.iloc[0] < 13 or pr.rolling_mean_52.isna().any():
        return None, meta | dict(status="SKIPPED", reason="INSUFFICIENT_FEATURE_HISTORY", n_train_rows=0, n_train_targets=0)
    tr = f[(f.row_type == "TRAIN") & (f.target_week <= origin) & ~f.feature_quality_flag.isin(["NO_HISTORY", "INSUFFICIENT_HISTORY"])]
    if tr.target_week.nunique() < scfg.min_train_target_weeks:
        return None, meta | dict(status="SKIPPED", reason=f"DISTINCT_TRAIN_TARGETS_LT_{scfg.min_train_target_weeks}", n_train_rows=len(tr), n_train_targets=tr.target_week.nunique())
    pred, clipped, n = ms.fit_predict(tr, pr, params)
    out = pr[["target_week", "horizon"]].assign(raw_prediction=pred, feature_quality_flag=pr.feature_quality_flag.to_numpy())
    return out, meta | dict(status="TRAINED", reason="", n_train_rows=n, n_train_targets=tr.target_week.nunique(), clipped=clipped)


def actuals_table(frames: dict, prepared_dir: Path) -> pd.DataFrame:
    parts = []
    for lvl, col in (("master_style", "master_style_id"), ("subclass", "subclass_id"), ("class", "class_id")):
        d = frames[lvl]
        v = d["units_sold_original"].where(d["target_available_flag"].astype(bool)) if lvl == "master_style" else d["observed_units"].where(d["complete_actual_flag"].astype(bool))
        parts.append(pd.DataFrame(dict(store_id=d.store_id, level=lvl, product_id=d[col], target_week=d.week_start_date, actual_units=v)))
    for lvl, col in (("department", "department_id"), ("division", "division_id")):
        d = pd.read_csv(Path(prepared_dir) / f"prepared_{lvl}_weekly.csv", parse_dates=["week_start_date"])
        parts.append(pd.DataFrame(dict(store_id=d.store_id, level=lvl, product_id=d[col], target_week=d.week_start_date, actual_units=d.observed_units.where(d.complete_actual_flag.astype(bool)))))
    return pd.concat(parts, ignore_index=True)


def holdout_supports_yoy(m: ForecastManifest) -> tuple[bool, str]:
    if not Path(m.holdout_metrics).exists():
        return False, "holdout result missing"
    v = pd.read_csv(m.holdout_metrics).verdict.iloc[0]
    return v == "GENERALIZED", f"holdout verdict {v}"


def run(m: ForecastManifest | None = None) -> dict:
    m = m or ForecastManifest()
    scfg, ycfg = ms.SelectionConfig(), ye.YoYConfig()
    out = Path(m.out_dir); out.mkdir(parents=True, exist_ok=True)
    guard = [ROOT / "Data" / "processed", ROOT / "models", ROOT / "Data" / "prepared", ROOT / "Data" / "features_experimental",
             *[ROOT / "Data" / "experiments" / d for d in ("single_series", "multi_series", "growth_diagnostics", "yoy_adjustment", "holdout_validation")],
             ROOT / "Data" / "weekly_sales_forecasting.xlsx"]
    if out.name != "hierarchical_forecasting":
        guard.append(ROOT / "Data" / "experiments" / "hierarchical_forecasting")      # a tuned/alternative run must not touch the original run
    pre = fe.sha_tree(guard)
    frames = fe.load_frames(fe.FeatureConfig())
    feats = ms.load_features(scfg)
    registry = frames["registry"]
    shares = pd.read_csv(ROOT / "Data" / "prepared" / "historical_style_shares.csv", parse_dates=["forecast_origin", "window_start", "window_end"])
    H, exp = hierarchy_tables(frames)
    origins = [pd.Timestamp(o) for o in m.origins]
    ev_origin = pd.Timestamp(m.evaluation_origin)
    yoy_ok, yoy_note = holdout_supports_yoy(m)
    variants = [BASE] + ([EXP] if (m.include_yoy_experimental and yoy_ok) else [])
    if m.selected_subclasses is None:
        selected, sel_note = provisional_subclasses(feats, registry, ev_origin, m.provisional_n_subclasses)
        sel_status = "PROVISIONAL_POC_NOT_CLIENT_APPROVED"
    else:
        selected, sel_note, sel_status = list(m.selected_subclasses), "supplied in manifest", "CLIENT_SUPPLIED"
    prep = pp.PrepConfig()
    config = dict(forecast_origins=list(m.origins), evaluation_origin=m.evaluation_origin, target_season="13 weeks, horizons 53-65 (origin + 7h days)",
                  prediction_horizons=list(m.pred_horizons), training_horizons=list(m.train_horizons),
                  selected_subclasses=selected, selected_subclass_status=sel_status, selected_subclass_rule=sel_note,
                  eligibility_thresholds={k: (list(v) if isinstance(v, tuple) else v) for k, v in prep.__dict__.items() if k in (
                      "min_valid_history_weeks", "max_missing_pct", "max_genuine_zero_share", "allowed_demand_classes", "min_weeks_for_demand_class",
                      "new_age_weeks", "established_age_weeks")} | dict(status="PROVISIONAL_DEFAULTS_NOT_CLIENT_APPROVED"),
                  model=dict(algorithm="LightGBM (existing V3 parameters, new instance per series)", params={**ms.v3_params(scfg.v3_model), **dict(m.param_overrides)}, features=ms.X_COLS,
                             min_train_target_weeks=scfg.min_train_target_weeks, prediction_floor=0.0),
                  allocation=dict(method="historical share", window_weeks=m.share_window_weeks, short_history_weeks=m.share_short_history_weeks, equal_share_fallback=False),
                  reconciliation=dict(method=m.reconciliation, partial_children_policy=m.partial_children_policy),
                  growth_adjustment=dict(status="EXPERIMENTAL_NOT_APPROVED", included=EXP in variants, holdout_note=yoy_note,
                                         formula="factor = paired recent 26w / prior-year 26w, bounds [0.5, 2.0]; unavailable -> baseline used and flagged"),
                  variants=variants)
    (out / "forecasting_configuration.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")

    # ---------- direct models (one fit per series-origin; the YoY variant only rescales the prediction)
    params = {**ms.v3_params(scfg.v3_model), **dict(m.param_overrides)}
    stores = sorted(frames["class"].store_id.unique())
    keys = {"class": [f"{s}|{c}" for s in stores for c in sorted(frames["class"].class_id.unique())],
            "subclass": [f"{s}|{c}" for s in stores for c in sorted(frames["subclass"].subclass_id.unique())]}
    cached, ms_keys = {}, set()
    reg_all = registry.assign(key=registry.store_id + "|" + registry.master_style_id)
    elig_direct = {o: set(reg_all[(reg_all.forecast_origin == o) & (reg_all.eligibility_status == "ELIGIBLE") & reg_all.min_training_feasible.astype(bool) &
                                  reg_all.subclass_id.isin(selected)].key) for o in origins}
    for o in origins:
        ms_keys |= elig_direct[o]
    for l in ("class", "subclass", "master_style"):
        f = feats[l].assign(_k=ms._key(feats[l]))
        if l == "master_style":
            f = f[f._k.isin(ms_keys)]
        cached[l] = {k: g for k, g in f.groupby("_k")}
    rows, metas = [], []
    for o in origins:
        todo = [("class", k) for k in keys["class"]] + [("subclass", k) for k in keys["subclass"]] + [("master_style", k) for k in sorted(elig_direct[o])]
        for lvl, k in todo:
            p, meta = direct_forecast(cached, lvl, k, o, params, scfg)
            metas.append(meta)
            if p is not None:
                rows.append(p.assign(origin=o.date().isoformat(), level=lvl, series=k))
    meta_df = pd.DataFrame(metas)
    D = pd.concat(rows, ignore_index=True)
    D["store_id"], D["product_id"] = D.series.str.split("|").str[0], D.series.str.split("|").str[1]
    # growth factors for direct series (history <= origin only)
    selF = pd.DataFrame(dict(hierarchy_level=D.level, series=D.series, store_id=D.store_id, volume_band="n/a")).drop_duplicates()
    F = ye.growth_factors(frames, selF, origins, ycfg)
    F = F[F.origin.isin(D.origin.unique())]
    D = D.merge(F[["series", "origin", "growth_factor", "quality"]], on=["series", "origin"], how="left")
    D["yoy_flag"] = np.where(D.growth_factor.notna(), "YOY_APPLIED", "YOY_UNAVAILABLE_BASELINE_USED")
    D["growth_factor"] = D.growth_factor.fillna(1.0)
    D["target_week"] = pd.to_datetime(D.target_week)
    D["origin_ts"] = pd.to_datetime(D.origin)
    direct = pd.concat([D.assign(variant=BASE, growth_factor=1.0, yoy_flag="NOT_APPLICABLE"),
                        *([D.assign(variant=EXP, raw_prediction=D.raw_prediction * D.growth_factor)] if EXP in variants else [])], ignore_index=True)
    direct["origin"] = direct.origin_ts
    direct["forecasting_method"] = "M2_LIGHTGBM_DIRECT"
    direct["allocation_method"] = ""
    direct["share_quality_flag"] = ""
    direct["model_version"] = "M2_lightgbm_tuned_params" if m.param_overrides else "M2_lightgbm_v3_params"

    # ---------- allocation of non-direct master styles
    alloc_parts, unres_parts = [], []
    for o in origins:
        reg_o = registry[registry.forecast_origin == o]
        for v in variants:
            sub = direct[(direct.variant == v) & (direct.level == "subclass") & (direct.origin == o)]
            ok, bad, miss = allocate(sub, shares, elig_direct[o], reg_o, o)
            alloc_parts.append(ok)
            unres_parts += [bad, miss.assign(origin=o, variant=v, allocation_status="UNRESOLVED_NO_SUBCLASS_FORECAST", share_quality_flag="")[
                ["origin", "variant", "store_id", "subclass_id", "master_style_id", "allocation_status", "share_quality_flag"]]]
    A = pd.concat(alloc_parts, ignore_index=True)
    A["store_id"] = A.store_id
    A["model_version"] = "HISTORICAL_SHARE_ALLOCATION"
    A["yoy_flag"] = np.where(A.variant == EXP, "INHERITED_FROM_SUBCLASS", "NOT_APPLICABLE")
    A["share_quality_flag"] = A.share_quality_flag
    unres = pd.concat(unres_parts, ignore_index=True)

    # ---------- assemble raw table with parent ids, reconcile, roll up
    par = H.set_index("master_style_id")
    cls_par = H.drop_duplicates("class_id").set_index("class_id")[["department_id", "division_id"]]
    sub_par = H.drop_duplicates("subclass_id").set_index("subclass_id")[["class_id", "department_id", "division_id"]]
    cols = ["origin", "variant", "store_id", "level", "product_id", "target_week", "horizon", "raw_prediction", "forecasting_method", "allocation_method",
            "model_version", "yoy_flag", "share_quality_flag"]
    raw = pd.concat([direct[cols + ["feature_quality_flag", "growth_factor"]], A[cols]], ignore_index=True)
    for c in ("subclass_id", "class_id", "department_id", "division_id"):
        raw[c] = None
    isms, issub, iscls = raw.level == "master_style", raw.level == "subclass", raw.level == "class"
    for c in ("subclass_id", "class_id", "department_id", "division_id"):
        raw.loc[isms, c] = raw.loc[isms, "product_id"].map(par[c])
    for c in ("class_id", "department_id", "division_id"):
        raw.loc[issub, c] = raw.loc[issub, "product_id"].map(sub_par[c])
    for c in ("department_id", "division_id"):
        raw.loc[iscls, c] = raw.loc[iscls, "product_id"].map(cls_par[c])
    reg_exp = registry[registry.method_assignment != "OUT_OF_SCOPE"].groupby(["forecast_origin", "store_id", "subclass_id"]).size()
    reg_exp.index.names = ["origin", "store_id", "subclass_id"]
    exp["styles_per_sub"] = reg_exp
    R = reconcile(raw, exp, m.partial_children_policy)
    U = rollups(R, exp)
    final = pd.concat([R, U.assign(forecasting_method="ROLLUP_OF_RECONCILED_CLASS", allocation_method="", model_version="ROLLUP", yoy_flag="", share_quality_flag="")], ignore_index=True)
    final["horizon"] = ((final.target_week - final.origin).dt.days // 7).astype(int)
    elig = registry.assign(key=registry.store_id + "|" + registry.master_style_id).set_index(["forecast_origin", "key"])
    msr = final.level == "master_style"
    ek = pd.MultiIndex.from_arrays([final.loc[msr, "origin"], final.loc[msr, "store_id"] + "|" + final.loc[msr, "product_id"]])
    final["eligibility_status"] = np.select([final.level.isin(["division", "department"]), final.level.isin(["class", "subclass"])], ["ROLLUP", "DIRECT_MODEL"], "")
    final.loc[msr, "eligibility_status"] = elig.reindex(ek).eligibility_status.to_numpy()
    final["selected_subclass_status"] = np.where(msr & final.subclass_id.isin(selected), sel_status, "")
    final["quality_flags"] = (final.feature_quality_flag.fillna("").astype(str) + "|" + final.share_quality_flag.fillna("").astype(str) + "|" +
                              final.yoy_flag.fillna("").astype(str) + "|" + final.reconciliation_status.fillna("").astype(str) + "|" + final.parent_status.fillna("").astype(str))
    final["forecast_origin"] = final.origin

    # ---------- evaluation (origin with actuals, complete 13-week actuals, matched populations)
    act = actuals_table(frames, ROOT / "Data" / "prepared")
    E = final[final.origin == ev_origin].merge(act, on=["store_id", "level", "product_id", "target_week"], how="left")
    E["series"] = E.store_id + "|" + E.product_id
    E["group"] = np.where(E.level == "master_style", np.where(E.forecasting_method == "M2_LIGHTGBM_DIRECT", "master_style_direct", "master_style_allocated"), E.level)
    ok = E.groupby(["variant", "level", "series"]).apply(lambda d: bool(len(d) == 13 and d.actual_units.notna().all() and d.raw_prediction.notna().all() and d.reconciled_prediction.notna().all()),
                                                         include_groups=False)
    pop = ok[ok].reset_index()[["variant", "level", "series"]]
    nv = pop.groupby(["level", "series"]).variant.nunique()
    matched = nv[nv == len(variants)].reset_index()[["level", "series"]]            # same series evaluated under every variant
    E = E.merge(matched, on=["level", "series"])
    metric_rows = []
    for (v, g, key), d in E.groupby(["variant", "group", "series"]):
        for stage, col in (("raw", "raw_prediction"), ("reconciled", "reconciled_prediction")):
            metric_rows.append(dict(method=f"{v}|{stage}", variant=v, stage=stage, group=g, series=key, origin=ev_origin.date().isoformat(), level=d.level.iloc[0],
                                    **ms._sums(d.rename(columns={col: "prediction"}))))
    Rm = pd.DataFrame(metric_rows)
    acc = ms._group_metrics(Rm.assign(g=Rm.group), ["g"]).rename(columns={"g": "group"})
    acc[["variant", "stage"]] = acc.method.str.split("|", expand=True)
    total = {l: act_n for l, act_n in final[final.origin == ev_origin].groupby("level").apply(lambda d: d.groupby(["store_id", "product_id"]).ngroups, include_groups=False).items()}
    acc["evaluated_series"] = acc.n_series_origins
    acc["series_in_level"] = acc.group.map(lambda g: total.get(g.replace("_direct", "").replace("_allocated", ""), np.nan))
    ba = acc.pivot_table(index=["variant", "group"], columns="stage", values=["panel_seasonal_wape_pct", "bias_pct", "panel_weekly_wape_pct", "mae", "rmse", "mape_nonzero_pct", "coverage"]).reset_index()
    ba.columns = ["_".join(c).strip("_") for c in ba.columns]
    ba["seasonal_wape_change_pts"] = ba.panel_seasonal_wape_pct_reconciled - ba.panel_seasonal_wape_pct_raw
    ba["abs_bias_change_pts"] = ba.bias_pct_reconciled.abs() - ba.bias_pct_raw.abs()
    ba = ba.merge(acc[acc.stage == "reconciled"][["variant", "group", "evaluated_series", "series_in_level"]], on=["variant", "group"])
    yo = ba[ba.variant.isin(variants)].pivot_table(index="group", columns="variant", values=["panel_seasonal_wape_pct_reconciled", "bias_pct_reconciled"]).reset_index() if len(variants) > 1 else pd.DataFrame()
    if len(yo):
        yo.columns = ["_".join(c).strip("_") for c in yo.columns]
    # consistency tables
    cons = consistency(final, exp)
    # ---------- write
    meta_df.to_csv(out / "direct_model_metadata.csv", index=False)
    direct.drop(columns=["origin_ts"]).to_csv(out / "direct_model_forecasts.csv.gz", index=False, compression="gzip")
    A.drop(columns=["subclass_forecast"], errors="ignore").to_csv(out / "historical_share_allocation.csv.gz", index=False, compression="gzip")
    unres_all = pd.concat([unres.assign(level="master_style", reason=unres.allocation_status),
                           meta_df[meta_df.status == "SKIPPED"].assign(reason=lambda d: d.reason)[["origin", "level", "series", "reason"]]], ignore_index=True)
    unres_all.to_csv(out / "unresolved_cases.csv", index=False)
    keep = ["forecast_origin", "store_id", "level", "product_id", "target_week", "horizon", "variant", "forecasting_method", "raw_prediction", "reconciled_prediction",
            "allocation_method", "eligibility_status", "selected_subclass_status", "model_version", "reconciliation_status", "parent_status", "quality_flags",
            "subclass_id", "class_id", "department_id", "division_id"]
    final[keep].rename(columns={"level": "hierarchy_level"}).to_csv(out / "reconciled_forecasts.csv.gz", index=False, compression="gzip")
    cons.to_csv(out / "hierarchy_consistency.csv", index=False)
    ba.to_csv(out / "accuracy_before_after_reconciliation.csv", index=False)
    if len(yo):
        yo.to_csv(out / "yoy_variant_comparison.csv", index=False)
    V = validate(m, frames, feats, cached, shares, registry, final, direct, A, raw, E, Rm, ba, cons, meta_df, selected, elig_direct, variants, yoy_ok, params, scfg, ycfg, exp,
                 origins, ev_origin, pre, fe.sha_tree(guard), F)
    V.to_csv(out / "validation_results.csv", index=False)
    write_summary(out, m, config, meta_df, direct, A, unres, final, ba, yo, cons, V, variants, selected, ev_origin)
    return dict(final=final, meta=meta_df, ba=ba, yo=yo, cons=cons, V=V, unres=unres_all, config=config)


def consistency(final: pd.DataFrame, exp: dict) -> pd.DataFrame:
    """Parent-vs-children sums on the reconciled values, per origin x variant x store x parent x week (complete parents only)."""
    rows = []
    f = final
    for child, parent, pcol in (("subclass", "class", "class_id"), ("master_style", "subclass", "subclass_id"), ("class", "department", "department_id"), ("department", "division", "division_id")):
        c = f[f.level == child].copy()
        if pcol not in c or c[pcol].isna().all():
            continue
        g = c.groupby(KEY + [pcol]).agg(children=("reconciled_prediction", "sum"), n=("reconciled_prediction", "size"), statuses=("reconciliation_status", lambda s: ",".join(sorted(set(s))))).reset_index()
        p = f[f.level == parent][KEY + ["product_id", "reconciled_prediction"]].rename(columns={"product_id": pcol, "reconciled_prediction": "parent"})
        g = g.merge(p, on=KEY + [pcol], how="left")
        g["diff"] = g.children - g.parent
        g["parent_level"], g["child_level"] = parent, child
        rows.append(g)
    c = pd.concat(rows, ignore_index=True)
    c["consistent"] = c["diff"].abs() <= TOL * np.maximum(1.0, c.parent.abs())
    c["parent_available"] = c.parent.notna()
    return c[["origin", "variant", "store_id", "target_week", "parent_level", "child_level", "n", "children", "parent", "diff", "consistent", "parent_available", "statuses"]]


def validate(m, frames, feats, cached, shares, registry, final, direct, A, raw, E, Rm, ba, cons, meta_df, selected, elig_direct, variants, yoy_ok, params, scfg, ycfg, exp,
             origins, ev_origin, pre, post, F) -> pd.DataFrame:
    res = []
    add = lambda i, name, ok, obs="": res.append(dict(check=i, item=name, status="PASS" if bool(ok) else "FAIL", observed=obs))
    H, _ = hierarchy_tables(frames)
    ms_rows = final[final.level == "master_style"]
    mp = ms_rows.merge(H, left_on="product_id", right_on="master_style_id", suffixes=("", "_h"))
    add("V01", "hierarchy mapping: every master-style row's subclass/class/department/division equals the prepared hierarchy; 48-16-8-4-2 structure",
        bool(len(mp) == len(ms_rows) and (mp.subclass_id == mp.subclass_id_h).all() and (mp.class_id == mp.class_id_h).all() and (mp.department_id == mp.department_id_h).all()
             and (mp.division_id == mp.division_id_h).all() and [H.master_style_id.nunique(), H.subclass_id.nunique(), H.class_id.nunique(), H.department_id.nunique(), H.division_id.nunique()] == [48, 16, 8, 4, 2]))
    g = final.groupby(["origin", "variant", "level", "store_id", "product_id"]).horizon.agg(["min", "max", "size"])
    add("V02", "13-week horizons 53-65 for every forecast series", bool((g["min"] == 53).all() and (g["max"] == 65).all() and (g["size"] == 13).all()), f"{len(g)} series")
    # leakage: rewrite everything after the evaluation origin; refit sample direct models; recompute shares independently
    alt = fe.perturb_after(frames, ev_origin)
    ok_leak, n = True, 0
    for lvl in ("class", "subclass", "master_style"):
        d = meta_df[(meta_df.level == lvl) & (meta_df.status == "TRAINED") & (meta_df.origin == ev_origin.date().isoformat())]
        if len(d) == 0:
            continue
        key = d.series.iloc[0]
        base = direct[(direct.variant == BASE) & (direct.series == key) & (direct.origin == ev_origin)].sort_values("horizon").raw_prediction.to_numpy()
        a, _ = ms.run_series(alt, None, lvl, key, ev_origin, params, from_files=False)
        ok_leak &= bool(np.allclose(base, a[a.method == ms.METHODS[2]].sort_values("horizon").prediction.to_numpy(), atol=1e-9)); n += 1
    sh = shares[shares.forecast_origin == ev_origin].copy()
    mp_ = frames["master_style"]
    win = mp_[(mp_.week_start_date >= sh.window_start.iloc[0]) & (mp_.week_start_date <= ev_origin) & mp_.target_available_flag.astype(bool)]
    hu = win.groupby(["store_id", "master_style_id"]).units_sold_original.sum()
    chk = sh.set_index(["store_id", "master_style_id"]).historical_units.reindex(hu.index)
    share_ok = bool((sh.window_end == ev_origin).all() and np.allclose(chk.fillna(0), hu))
    add("V03", "no leakage: post-origin rewrite leaves direct forecasts unchanged (class, subclass, master style); shares = trailing window ending at the origin (independent recompute)", ok_leak and share_ok and n == 3, f"{n} models refit; share_ok={share_ok}")
    mdirect = final[(final.level == "master_style") & (final.forecasting_method == "M2_LIGHTGBM_DIRECT")]
    dk = set(zip(mdirect.origin, mdirect.store_id + "|" + mdirect.product_id))
    allowed = {(o, k) for o in origins for k in elig_direct[o]}
    add("V04", "direct master styles are registry-ELIGIBLE, training-feasible and inside the selected subclasses only", dk <= allowed and all(s in selected for s in mdirect.subclass_id.unique()), f"{len(dk)} direct style-origins")
    s0 = shares[shares.forecast_origin.isin(origins)]
    sums = s0[s0.share_available_flag.astype(bool)].groupby(["forecast_origin", "store_id", "subclass_id"]).historical_share.sum()
    add("V05", "historical shares normalise to 1 within each store x subclass (available shares)", bool(np.allclose(sums, 1.0, atol=1e-9)), f"{len(sums)} groups")
    dup = ms_rows.duplicated(["origin", "variant", "store_id", "product_id", "target_week"]).any()
    dk_keys = set(zip(mdirect.origin, mdirect.variant, mdirect.store_id, mdirect.product_id))
    al = final[(final.level == "master_style") & (final.forecasting_method == "HISTORICAL_SHARE_ALLOCATION")]
    ak = set(zip(al.origin, al.variant, al.store_id, al.product_id))
    add("V06", "no double counting: each style-week has one forecast; direct and allocated style sets are disjoint", (not dup) and not (dk_keys & ak), f"direct={len(dk_keys)} allocated={len(ak)}")
    c = cons
    for cid, child, parent, nm in (("V07", "subclass", "class", "subclass-to-class"), ("V08", "master_style", "subclass", "master-style-to-subclass")):
        x = c[(c.child_level == child) & c.statuses.str.fullmatch("RECONCILED")]
        add(cid, f"{nm} reconciliation: reconciled children sum to the parent where reconciliation applied", bool(len(x) > 0 and x.consistent.all()), f"{len(x)} groups; {int((c[(c.child_level == child)].statuses != 'RECONCILED').sum())} groups unresolved/other")
    for cid, child, nm in (("V09a", "class", "class-to-department"), ("V09b", "department", "department-to-division")):
        x = c[(c.child_level == child) & c.parent_available]
        add(cid, f"{nm} roll-up equals sum of children where complete", bool(len(x) > 0 and x.consistent.all()), f"{len(x)} groups")
    unresolved = final[final.reconciliation_status.isin(["CHILD_FORECAST_MISSING", "NO_PARENT_ANCHOR", "ZERO_CHILD_TOTAL"])]
    inc = final[final.reconciliation_status == "INCOMPLETE_CHILD_FORECASTS"]
    add("V10", "zero/missing-child handling: unresolved rows keep raw values (no fabricated scaling); incomplete roll-ups are NaN, never partial sums",
        bool(np.allclose(unresolved.reconciled_prediction, unresolved.raw_prediction) and inc.reconciled_prediction.isna().all()),
        f"unresolved rows={len(unresolved)}; incomplete roll-up rows={len(inc)}")
    v = final.dropna(subset=["reconciled_prediction"])
    add("V11", "non-negative, finite forecasts (raw and reconciled)", bool((v.reconciled_prediction >= 0).all() and (v.raw_prediction.dropna() >= 0).all() and np.isfinite(v.reconciled_prediction).all()))
    again = reconcile(raw, exp, m.partial_children_policy)
    same_rec = bool(np.allclose(again.reconciled_prediction.to_numpy(), final.iloc[:len(again)].reconciled_prediction.to_numpy(), equal_nan=True))
    refit_ok = True
    for r in meta_df[(meta_df.status == "TRAINED") & (meta_df.origin == ev_origin.date().isoformat())].iloc[::25].itertuples():
        p, _ = direct_forecast(cached, r.level, r.series, ev_origin, params, scfg)
        base = direct[(direct.variant == BASE) & (direct.series == r.series) & (direct.origin == ev_origin)].sort_values("horizon").raw_prediction.to_numpy()
        refit_ok &= bool(np.array_equal(p.raw_prediction.to_numpy(), base))
    add("V12", "deterministic reruns: reconciliation recomputed identically and sampled direct models refit identically", same_rec and refit_ok)
    # metric correctness: independent recompute for one group/variant/stage
    d = E[(E.variant == BASE) & (E.group == "class")]
    if len(d):
        pr = d.groupby("series").agg(a=("actual_units", "sum"), p=("reconciled_prediction", "sum"))
        mine = 100 * (pr.p - pr.a).abs().sum() / pr.a.sum()
        ref = ba[(ba.variant == BASE) & (ba.group == "class")].panel_seasonal_wape_pct_reconciled.iloc[0]
        add("V13", "metric aggregation: panel seasonal WAPE equals independent recompute; before/after use the same series", bool(np.isclose(mine, ref)), f"class {ref:.2f}%")
    add("V14", "V3 baseline, models, prepared/feature data and all earlier experiment outputs unchanged (hash)", pre == post, len(pre))
    # baseline preservation: direct M2 forecasts equal earlier panel M2 predictions on overlapping series
    P0 = pd.read_csv(ROOT / "Data" / "experiments" / "multi_series" / "series_origin_predictions.csv.gz", parse_dates=["target_week"])
    P0 = P0[(P0.method == ms.METHODS[2]) & (P0.origin == ev_origin.date().isoformat())]
    j = P0.merge(direct[(direct.variant == BASE) & (direct.origin == ev_origin)][["series", "target_week", "raw_prediction"]], on=["series", "target_week"])
    add("V15", "baseline M2 forecasts reproduce earlier panel predictions exactly on overlapping series (baseline preserved separately)", len(j) > 0 and np.allclose(j.prediction, j.raw_prediction, atol=1e-9), f"{j.series.nunique()} overlapping series")
    exp_rows = direct[direct.variant == EXP] if EXP in variants else pd.DataFrame()
    add("V16", "YoY experimental variant: included only with holdout support; factors within bounds; unavailable growth -> baseline used and flagged; baseline untouched",
        bool((EXP in variants) == yoy_ok or not m.include_yoy_experimental) and (len(exp_rows) == 0 or (exp_rows.growth_factor.between(ycfg.factor_min, ycfg.factor_max).all() and
         set(exp_rows.yoy_flag) <= {"YOY_APPLIED", "YOY_UNAVAILABLE_BASELINE_USED"})), f"variants={variants}")
    add("V17", "matched evaluation populations: same series for every variant and for raw vs reconciled", bool(Rm.groupby(["group", "series"]).method.nunique().eq(2 * len(variants)).all()), f"{Rm.series.nunique()} series")
    return pd.DataFrame(res)


def write_summary(out, m, config, meta, direct, A, unres, final, ba, yo, cons, V, variants, selected, ev_origin):
    t = meta.groupby(["origin", "level", "status"]).size().unstack(fill_value=0)
    L = ["# Hierarchical forecasting workflow (technical demonstration; not production)", "",
         f"Variants: {', '.join(variants)}. Origins: {', '.join(m.origins)} (accuracy only at {m.evaluation_origin}; the final origin has no actuals).",
         f"Selected subclasses {selected}: **{config['selected_subclass_status']}**. Eligibility thresholds and share rules are provisional defaults, not client-approved.",
         f"YoY experimental variant: {config['growth_adjustment']['holdout_note']}; status EXPERIMENTAL_NOT_APPROVED.", "",
         "## Models by level (trained / skipped)", "", t.to_string(), "",
         "## Master-style coverage at the evaluation origin", ""]
    ev = final[(final.origin == ev_origin) & (final.variant == BASE) & (final.level == "master_style")].drop_duplicates(["store_id", "product_id"])
    vc = ev.forecasting_method.value_counts()
    L += [f"- direct: {int(vc.get('M2_LIGHTGBM_DIRECT', 0))}, allocated: {int(vc.get('HISTORICAL_SHARE_ALLOCATION', 0))} of 240 store-style series; "
          f"unresolved/out-of-scope: {240 - len(ev)} (see unresolved_cases.csv)", "", "## Accuracy before/after reconciliation (matched series, seasonal WAPE %)", ""]
    for r in ba.sort_values(["variant", "group"]).itertuples():
        L.append(f"- {r.variant} {r.group}: {r.panel_seasonal_wape_pct_raw:.1f} -> {r.panel_seasonal_wape_pct_reconciled:.1f} ({r.seasonal_wape_change_pts:+.1f}); bias {r.bias_pct_raw:.1f}% -> {r.bias_pct_reconciled:.1f}% (n={r.evaluated_series}/{r.series_in_level:.0f})")
    L += ["", f"Validation: {int((V.status == 'PASS').sum())}/{len(V)} checks pass.", "",
          "Populations differ by level (completeness and eligibility), so metrics are comparable only within a level and variant. Reconciled class = raw class by construction (class is the anchor), "
          "hence department and division are unchanged by reconciliation."]
    (Path(out) / "implementation_summary.md").write_text("\n".join(L), encoding="utf-8")
