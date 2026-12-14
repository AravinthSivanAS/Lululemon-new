"""Model-selection feasibility (Phase A) and one controlled single-series comparison (Phase B).

Reads Data/features_experimental and Data/prepared; writes only Data/experiments/single_series.
Methods (all use only information dated <= forecast origin O; target T = O + 7h days, h = 53..65):
  M0 seasonal naive      : y[T - 728d]  (same week two years earlier; T-364d lies in the lead-time gap)
  M1 seasonal average    : mean of valid y[T - 364k d + 7j d], k >= 1, j in {-1,0,1}, keeping only dates <= O
  M2 LightGBM            : eight V3 features, V3 hyper-parameters, new model instance, horizons 1-65
Predictions of M2 are floored at 0 (units cannot be negative); the number clipped is reported.
No allocation, reconciliation, tuning or multi-series training is done here.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from lemon import feature_engineering as fe

ROOT = fe.ROOT
X_COLS = ["horizon", "rolling_mean_4", "rolling_mean_13", "rolling_mean_52", "rolling_std_13",
          "target_week_of_year", "target_month", "target_quarter"]


@dataclass(frozen=True)
class SelectionConfig:
    features_dir: Path = ROOT / "Data" / "features_experimental"
    prepared_dir: Path = ROOT / "Data" / "prepared"
    out_dir: Path = ROOT / "Data" / "experiments" / "single_series"
    v3_model: Path = ROOT / "models" / "lightgbm_v3_ST01_MS001.pkl"
    poc_origin: str = "2025-09-29"
    min_train_target_weeks: int = 52     # provisional feasibility threshold, not client-approved
    pred_horizons: tuple = (53, 65)


# ------------------------------------------------------------------ loading
def load_features(cfg: SelectionConfig) -> dict:
    cols = ["row_type", "store_id", "product_id", "forecast_origin", "feature_cutoff", "target_week", "horizon",
            *X_COLS[1:], "target_units", "target_available_flag", "target_complete_flag", "feature_quality_flag",
            "valid_obs_52", "target_exclusion_reason"]
    return {lvl: pd.read_csv(Path(cfg.features_dir) / f"{lvl}_features.csv.gz", usecols=cols, low_memory=False,
                             parse_dates=["forecast_origin", "feature_cutoff", "target_week"]) for lvl in fe.LEVELS}


def _key(df):
    return df["store_id"] + "|" + df["product_id"]


# ------------------------------------------------------------------ Phase A
def feasibility(feats: dict, frames: dict, manifest: pd.DataFrame, cfg: SelectionConfig) -> pd.DataFrame:
    rows = []
    for lvl, f in feats.items():
        f = f.assign(_k=_key(f))
        tr_all, pr_all = f[f.row_type == "TRAIN"], f[f.row_type == "PREDICT"]
        prep = frames[lvl]
        spec = fe.LEVELS[lvl]
        prep = prep.assign(_k=prep[spec["store"]] + "|" + prep[spec["product"]])
        for o in manifest.forecast_origin:
            p = pr_all[pr_all.forecast_origin == o]
            if lvl == "master_style":
                elig = set(p._k)
            else:
                elig = set(p[p.groupby("_k").valid_obs_52.transform("max") >= 13]._k)
            pe = p[p._k.isin(elig)]
            cv = pe.groupby("_k").agg(n=("horizon", "size"), ok=("target_complete_flag", "sum"))
            complete = set(cv[(cv.n == 13) & (cv.ok == 13)].index)
            t = tr_all[(tr_all.forecast_origin <= o) & tr_all._k.isin(elig) & ~tr_all.feature_quality_flag.isin(["NO_HISTORY", "INSUFFICIENT_HISTORY"])]
            hist = prep[(prep.week_start_date <= o) & prep._k.isin(elig)]
            bad = (~hist["target_available_flag"].astype(bool)) if lvl == "master_style" else (~hist["complete_actual_flag"].astype(bool))
            val = pe[pe.target_complete_flag == 0].drop_duplicates(["_k", "target_week"])
            reasons = []
            if not elig: reasons.append("NO_ELIGIBLE_SERIES")
            if not complete: reasons.append("NO_COMPLETE_13_WEEK_VALIDATION")
            if t.target_week.nunique() < cfg.min_train_target_weeks:
                reasons.append(f"DISTINCT_TRAIN_TARGETS_LT_{cfg.min_train_target_weeks}")
            rows.append(dict(
                origin=o.date(), hierarchy_level=lvl, eligible_series=len(elig),
                available_history_weeks=int((o - prep.week_start_date.min()).days // 7 + 1),
                train_rows=len(t), distinct_train_targets=t.target_week.nunique(),
                complete_validation_series=len(complete), incomplete_validation_series=len(elig) - len(complete),
                validation_series_weeks_incomplete=len(val), history_incomplete_series_weeks=int(bad.sum()),
                feasible_flag=not reasons, failure_reason=";".join(reasons)))
    return pd.DataFrame(rows)


def policy_assessment(frames: dict, cfg: SelectionConfig, origin: pd.Timestamp) -> pd.DataFrame:
    """Class V3 zero-treatment vs completeness-aware missing treatment at one origin."""
    fc = fe.FeatureConfig()
    out = {}
    for pol in ("complete_only", "v3_legacy"):
        pc = fe.FeatureConfig(rolling_input_policy=pol)
        f = fe.build_level_features(frames, "class", pc, [origin])[0]
        out[pol] = f[(f.row_type == "PREDICT") & (f.horizon == 53)].set_index(["store_id", "product_id"])
    a, b = out["complete_only"], out["v3_legacy"]
    diff = pd.DataFrame({c: ~np.isclose(a[c].astype(float), b[c].astype(float), equal_nan=True) for c in fe.ROLL}, index=a.index).any(axis=1)
    res = diff.rename("features_differ_flag").reset_index()
    c = frames["class"]
    win = c[(c.week_start_date > origin - pd.Timedelta(weeks=52)) & (c.week_start_date <= origin)]
    cnt = lambda m, name: win[m].groupby(["store_id", "class_id"]).size().rename(name).reset_index().rename(columns={"class_id": "product_id"})
    res = res.merge(cnt(win.valid_child_count == 0, "no_valid_child_weeks_in_52"), how="left", on=["store_id", "product_id"])
    res = res.merge(cnt(win.partial_total_flag.astype(bool), "partial_weeks_in_52"), how="left", on=["store_id", "product_id"])
    pr = fe.build_level_features(frames, "class", fc, [origin])[0]
    cv = (pr[pr.row_type == "PREDICT"].groupby(["store_id", "product_id"]).target_complete_flag.sum() == 13).rename("complete_validation_flag").reset_index()
    res = res.merge(cv, how="left", on=["store_id", "product_id"]).fillna({"no_valid_child_weeks_in_52": 0, "partial_weeks_in_52": 0})
    res.insert(0, "origin", origin.date())
    return res


# ------------------------------------------------------------------ baselines
def seasonal_baselines(y: pd.Series, origin: pd.Timestamp, targets: pd.DatetimeIndex):
    """y: valid observations indexed by week start (missing weeks absent/NaN).  Uses dates <= origin only."""
    y = y.dropna()
    y = y[y.index <= origin]
    m0, m1 = [], []
    for t in targets:
        d0 = t - pd.Timedelta(days=728)
        m0.append(float(y.get(d0, np.nan)))
        vals = [float(y[d]) for k in range(1, 6) for j in (-1, 0, 1)
                if (d := t - pd.Timedelta(days=364 * k) + pd.Timedelta(days=7 * j)) <= origin and d in y.index]
        m1.append(float(np.mean(vals)) if vals else np.nan)
    return np.array(m0), np.array(m1)


def series_values(frames: dict, level: str, key: str) -> pd.Series:
    """Valid recorded observations of one series (NaN where target unavailable / incomplete)."""
    spec = fe.LEVELS[level]
    d = frames[level]
    d = d[(d[spec["store"]] + "|" + d[spec["product"]]) == key].set_index("week_start_date").sort_index()
    if level == "master_style":
        return d["units_sold_original"].where(d["target_available_flag"].astype(bool))
    return d["observed_units"].where(d["complete_actual_flag"].astype(bool))


# ------------------------------------------------------------------ metrics
def metrics(actual, pred) -> dict:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    ok = ~np.isnan(a) & ~np.isnan(p)
    a, p = a[ok], p[ok]
    nz = a != 0
    sa = a.sum()
    return dict(n_weeks=len(a), coverage=len(a) / max(len(actual), 1), actual_total=sa, pred_total=p.sum(),
                seasonal_wape=abs(p.sum() - sa) / sa if sa else np.nan, weekly_wape=np.abs(p - a).sum() / sa if sa else np.nan,
                mape_nonzero=float(np.mean(np.abs(p[nz] - a[nz]) / a[nz])) if nz.any() else np.nan,
                bias_units=p.sum() - sa, bias_pct=(p.sum() - sa) / sa if sa else np.nan,
                mae=float(np.abs(p - a).mean()) if len(a) else np.nan, rmse=float(np.sqrt(((p - a) ** 2).mean())) if len(a) else np.nan)


# ------------------------------------------------------------------ candidate selection
def select_candidate(feats: dict, frames: dict, registry: pd.DataFrame, origin: pd.Timestamp):
    """Clean, established, smooth master-style series with complete validation and baseline inputs."""
    ms = feats["master_style"]
    ms = ms.assign(_k=_key(ms))
    p = ms[(ms.row_type == "PREDICT") & (ms.forecast_origin == origin)]
    g = p.groupby("_k").agg(n=("horizon", "size"), ok=("target_complete_flag", "sum"), q=("feature_quality_flag", "first"),
                            v52=("valid_obs_52", "first"))
    cand = g[(g.n == 13) & (g.ok == 13) & (g.q == "OK") & (g.v52 == 52)].index
    reg = registry[(registry.forecast_origin == origin)].assign(_k=lambda d: d.store_id + "|" + d.master_style_id).set_index("_k")
    mp = frames["master_style"]
    mp = mp.assign(_k=mp.store_id + "|" + mp.master_style_id)
    rows = []
    for k in cand:
        r = reg.loc[k]
        d = mp[(mp._k == k) & (mp.week_start_date <= origin + pd.Timedelta(weeks=65))]
        clean = bool((d.observation_status == "OBSERVED_POSITIVE").all() and (d.stockout_status == "NO_STOCKOUT").all())
        tg = origin + pd.to_timedelta(np.arange(53, 66) * 7, unit="D")
        m0, m1 = seasonal_baselines(series_values(frames, "master_style", k), origin, pd.DatetimeIndex(tg))
        rows.append(dict(series=k, demand_class=r.demand_class, age_category=r.age_category, history_class=r.history_class,
                         clean_history_and_validation=clean, baselines_computable=bool(~np.isnan(m0).any() and ~np.isnan(m1).any()),
                         mean_weekly_units=float(d[d.week_start_date <= origin].units_sold_original.mean())))
    c = pd.DataFrame(rows)
    ok = c[(c.demand_class == "smooth") & (c.age_category == "ESTABLISHED") & (c.history_class == "SUFFICIENT_HISTORY") &
           c.clean_history_and_validation & c.baselines_computable]
    if ok.empty:
        return None, c
    med = ok.mean_weekly_units.median()
    pick = ok.assign(dist=(ok.mean_weekly_units - med).abs()).sort_values(["dist", "series"]).iloc[0]
    pick = pick.copy()
    pick["rationale"] = (f"{len(ok)} of {len(c)} complete-validation series pass all filters (smooth, ESTABLISHED, sufficient history, "
                         f"no null/unexplained/stockout weeks through the validation window, baselines computable); chosen as nearest to the "
                         f"median mean-weekly-units ({med:.1f}) of the passing set.")
    return pick, c


# ------------------------------------------------------------------ LightGBM
def v3_params(path: Path) -> dict:
    m = pickle.load(open(path, "rb"))           # read-only; the pickled model is never modified or re-saved
    return {**m.get_params(), "n_jobs": 1}      # single thread -> deterministic


def fit_predict(train: pd.DataFrame, pred: pd.DataFrame, params: dict):
    t = train[(train.target_week <= pred.forecast_origin.iloc[0]) & (train.target_complete_flag == 1) &
              ~train.feature_quality_flag.isin(["NO_HISTORY", "INSUFFICIENT_HISTORY"])]
    model = lgb.LGBMRegressor(**params).fit(t[X_COLS], t["target_units"])
    raw = model.predict(pred[X_COLS])
    return np.maximum(raw, 0.0), int((raw < 0).sum()), len(t)


def regenerate(frames: dict, level: str, key: str, origin: pd.Timestamp, policy: str = "complete_only") -> pd.DataFrame:
    cfg = fe.FeatureConfig(rolling_input_policy=policy)
    scope = {origin: {key}} if level == "master_style" else None
    return fe.build_level_features(frames, level, cfg, [origin], scope=scope, train_scope=[key])[0]


def run_series(frames, feats, level, key, origin, params, policy="complete_only", from_files=True):
    """Return (predictions frame, M2 diagnostics) for one series at one origin."""
    f = feats[level] if from_files else None
    if from_files:
        f = f[(_key(f) == key)]
    else:
        f = regenerate(frames, level, key, origin, policy)
    tr = f[f.row_type == "TRAIN"]
    pr = f[(f.row_type == "PREDICT") & (f.forecast_origin == origin)].sort_values("horizon")
    y = series_values(frames, level, key)
    m0, m1 = seasonal_baselines(y, origin, pd.DatetimeIndex(pr.target_week))
    m2, clipped, ntrain = fit_predict(tr, pr, params)
    store, product = key.split("|")
    base = dict(store_id=store, product_id=product, hierarchy_level=level, forecast_origin=origin, target_week=pr.target_week.to_numpy(),
                horizon=pr.horizon.to_numpy(), actual_units=pr.target_units.to_numpy())
    out = pd.concat([pd.DataFrame({**base, "method": m, "prediction": v}) for m, v in (("M0_seasonal_naive", m0), ("M1_seasonal_average", m1), ("M2_lightgbm_v3_features", m2))],
                    ignore_index=True)
    return out, dict(train_rows=ntrain, clipped=clipped)


# ------------------------------------------------------------------ validation + orchestration
def validate(frames, feats, level, key, origin, params, preds, diag, pre_hash, post_hash, cfg) -> pd.DataFrame:
    res = []
    add = lambda i, name, ok, obs="": res.append(dict(check=i, item=name, status="PASS" if ok else "FAIL", observed=obs))
    w = {m: tuple(g.sort_values("target_week").target_week.dt.date) for m, g in preds.groupby("method")}
    add("V1", "identical evaluation weeks across methods", len(set(w.values())) == 1, f"{len(next(iter(w.values())))} weeks")
    add("V3", "prediction horizons exactly 53-65", sorted(preds.horizon.unique()) == list(range(53, 66)))
    add("V3b", "target = origin + 7h days", bool(((preds.target_week - preds.forecast_origin).dt.days == preds.horizon * 7).all()))
    add("V4", "13 complete actuals", int(preds[preds.method == "M0_seasonal_naive"].actual_units.notna().sum()) == 13)
    add("V5", "no negative or missing predictions", bool((preds.prediction >= 0).all() and preds.prediction.notna().all()), f"clipped={diag['clipped']}")
    # leakage: rewrite everything after the origin in memory, regenerate features, refit, compare predictions
    alt_frames = fe.perturb_after(frames, origin)
    alt, _ = run_series(alt_frames, None, level, key, origin, params, from_files=False)
    a = preds.sort_values(["method", "horizon"]).prediction.to_numpy()
    b = alt.sort_values(["method", "horizon"]).prediction.to_numpy()
    add("V2", "post-origin values rewritten -> predictions of M0/M1/M2 unchanged", bool(np.allclose(a, b, rtol=0, atol=1e-9)), f"max|diff|={np.abs(a - b).max():.2e}")
    base, _ = run_series(frames, None, level, key, origin, params, from_files=False)
    add("V2b", "feature file == regenerated features (same predictions)", bool(np.allclose(a, base.sort_values(["method", "horizon"]).prediction.to_numpy(), atol=1e-9)))
    # metric check against a hand computation
    m = preds[preds.method == "M0_seasonal_naive"]
    hand = abs(m.prediction.sum() - m.actual_units.sum()) / m.actual_units.sum()
    add("V6", "seasonal WAPE equals |sum(pred)-sum(actual)|/sum(actual)", np.isclose(metrics(m.actual_units, m.prediction)["seasonal_wape"], hand))
    again, _ = run_series(frames, feats, level, key, origin, params)
    add("V7", "deterministic re-run", bool(np.array_equal(again.sort_values(["method", "horizon"]).prediction.to_numpy(), preds.sort_values(["method", "horizon"]).prediction.to_numpy())))
    add("V8", "V3 models, Data/processed, Data/prepared, features, source Excel unchanged", pre_hash == post_hash, len(pre_hash))
    return pd.DataFrame(res)


def run(cfg: SelectionConfig | None = None) -> dict:
    cfg = cfg or SelectionConfig()
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    guard = [ROOT / "Data" / "processed", ROOT / "models", ROOT / "Data" / "prepared", ROOT / "Data" / "features_experimental",
             ROOT / "Data" / "weekly_sales_forecasting.xlsx"]
    pre = fe.sha_tree(guard)
    fcfg = fe.FeatureConfig()
    frames = fe.load_frames(fcfg)
    feats = load_features(cfg)
    origin = pd.Timestamp(cfg.poc_origin)
    feas = feasibility(feats, frames, frames["manifest"], cfg)
    feas.to_csv(out / "feasibility_summary.csv", index=False)
    result = dict(feasibility=feas)
    pick, cands = select_candidate(feats, frames, frames["registry"], origin)
    ok_origin = feas[(feas.origin == origin.date()) & (feas.hierarchy_level == "master_style")].feasible_flag.iloc[0]
    if pick is None or not ok_origin:
        pd.DataFrame([dict(selected="NONE", reason="no candidate passes filters or origin infeasible")]).to_csv(out / "selected_series.csv", index=False)
        return result
    pd.DataFrame([pick]).to_csv(out / "selected_series.csv", index=False)
    key = pick.series
    params = v3_params(cfg.v3_model)
    preds, diag = run_series(frames, feats, "master_style", key, origin, params)
    met = pd.DataFrame([dict(experiment="single_series", series=key, origin=origin.date(), method=m, **metrics(g.actual_units, g.prediction))
                        for m, g in preds.groupby("method")])
    preds.to_csv(out / "predictions.csv", index=False)
    # class policy comparison: separate series, separate population, same weeks for both policies
    pa = policy_assessment(frames, cfg, origin)
    pa.to_csv(out / "class_policy_assessment.csv", index=False)
    elig = pa[pa.features_differ_flag & pa.complete_validation_flag].sort_values(["store_id", "product_id"])
    cls_rows, cls_preds = [], []
    if len(elig):
        r = elig.iloc[len(elig) // 2]                      # median-position affected class, deterministic
        ckey = f"{r.store_id}|{r.product_id}"
        for pol in ("complete_only", "v3_legacy"):
            cp, cd = run_series(frames, None, "class", ckey, origin, params, policy=pol, from_files=False)
            m2 = cp[cp.method == "M2_lightgbm_v3_features"].assign(method=f"M2_class_{pol}")
            cls_preds.append(m2)
            cls_rows.append(dict(experiment="class_policy", series=ckey, origin=origin.date(), method=f"M2_class_{pol}",
                                 **metrics(m2.actual_units, m2.prediction), train_rows=cd["train_rows"]))
        preds_c = pd.concat(cls_preds)
        preds_c.to_csv(out / "predictions_class_policy.csv", index=False)
    met = pd.concat([met, pd.DataFrame(cls_rows)], ignore_index=True)
    met.to_csv(out / "model_comparison_metrics.csv", index=False)
    post = fe.sha_tree(guard)
    val = validate(frames, feats, "master_style", key, origin, params, preds, diag, pre, post, cfg)
    val.to_csv(out / "validation_results.csv", index=False)
    result.update(selected=pick, metrics=met, validation=val, class_policy=pa, candidates=cands, diag=diag)
    return result


if __name__ == "__main__":
    r = run()
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 80)
    print(r["feasibility"].to_string(index=False))
    if "selected" in r:
        print(r["selected"].to_string()); print(r["metrics"].round(4).to_string(index=False)); print(r["validation"].to_string(index=False))
        print(r["class_policy"].features_differ_flag.sum(), "classes differ;", (r["class_policy"].features_differ_flag & r["class_policy"].complete_validation_flag).sum(), "comparable")


# ====================================================================== multi-series panel
PANEL_SIZES = {"class": 6, "subclass": 8, "master_style": 12}
BANDS = ["low", "medium", "high"]
METHODS = ["M0_seasonal_naive", "M1_seasonal_average", "M2_lightgbm_v3_features"]


@dataclass(frozen=True)
class PanelConfig:
    out_dir: Path = ROOT / "Data" / "experiments" / "multi_series"
    sizes: tuple = tuple(PANEL_SIZES.items())


def panel_origins(feas: pd.DataFrame, manifest: pd.DataFrame) -> list:
    """Backtest origins (target season inside the data) feasible at all three levels."""
    ok = feas.groupby("origin").feasible_flag.all()
    m = manifest[manifest.target_in_data.astype(bool)]
    return [pd.Timestamp(o) for o in m.forecast_origin if ok.get(o.date(), False)]


def select_panel(feats: dict, frames: dict, registry: pd.DataFrame, sel_origin: pd.Timestamp, sizes: dict, exclude: frozenset = frozenset()) -> pd.DataFrame:
    """Deterministic stratified selection using only information dated <= sel_origin (volume = 52-wk mean at the cutoff)."""
    reg = registry[registry.forecast_origin == sel_origin].assign(_k=lambda d: d.store_id + "|" + d.master_style_id).set_index("_k")
    parents = {"class": None,
               "subclass": frames["subclass"].drop_duplicates("subclass_id").set_index("subclass_id").class_id,
               "master_style": frames["master_style"].drop_duplicates("master_style_id").set_index("master_style_id")[["subclass_id", "class_id"]]}
    out = []
    for lvl, n in sizes.items():
        f = feats[lvl]
        p = f[(f.row_type == "PREDICT") & (f.forecast_origin == sel_origin) & (f.horizon == 53)]
        if lvl != "master_style":
            p = p[p.feature_quality_flag == "OK"]            # complete 52-week window, no partial totals in it
        c = p[["store_id", "product_id", "rolling_mean_52"]].rename(columns={"rolling_mean_52": "volume"}).copy()
        c["series"] = c.store_id + "|" + c.product_id
        c = c[~c.series.isin(exclude)].copy()               # e.g. development-panel series when building a holdout
        c["hierarchy_level"] = lvl
        c["volume_band"] = pd.qcut(c.volume.rank(method="first"), 3, labels=BANDS).astype(str)
        if lvl == "class":
            c["group1"], c["group2"], c["demand_class"] = c.product_id, c.product_id, "NOT_COMPUTED_AT_AGGREGATE_LEVEL"
        elif lvl == "subclass":
            c["group1"], c["group2"] = c.product_id, c.product_id.map(parents["subclass"])
            c["demand_class"] = "NOT_COMPUTED_AT_AGGREGATE_LEVEL"
        else:
            pm = c.product_id.map(parents["master_style"].subclass_id), c.product_id.map(parents["master_style"].class_id)
            c["group1"], c["group2"] = pm
            c["demand_class"] = c.series.map(reg.demand_class)
        c = c.sort_values("series").reset_index(drop=True)
        used_s, used_g1, used_g2, used_d, chosen = set(), set(), set(), set(), []
        for i in range(n):
            pool = c[(c.volume_band == BANDS[i % 3]) & ~c.series.isin(chosen)]
            if pool.empty:
                pool = c[~c.series.isin(chosen)]
            score = pool.apply(lambda r: (r.demand_class not in used_d, r.store_id not in used_s, r.group1 not in used_g1, r.group2 not in used_g2), axis=1)
            if pool.empty:
                break
            pick = pool.loc[sorted(pool.index, key=lambda i: (tuple(not x for x in score[i]), pool.series[i]))[0]]
            chosen.append(pick.series); used_s.add(pick.store_id); used_g1.add(pick.group1); used_g2.add(pick.group2); used_d.add(pick.demand_class)
            out.append(pick.to_dict() | {"selection_rank": i + 1, "selection_origin": sel_origin.date(),
                       "reason": f"{lvl}: {pick.volume_band} volume band (52-wk mean {pick.volume:.1f} at {sel_origin.date()}); greedy diversity over demand class/store/parent groups; ties by series key"})
    return pd.DataFrame(out)[["hierarchy_level", "series", "store_id", "product_id", "group1", "group2", "volume", "volume_band",
                              "demand_class", "selection_rank", "selection_origin", "reason"]]


def _sums(g: pd.DataFrame) -> dict:
    a, p = g.actual_units.to_numpy(float), g.prediction.to_numpy(float)
    nz = a != 0
    return dict(n_weeks=len(a), actual_total=a.sum(), pred_total=p.sum(), abs_season_err=abs(p.sum() - a.sum()), abs_week_err=np.abs(p - a).sum(),
                sq_err=((p - a) ** 2).sum(), mape_sum=(np.abs(p[nz] - a[nz]) / a[nz]).sum(), mape_n=int(nz.sum()))


def run_one(frames, feats, level, key, origin, params, cfg, require_baselines: bool = True):
    """Feasibility gate for one series-origin, then M0/M1/M2.  Returns (predictions | None, skip reason)."""
    f = feats[level]
    f = f[f._k == key]
    pr = f[(f.row_type == "PREDICT") & (f.forecast_origin == origin)]
    if len(pr) != 13:
        return None, "NOT_ELIGIBLE_OR_NO_PREDICT_ROWS_AT_ORIGIN"
    if pr.target_complete_flag.sum() != 13:
        return None, "INCOMPLETE_VALIDATION_TARGETS"
    if pr.valid_obs_52.iloc[0] < 13 or pr.rolling_mean_52.isna().any():
        return None, "INSUFFICIENT_FEATURE_HISTORY"
    tr = f[(f.row_type == "TRAIN") & (f.target_week <= origin) & ~f.feature_quality_flag.isin(["NO_HISTORY", "INSUFFICIENT_HISTORY"])]
    if tr.target_week.nunique() < cfg.min_train_target_weeks:
        return None, f"DISTINCT_TRAIN_TARGETS_LT_{cfg.min_train_target_weeks}"
    preds, _ = run_series(frames, {level: f}, level, key, origin, params)
    if require_baselines and preds.prediction.isna().any():
        return None, "BASELINE_UNAVAILABLE"
    return preds, ""


def _group_metrics(df: pd.DataFrame, by: list, expected_weeks: pd.Series | None = None) -> pd.DataFrame:
    s = df.groupby(by + ["method"], dropna=False).agg(
        n_series_origins=("series", "size"), n_weeks=("n_weeks", "sum"), actual_total=("actual_total", "sum"), pred_total=("pred_total", "sum"),
        abs_season_err=("abs_season_err", "sum"), abs_week_err=("abs_week_err", "sum"), sq_err=("sq_err", "sum"), mape_sum=("mape_sum", "sum"),
        mape_n=("mape_n", "sum")).reset_index()
    s["panel_seasonal_wape_pct"] = 100 * s.abs_season_err / s.actual_total
    s["panel_weekly_wape_pct"] = 100 * s.abs_week_err / s.actual_total
    s["bias_pct"] = 100 * (s.pred_total - s.actual_total) / s.actual_total
    s["mae"], s["rmse"] = s.abs_week_err / s.n_weeks, np.sqrt(s.sq_err / s.n_weeks)
    s["mape_nonzero_pct"] = 100 * s.mape_sum / s.mape_n
    s["coverage"] = s.n_weeks / (13 * s.n_series_origins)
    s["best_method_flag"] = s.groupby(by, dropna=False).panel_seasonal_wape_pct.transform("min") == s.panel_seasonal_wape_pct
    return s.drop(columns=["abs_season_err", "abs_week_err", "sq_err", "mape_sum", "mape_n"])


def summarize(m: pd.DataFrame):
    parts = []
    for name, by in (("level", ["hierarchy_level"]), ("level_origin", ["hierarchy_level", "origin"]), ("store", ["store_id"]),
                     ("volume_band", ["volume_band"]), ("demand_class", ["demand_class"]), ("overall", [])):
        g = _group_metrics(m.assign(overall="all") if not by else m, by or ["overall"])
        g.insert(0, "dimension", name)
        g["group"] = g[by or ["overall"]].astype(str).agg(" | ".join, axis=1)
        parts.append(g.drop(columns=[c for c in (by or ["overall"])]))
    return pd.concat(parts, ignore_index=True)


def diagnostics(m: pd.DataFrame, skipped: pd.DataFrame, attempted: int) -> pd.DataFrame:
    rows = []
    add = lambda d, g, meth, metric, v, detail="": rows.append(dict(diagnostic=d, group=g, method=meth, metric=metric, value=v, detail=detail))
    m = m.assign(bias_pct_run=100 * (m.pred_total - m.actual_total) / m.actual_total, wape_run=100 * m.abs_season_err / m.actual_total)
    for (lvl, meth), g in m.groupby(["hierarchy_level", "method"]):
        add("direction", lvl, meth, "share_series_origins_underforecast", float((g.pred_total < g.actual_total).mean()))
        add("direction", lvl, meth, "mean_signed_bias_pct", float(g.bias_pct_run.mean()))
        add("seasonal_vs_weekly", lvl, meth, "panel_weekly_minus_seasonal_wape_pts", float(100 * (g.abs_week_err.sum() - g.abs_season_err.sum()) / g.actual_total.sum()))
        by_o = g.groupby("origin").apply(lambda x: 100 * x.abs_season_err.sum() / x.actual_total.sum(), include_groups=False)
        add("origin_variation", lvl, meth, "min_origin_panel_wape", float(by_o.min()), str(by_o.idxmin()))
        add("origin_variation", lvl, meth, "max_origin_panel_wape", float(by_o.max()), str(by_o.idxmax()))
        add("origin_variation", lvl, meth, "std_origin_panel_wape", float(by_o.std(ddof=0)))
    w = m.pivot_table(index=["hierarchy_level", "series", "origin"], columns="method", values="wape_run")
    for lvl, g in w.groupby(level=0):
        add("series_origin_wins", lvl, "best_seasonal_wape_per_series_origin", "n_series_origins", int(len(g)))
        for meth in METHODS:
            add("series_origin_wins", lvl, meth, "share_lowest_seasonal_wape", float((g.idxmin(axis=1) == meth).mean()))
    add("run_coverage", "all", "", "attempted_series_origins", attempted)
    add("run_coverage", "all", "", "successful_series_origins", int(m.drop_duplicates(["series", "origin"]).shape[0]))
    add("run_coverage", "all", "", "skipped_series_origins", len(skipped))
    for r in skipped.itertuples():
        add("skipped", r.reason, "", "series_origin", 1, f"{r.series}@{r.origin}")
    return pd.DataFrame(rows)


def run_panel(cfg: SelectionConfig | None = None, pcfg: PanelConfig | None = None) -> dict:
    cfg, pcfg = cfg or SelectionConfig(), pcfg or PanelConfig()
    out = Path(pcfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    guard = [ROOT / "Data" / "processed", ROOT / "models", ROOT / "Data" / "prepared", ROOT / "Data" / "features_experimental",
             ROOT / "Data" / "experiments" / "single_series", ROOT / "Data" / "weekly_sales_forecasting.xlsx"]
    pre = fe.sha_tree(guard)
    frames = fe.load_frames(fe.FeatureConfig())
    feats = load_features(cfg)
    feas = feasibility(feats, frames, frames["manifest"], cfg)
    origins = panel_origins(feas, frames["manifest"])
    sizes = dict(pcfg.sizes)
    sel = select_panel(feats, frames, frames["registry"], origins[0], sizes)
    sel.to_csv(out / "panel_selection.csv", index=False)
    panel_keys = {l: set(sel[sel.hierarchy_level == l].series) for l in sizes}
    cached = {}
    for l, f in feats.items():                                   # cache only the selected series' rows
        f = f.assign(_k=_key(f))
        cached[l] = f[f._k.isin(panel_keys[l])].copy()
    params = v3_params(cfg.v3_model)
    meta = sel.set_index(["hierarchy_level", "series"])
    preds, rows, skipped = [], [], []
    for r in sel.itertuples():
        for o in origins:
            try:
                p, why = run_one(frames, cached, r.hierarchy_level, r.series, o, params, cfg)
            except Exception as e:                               # concise, never aborts the panel
                p, why = None, f"RUN_ERROR:{type(e).__name__}"
            if p is None:
                skipped.append(dict(series=r.series, hierarchy_level=r.hierarchy_level, origin=o.date(), reason=why)); continue
            p = p.assign(series=r.series, origin=o.date(), volume_band=r.volume_band, demand_class=r.demand_class)
            preds.append(p)
            for meth, g in p.groupby("method"):
                rows.append(dict(hierarchy_level=r.hierarchy_level, series=r.series, store_id=r.store_id, origin=o.date(), method=meth,
                                 volume_band=r.volume_band, demand_class=r.demand_class, **_sums(g), **{f"m_{k}": v for k, v in metrics(g.actual_units, g.prediction).items()}))
    P = pd.concat(preds, ignore_index=True)
    M = pd.DataFrame(rows)
    M["seasonal_wape_pct"] = 100 * M.abs_season_err / M.actual_total
    M["bias_units"] = M.pred_total - M.actual_total
    P.to_csv(out / "series_origin_predictions.csv.gz", index=False, compression="gzip")
    M.to_csv(out / "series_origin_metrics.csv", index=False)
    S, D = summarize(M), diagnostics(M, pd.DataFrame(skipped, columns=["series", "hierarchy_level", "origin", "reason"]), len(sel) * len(origins))
    S.to_csv(out / "comparison_summary.csv", index=False)
    D.to_csv(out / "diagnostic_summary.csv", index=False)
    V = validate_panel(frames, feats, cached, sel, origins, P, M, S, params, cfg, pcfg, pre, fe.sha_tree(guard), len(sel) * len(origins), skipped)
    V.to_csv(out / "validation_results.csv", index=False)
    return dict(selection=sel, origins=origins, metrics=M, summary=S, diagnostics=D, validation=V, skipped=pd.DataFrame(skipped))


def validate_panel(frames, feats, cached, sel, origins, P, M, S, params, cfg, pcfg, pre, post, attempted, skipped):
    res = []
    add = lambda i, name, ok, obs="": res.append(dict(check=i, item=name, status="PASS" if ok else "FAIL", observed=obs))
    sizes = dict(pcfg.sizes)
    again = select_panel(feats, frames, frames["registry"], origins[0], sizes)
    add("P1", "panel selection deterministic (re-run identical)", again.equals(sel), len(sel))
    # selection uses only information <= selection origin: rewrite later data, regenerate PREDICT features, re-select
    alt_frames = fe.perturb_after(frames, origins[0])
    alt = {l: fe.run_level(alt_frames, fe.FeatureConfig(), [origins[0]], l)[0] for l in sizes}
    sel2 = select_panel(alt, alt_frames, frames["registry"], origins[0], sizes)      # files store 10 significant digits -> tolerance on volume
    add("P1b", "selection unchanged when data after the selection origin is rewritten",
        sel2.drop(columns=["volume", "reason"]).equals(sel.drop(columns=["volume", "reason"])) and bool(np.allclose(sel2.volume, sel.volume, rtol=1e-8)))
    # leakage replay on one series per level at the first and last origin
    ok, n = True, 0
    for lvl in sizes:
        key = sel[sel.hierarchy_level == lvl].series.iloc[0]
        for o in (origins[0], origins[-1]):
            if ((P.series == key) & (P.origin == o.date())).any():
                base = P[(P.series == key) & (P.origin == o.date())].sort_values(["method", "horizon"]).prediction.to_numpy()
                alt_p, _ = run_series(fe.perturb_after(frames, o), None, lvl, key, o, params, from_files=False)
                ok &= bool(np.allclose(base, alt_p.sort_values(["method", "horizon"]).prediction.to_numpy(), atol=1e-9)); n += 1
    add("P2", "post-origin rewrite leaves M0/M1/M2 predictions unchanged (sampled series-origins)", ok and n > 0, f"{n} series-origins")
    g = P.groupby(["series", "origin", "method"]).target_week.apply(lambda s: tuple(sorted(s.dt.date)))
    add("P3", "identical target weeks across methods", bool((g.groupby(level=[0, 1]).nunique() == 1).all()))
    add("P4", "horizons exactly 53-65 (13 rows per method)", bool((P.groupby(["series", "origin", "method"]).horizon.apply(lambda s: sorted(s) == list(range(53, 66)))).all()))
    add("P5", "complete validation targets (no missing actuals)", bool(P.actual_units.notna().all()))
    chk = P.assign(e=(P.prediction - P.actual_units))
    per = chk.groupby(["method", "series", "origin"]).agg(p=("prediction", "sum"), a=("actual_units", "sum"))
    tot = per.assign(err=(per.p - per.a).abs()).groupby("method").agg(err=("err", "sum"), a=("a", "sum"))
    ref = S[S.dimension == "overall"].set_index("method").panel_seasonal_wape_pct
    add("P6", "panel seasonal WAPE = sum|seasonal error| / sum actual (independent recompute)", bool(np.allclose(100 * tot.err / tot.a, ref.reindex(tot.index))))
    add("P7", "no negative or missing predictions", bool((P.prediction >= 0).all() and P.prediction.notna().all()))
    add("P8", "no duplicate (level, series, origin, method[, horizon]) keys", not P.duplicated(["hierarchy_level", "series", "origin", "method", "horizon"]).any() and not M.duplicated(["hierarchy_level", "series", "origin", "method"]).any())
    n_ok = len(M) // 3
    cov = S[S.dimension == "overall"].set_index("method")
    add("P9", "coverage denominators: 13 weeks x successful series-origins; successful + skipped = attempted",
        bool((cov.n_series_origins == n_ok).all() and (cov.coverage == 1).all() and n_ok + len(skipped) == attempted), f"{n_ok}+{len(skipped)}={attempted}")
    ss = pd.read_csv(Path(cfg.out_dir) / "predictions.csv", parse_dates=["target_week"])
    key = "ST04|MS003"
    same, _ = run_series(frames, {"master_style": feats["master_style"].assign(_k=_key(feats["master_style"]))[lambda d: d._k == key].drop(columns="_k")},
                         "master_style", key, pd.Timestamp(cfg.poc_origin), params)
    add("P11", "reused run_series reproduces the single-series results exactly", bool(np.allclose(
        same.sort_values(["method", "horizon"]).prediction.to_numpy(), ss.sort_values(["method", "horizon"]).prediction.to_numpy(), atol=1e-9)))
    add("P10", "V3 models, Data/processed, Data/prepared, features, single-series outputs, source Excel unchanged", pre == post, len(pre))
    return pd.DataFrame(res)

