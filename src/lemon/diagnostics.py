"""Diagnostics-only analysis of the multi-series panel (no model is trained or changed).

Reads Data/experiments/multi_series (predictions/actuals/metrics) and Data/prepared; writes only
Data/experiments/growth_diagnostics.  Historical quantities use observations dated <= the forecast origin.
Windows (weeks ending at the origin): recent13 = last 13, previous13 = the 13 before, recent26 / previous26 likewise,
level = last 52.  A window mean needs >= MIN_VALID valid weeks; a growth ratio needs previous mean > 0.
Thresholds below are analyst settings, not client rules.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lemon import feature_engineering as fe
from lemon import model_selection as ms

ROOT = fe.ROOT
MIN_VALID = {13: 10, 26: 20, 52: 26}          # minimum valid weeks per window length
GROWTH_BANDS = [(-np.inf, -0.05, "decline(<-5%)"), (-0.05, 0.05, "flat(-5..5%)"), (0.05, 0.15, "moderate(5..15%)"), (0.15, np.inf, "strong(>15%)")]
CONFIRMED = ["CONFIRMED_PARTIAL_STOCKOUT", "CONFIRMED_FULL_STOCKOUT"]
HOLIDAY_FILES = ["train_data", "gap_data", "validation_data"]      # read only for the dated holiday calendar (week + name)


@dataclass(frozen=True)
class DiagConfig:
    mc: Path = ROOT / "Data" / "experiments" / "multi_series"
    out_dir: Path = ROOT / "Data" / "experiments" / "growth_diagnostics"
    seed: int = 42
    n_boot: int = 500


# ------------------------------------------------------------------ historical quantities (<= origin only)
def _win(y: np.ndarray, a: int, b: int):
    w = y[len(y) - a: len(y) - b] if b else y[len(y) - a:]
    v = w[~np.isnan(w)]
    return (v.mean() if len(v) else np.nan), len(v)


def history_row(vals: pd.Series, origin: pd.Timestamp, weeks: pd.DatetimeIndex) -> dict:
    y = vals.reindex(weeks[weeks <= origin]).to_numpy(float)          # absent weeks stay NaN (never zero-filled)
    r13, n_r13 = _win(y, 13, 0); p13, n_p13 = _win(y, 26, 13)
    r26, n_r26 = _win(y, 26, 0); p26, n_p26 = _win(y, 52, 26)
    m52, n52 = _win(y, 52, 0)
    gr = lambda r, nr, p, npv, k: (r / p - 1) if (nr >= MIN_VALID[k] and npv >= MIN_VALID[k] and p > 0) else np.nan
    last = y[-52:]; ok = ~np.isnan(last)
    slope = np.polyfit(np.arange(52)[ok], last[ok], 1)[0] if ok.sum() >= MIN_VALID[52] else np.nan
    reason = []
    if np.isnan(gr(r13, n_r13, p13, n_p13, 13)): reason.append("growth13_NaN")
    if np.isnan(gr(r26, n_r26, p26, n_p26, 26)): reason.append("growth26_NaN")
    return dict(recent13_mean=r13, previous13_mean=p13, recent26_mean=r26, previous26_mean=p26, level52_mean=m52 if n52 >= MIN_VALID[52] else np.nan,
                growth_13=gr(r13, n_r13, p13, n_p13, 13), growth_26=gr(r26, n_r26, p26, n_p26, 26),
                level_shift_13_vs_52=(r13 / m52 - 1) if (n_r13 >= MIN_VALID[13] and n52 >= MIN_VALID[52] and m52 > 0) else np.nan,
                trend_slope_units_per_week=slope, trend_pct_per_year=(100 * slope * 52 / m52) if (not np.isnan(slope) and m52 > 0) else np.nan,
                valid_13=n_r13, valid_prev13=n_p13, valid_26=n_r26, valid_prev26=n_p26, valid_52=n52,
                completeness_52=n52 / min(52, len(y)), missing_flag=int(n52 < min(52, len(y))), growth_missing_reason=";".join(reason))


def stockout_row(frames: dict, level: str, key: str, origin: pd.Timestamp) -> dict:
    """Exposure over the 52 weeks ending at the origin, from prepared (origin-safe) fields.  Units: style-weeks."""
    spec = fe.LEVELS[level]
    d = frames[level]
    d = d[((d[spec["store"]] + "|" + d[spec["product"]]) == key) & (d.week_start_date <= origin) & (d.week_start_date > origin - pd.Timedelta(weeks=52))]
    if level == "master_style":
        ex = len(d); conf = d.stockout_status.isin(CONFIRMED).sum(); sus = (d.stockout_status == "SUSPECTED_STOCKOUT").sum()
        corr = int(d.correction_applied_flag.astype(bool).sum()); unav = int((d.correction_quality_flag == "INSUFFICIENT_COMPARABLE_HISTORY").sum())
        lost = d.estimated_lost_sales.sum(min_count=1)
        rec = d.units_sold_original.sum(); adj = d.loc[d.adjusted_demand_units.notna(), "adjusted_demand_units"].sum()
        rec_adj_basis = d.loc[d.adjusted_demand_units.notna(), "units_sold_original"].sum()
    else:
        ex = d.expected_style_count.sum(); conf = d.confirmed_stockout_style_count.sum(); sus = d.suspected_stockout_style_count.sum()
        corr = np.nan; unav = int(d.correction_unavailable_style_count.sum())
        full = d[d.adjusted_style_count == d.valid_style_count]            # weeks where every valid child has adjusted demand
        lost = (full.adjusted_demand_units - full.observed_units).sum()
        rec = d.observed_units.sum(); adj = full.adjusted_demand_units.sum(); rec_adj_basis = full.observed_units.sum()
    return dict(window_style_weeks=int(ex), confirmed_stockout_style_weeks=int(conf), suspected_stockout_style_weeks=int(sus),
                corrected_style_weeks=corr, correction_unavailable_style_weeks=unav, estimated_lost_sales=float(lost) if pd.notna(lost) else np.nan,
                recorded_units_52=float(rec), adjusted_units_same_weeks=float(adj), recorded_units_same_weeks=float(rec_adj_basis),
                confirmed_exposure_rate=conf / ex if ex else np.nan, suspected_exposure_rate=sus / ex if ex else np.nan,
                lost_sales_pct_of_recorded=float(lost) / rec_adj_basis if (pd.notna(lost) and rec_adj_basis > 0) else np.nan)


def holiday_calendar(proc: Path = ROOT / "Data" / "processed" / "master_style") -> pd.Series:
    """week_start -> holiday name (dates only; read-only use of the existing dated calendar)."""
    d = pd.concat([pd.read_csv(proc / f"{f}.csv", usecols=["week_start_date", "holiday_flag", "holiday_name"], parse_dates=["week_start_date"]) for f in HOLIDAY_FILES])
    return d[d.holiday_flag == 1].drop_duplicates("week_start_date").set_index("week_start_date").holiday_name.sort_index()


# ------------------------------------------------------------------ forecast-error diagnostics
def seasonal_bias(P: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (lvl, key, o, m), g in P.sort_values("horizon").groupby(["hierarchy_level", "series", "origin", "method"]):
        a, p = g.actual_units.to_numpy(float), g.prediction.to_numpy(float)
        e = p - a
        rows.append(dict(hierarchy_level=lvl, series=key, origin=o, method=m, n_weeks=len(a), actual_total=a.sum(), pred_total=p.sum(),
                         signed_seasonal_error=e.sum(), seasonal_bias_pct=100 * e.sum() / a.sum(), abs_seasonal_error=abs(e.sum()),
                         seasonal_wape_pct=100 * abs(e.sum()) / a.sum(), forecast_to_actual_ratio=p.sum() / a.sum(),
                         n_under_weeks=int((e < 0).sum()), n_over_weeks=int((e > 0).sum()), max_abs_weekly_error=np.abs(e).max(),
                         max_error_week=g.target_week.iloc[int(np.abs(e).argmax())], weekly_wape_pct=100 * np.abs(e).sum() / a.sum(),
                         residual_trend_units_per_week=np.polyfit(np.arange(len(e)), e, 1)[0]))
    return pd.DataFrame(rows)


def band_growth(x: pd.Series) -> pd.Series:
    out = pd.Series("missing", index=x.index, dtype=object)
    for lo, hi, name in GROWTH_BANDS:
        out[(x >= lo) & (x < hi)] = name
    return out


def corr_ci(df: pd.DataFrame, xcol: str, ycol: str, seed: int, n_boot: int):
    """Spearman with a series-clustered bootstrap CI (series, not origins, are the resampling units)."""
    d = df[[xcol, ycol, "series"]].dropna()
    if len(d) < 5:
        return np.nan, np.nan, np.nan, len(d)
    rho = d[xcol].rank().corr(d[ycol].rank())
    rng = np.random.default_rng(seed)
    groups = [g[[xcol, ycol]] for _, g in d.groupby("series")]
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        b = pd.concat([groups[i] for i in pick])
        if b[xcol].nunique() > 1 and b[ycol].nunique() > 1:
            bs.append(b[xcol].rank().corr(b[ycol].rank()))
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
    return rho, lo, hi, len(d)


def relationships(D: pd.DataFrame, cfg: DiagConfig) -> pd.DataFrame:
    rows = []
    measures = ["growth_13", "growth_26", "level_shift_13_vs_52", "trend_pct_per_year", "confirmed_exposure_rate"]
    scopes = [("overall", D)] + [(f"level={l}", g) for l, g in D.groupby("hierarchy_level")] + \
             [(f"volume_band={b}", g) for b, g in D.groupby("volume_band")] + [(f"origin={o}", g) for o, g in D.groupby("origin")]
    for scope, g in scopes:
        for meth, gm in g.groupby("method"):
            for ms_ in measures:
                rho, lo, hi, n = corr_ci(gm, ms_, "seasonal_bias_pct", cfg.seed, cfg.n_boot if scope.startswith(("overall", "level")) and ms_ in ("growth_13", "growth_26") else 0)
                rows.append(dict(analysis="spearman_vs_seasonal_bias_pct", scope=scope, method=meth, measure=ms_, group="", n_series_origins=n,
                                 n_missing=int(gm[ms_].isna().sum()), spearman=rho, ci_low=lo, ci_high=hi))
    for meth, gm in D.groupby("method"):                       # series-level view: average over origins to limit overlap
        s = gm.groupby("series").agg(seasonal_bias_pct=("seasonal_bias_pct", "mean"), growth_26=("growth_26", "mean"), series_=("series", "first"))
        rho = s.growth_26.rank().corr(s.seasonal_bias_pct.rank())
        rows.append(dict(analysis="spearman_series_level_mean_over_origins", scope="overall", method=meth, measure="growth_26", group="",
                         n_series_origins=int(s.growth_26.notna().sum()), n_missing=int(s.growth_26.isna().sum()), spearman=rho))
    for scope, g in [("overall", D)] + [(f"level={l}", g) for l, g in D.groupby("hierarchy_level")]:
        for (meth, band), gb in g.groupby(["method", "growth_band"]):
            rows.append(dict(analysis="growth_26_band", scope=scope, method=meth, measure="seasonal_bias_pct", group=band, n_series_origins=len(gb),
                             n_missing=0, median_bias_pct=gb.seasonal_bias_pct.median(), mean_bias_pct=gb.seasonal_bias_pct.mean(),
                             share_under=float((gb.signed_seasonal_error < 0).mean()), median_wape_pct=gb.seasonal_wape_pct.median()))
    return pd.DataFrame(rows)


def holiday_errors(P: pd.DataFrame, cal: pd.Series) -> pd.DataFrame:
    P = P.assign(holiday=P.target_week.map(cal), err=P.prediction - P.actual_units)
    P["is_holiday"] = P.holiday.notna()
    P["is_black_friday"] = P.holiday.fillna("").str.contains("Black Friday")
    rows = []
    def agg(analysis, group, g, meth):
        a = g.actual_units.sum()
        rows.append(dict(analysis=analysis, group=group, method=meth, n_weeks=len(g), actual_total=a, pred_total=g.prediction.sum(),
                         bias_pct=100 * g.err.sum() / a, weekly_wape_pct=100 * g.err.abs().sum() / a, mean_ratio_pred_to_actual=g.prediction.sum() / a))
    for meth, g in P.groupby("method"):
        agg("holiday_vs_non", "holiday_week", g[g.is_holiday], meth); agg("holiday_vs_non", "non_holiday_week", g[~g.is_holiday], meth)
        if g.is_black_friday.any(): agg("black_friday", "black_friday_week", g[g.is_black_friday], meth)
        for h, gh in g[g.is_holiday].groupby("holiday"): agg("by_holiday", h, gh, meth)
        for h, gh in g.groupby("horizon"): agg("by_horizon", f"h{h:02d}", gh, meth)
        for wk, gw in g.groupby(g.target_week.dt.month): agg("by_target_month", f"m{wk:02d}", gw, meth)
        top = g.assign(ae=g.err.abs()).groupby(["series", "origin"]).ae.apply(lambda s: s.nlargest(3).sum() / s.sum()).mean()
        rows.append(dict(analysis="concentration", group="mean_share_of_abs_error_in_top3_weeks", method=meth, n_weeks=len(g), weekly_wape_pct=100 * top))
    return pd.DataFrame(rows)


def anchoring(P: pd.DataFrame, H: pd.DataFrame) -> pd.DataFrame:
    w = P.groupby(["hierarchy_level", "series", "origin", "method"]).agg(pred_mean=("prediction", "mean"), actual_mean=("actual_units", "mean")).reset_index()
    w["origin"] = w.origin.astype(str)
    w = w.pivot_table(index=["hierarchy_level", "series", "origin", "actual_mean"], columns="method", values="pred_mean").reset_index()
    w = w.merge(H[["series", "origin", "recent13_mean", "recent26_mean", "level52_mean"]].assign(origin=lambda d: d.origin.astype(str)), on=["series", "origin"])
    for c in ("recent13_mean", "recent26_mean", "level52_mean"):
        w[f"M2_to_{c}"] = w["M2_lightgbm_v3_features"] / w[c]
        w[f"actual_to_{c}"] = w["actual_mean"] / w[c]
    w["M2_to_actual"] = w["M2_lightgbm_v3_features"] / w["actual_mean"]
    return w


# ------------------------------------------------------------------ orchestration
def build(frames: dict, P: pd.DataFrame, M: pd.DataFrame, sel: pd.DataFrame, cfg: DiagConfig, origins=None):
    weeks = pd.DatetimeIndex(sorted(frames["class"].week_start_date.unique()))
    origins = origins or sorted(pd.to_datetime(P.origin.unique()))
    H, S = [], []
    for r in sel.itertuples():
        vals = ms.series_values(frames, r.hierarchy_level, r.series)
        for o in origins:
            base = dict(hierarchy_level=r.hierarchy_level, series=r.series, store_id=r.store_id, origin=o.date().isoformat(), volume_band=r.volume_band)
            H.append(base | history_row(vals, o, weeks)); S.append(base | stockout_row(frames, r.hierarchy_level, r.series, o))
    return pd.DataFrame(H), pd.DataFrame(S)


def run(cfg: DiagConfig | None = None) -> dict:
    cfg = cfg or DiagConfig()
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    guard = [ROOT / "Data" / "processed", ROOT / "models", ROOT / "Data" / "prepared", ROOT / "Data" / "features_experimental",
             ROOT / "Data" / "experiments" / "single_series", ROOT / "Data" / "experiments" / "multi_series", ROOT / "Data" / "weekly_sales_forecasting.xlsx"]
    pre = fe.sha_tree(guard)
    frames = fe.load_frames(fe.FeatureConfig())
    P = pd.read_csv(cfg.mc / "series_origin_predictions.csv.gz", parse_dates=["target_week"])
    M = pd.read_csv(cfg.mc / "series_origin_metrics.csv")
    sel = pd.read_csv(cfg.mc / "panel_selection.csv")
    H, S = build(frames, P, M, sel, cfg)
    B = seasonal_bias(P)
    key = ["hierarchy_level", "series", "origin"]
    H = H[H.set_index(key).index.isin(B.set_index(key).index)].reset_index(drop=True)      # evaluated series-origins only
    S = S[S.set_index(key).index.isin(B.set_index(key).index)].reset_index(drop=True)
    pos = S.confirmed_exposure_rate[S.confirmed_exposure_rate > 0].median()                  # band cut uses exposure only, never outcomes
    S["stockout_band"] = np.where(S.confirmed_exposure_rate == 0, "none", np.where(S.confirmed_exposure_rate <= pos, "below_median_exposed", "above_median_exposed"))
    H["growth_band"] = band_growth(H.growth_26)
    D = B.merge(H.drop(columns=["store_id", "volume_band"]), on=key).merge(S[key + ["confirmed_exposure_rate", "suspected_exposure_rate", "stockout_band", "lost_sales_pct_of_recorded"]], on=key)
    D = D.merge(sel[["series", "store_id", "volume_band"]], on="series")
    R = relationships(D, cfg)
    cal = holiday_calendar()
    Hol = holiday_errors(P, cal)
    A = anchoring(P, H)
    # segment summary: matched populations (all 182 series-origins for every method), reusing the panel aggregator
    Mx = M.merge(H[key + ["growth_band"]], on=key).merge(S[key + ["stockout_band"]], on=key)
    seg = []
    for dim in ("hierarchy_level", "store_id", "volume_band", "origin", "growth_band", "stockout_band"):
        g = ms._group_metrics(Mx, [dim]); g.insert(0, "dimension", dim); g = g.rename(columns={dim: "group"})
        u = D.groupby(["method", dim]).agg(share_underforecast=("signed_seasonal_error", lambda s: (s < 0).mean()), median_bias_pct=("seasonal_bias_pct", "median")).reset_index().rename(columns={dim: "group"})
        seg.append(g.merge(u, on=["method", "group"]))
    SEG = pd.concat(seg, ignore_index=True)
    H.to_csv(out / "historical_growth.csv", index=False); B.to_csv(out / "seasonal_bias_diagnostics.csv", index=False)
    R.to_csv(out / "growth_bias_relationship.csv", index=False); S.to_csv(out / "stockout_exposure.csv", index=False)
    Hol.to_csv(out / "holiday_error_analysis.csv", index=False); SEG.to_csv(out / "segment_summary.csv", index=False)
    A.to_csv(out / "anchoring_levels.csv", index=False)
    V = validate(frames, P, M, sel, cfg, H, S, B, D, A, pre, fe.sha_tree(guard))
    V.to_csv(out / "validation_results.csv", index=False)
    return dict(H=H, S=S, B=B, D=D, R=R, Hol=Hol, A=A, SEG=SEG, V=V, cal=cal)


def validate(frames, P, M, sel, cfg, H, S, B, D, A, pre, post) -> pd.DataFrame:
    res = []
    add = lambda i, name, ok, obs="": res.append(dict(check=i, item=name, status="PASS" if ok else "FAIL", observed=obs))
    add("D1", "original predictions/actuals/metrics files unchanged (hash)", pre == post, len(pre))
    # actuals in the panel equal the prepared series values at the target weeks
    bad = 0
    for (lvl, key), g in P[P.method == "M0_seasonal_naive"].groupby(["hierarchy_level", "series"]):
        v = ms.series_values(frames, lvl, key).reindex(g.target_week)
        bad += int((~np.isclose(v.to_numpy(float), g.actual_units.to_numpy(float), equal_nan=False)).sum())
    add("D2", "panel actuals equal prepared valid observations", bad == 0, f"mismatches={bad}")
    # no future leakage: rewrite everything after each origin, recompute history + stockout rows, compare
    origins = sorted(pd.to_datetime(P.origin.unique()))
    same, n = True, 0
    for o in (origins[0], origins[3], origins[-1]):
        alt = fe.perturb_after(frames, o)
        sub = sel.iloc[::3]
        alt_w = pd.DatetimeIndex(sorted(alt["class"].week_start_date.unique()))
        for r in sub.itertuples():
            a = history_row(ms.series_values(frames, r.hierarchy_level, r.series), o, alt_w)
            b = history_row(ms.series_values(alt, r.hierarchy_level, r.series), o, alt_w)
            sa, sb = stockout_row(frames, r.hierarchy_level, r.series, o), stockout_row(alt, r.hierarchy_level, r.series, o)
            same &= all(np.isclose(float(a[k]), float(b[k]), equal_nan=True) for k in a if k != "growth_missing_reason") and \
                    all(np.isclose(float(sa[k]), float(sb[k]), equal_nan=True) for k in sa)
            n += 1
    add("D3", "post-origin data rewritten (3 origins): growth, level, trend and stockout exposure unchanged", bool(same), f"{n} series-origin checks")
    g = P.groupby(["series", "origin", "method"]).agg(a=("actual_units", "sum"), p=("prediction", "sum"), n=("horizon", "size")).reset_index()
    m = B.merge(g, on=["series", "origin", "method"])
    add("D4", "13-week seasonal totals correct", bool((m.n == 13).all() and np.allclose(m.pred_total, m.p) and np.allclose(m.actual_total, m.a)), len(m))
    x = B.merge(M[["series", "origin", "method", "bias_units"]], on=["series", "origin", "method"])
    add("D5", "signed bias = (pred-actual)/actual; signed error matches the panel metrics file",
        bool(np.allclose(m.seasonal_bias_pct, 100 * (m.p - m.a) / m.a) and np.allclose(x.signed_seasonal_error, x.bias_units)))
    add("D6", "no duplicate series-origin(-method) keys", not B.duplicated(["series", "origin", "method"]).any() and not H.duplicated(["series", "origin"]).any() and not S.duplicated(["series", "origin"]).any())
    finite = np.isfinite(H.select_dtypes("number").fillna(0).to_numpy()).all()
    add("D7", "growth values safe: no inf; NaN only with a reason", bool(finite and (H.growth_26.notna() | H.growth_missing_reason.str.contains("growth26_NaN")).all()),
        f"growth_26 missing={int(H.growth_26.isna().sum())}/{len(H)}, growth_13 missing={int(H.growth_13.isna().sum())}")
    ms_rows = S[S.hierarchy_level == "master_style"]
    add("D8", "no fabricated corrections: lost-sales only from prepared estimates; corrected weeks <= confirmed weeks",
        bool((ms_rows.corrected_style_weeks <= ms_rows.confirmed_stockout_style_weeks).all() and (ms_rows.loc[ms_rows.corrected_style_weeks == 0, "estimated_lost_sales"].fillna(0) == 0).all()))
    add("D9", "valid-observation counts within window lengths", bool((H.valid_13.le(13) & H.valid_26.le(26) & H.valid_52.le(52)).all()))
    key = ["hierarchy_level", "series", "origin"]
    again = build(frames, P, M, sel, cfg)[0]
    a = again.merge(H[key], on=key).sort_values(key).reset_index(drop=True)
    b = H.drop(columns=["growth_band"]).sort_values(key).reset_index(drop=True)
    add("D10", "deterministic (re-run of historical calculations identical)", bool(a[b.columns].equals(b)), len(b))
    return pd.DataFrame(res)


def yoy_check(frames: dict, B: pd.DataFrame, sel: pd.DataFrame, out: Path | None = None) -> pd.DataFrame:
    """Year-over-year growth known at the origin (last 26 weeks vs the same 26 weeks a year earlier; needs 78 weeks of
    history, so only origins >= 2025-06-30) compared with M2 seasonal bias.  Also reports the realised target-season
    uplift (outcome side, descriptive only - never a feature)."""
    weeks = pd.DatetimeIndex(sorted(frames["class"].week_start_date.unique()))
    rows = []
    for r in sel.itertuples():
        v = ms.series_values(frames, r.hierarchy_level, r.series)
        for o in sorted(B.origin.unique()):
            y = v.reindex(weeks[weeks <= pd.Timestamp(o)]).to_numpy(float)
            if len(y) < 78:
                continue
            cur, prev = y[-26:], y[-78:-52]
            ok = (~np.isnan(cur)).sum() >= MIN_VALID[26] and (~np.isnan(prev)).sum() >= MIN_VALID[26] and np.nanmean(prev) > 0
            rows.append(dict(hierarchy_level=r.hierarchy_level, series=r.series, origin=o, yoy_growth_26=np.nanmean(cur) / np.nanmean(prev) - 1 if ok else np.nan))
    Y = pd.DataFrame(rows).merge(B[B.method == "M2_lightgbm_v3_features"][["series", "origin", "seasonal_bias_pct", "forecast_to_actual_ratio"]], on=["series", "origin"])
    if out is not None:
        Y.to_csv(Path(out) / "yoy_growth_check.csv", index=False)
    return Y


def yoy_growth(values: pd.Series, origin: pd.Timestamp, weeks: pd.DatetimeIndex, min_pairs: int = 20) -> dict:
    """Leakage-safe YoY growth at ``origin``.  Recent window = the 26 weeks ending at the origin; prior window = the same
    26 calendar weeks 364 days earlier.  Growth uses only week pairs valid in BOTH windows (so partial totals,
    pre-launch and missing weeks cannot bias the ratio); nothing is imputed.  Needs >= min_pairs valid pairs."""
    recent = pd.DatetimeIndex([origin - pd.Timedelta(weeks=i) for i in range(25, -1, -1)])
    prior = recent - pd.Timedelta(days=364)
    out = dict(recent_26w_units=np.nan, prior_year_26w_units=np.nan, n_valid_recent=0, n_valid_prior=0, n_pairs=0,
               paired_recent_units=np.nan, paired_prior_units=np.nan, yoy_growth=np.nan, quality="UNAVAILABLE", reason="")
    if prior.min() < weeks.min() or recent.max() > origin:
        out["reason"] = "INSUFFICIENT_HISTORY"; return out
    r, p = values.reindex(recent).to_numpy(float), values.reindex(prior).to_numpy(float)
    both = ~np.isnan(r) & ~np.isnan(p)
    out.update(recent_26w_units=float(np.nansum(r)), prior_year_26w_units=float(np.nansum(p)), n_valid_recent=int((~np.isnan(r)).sum()),
               n_valid_prior=int((~np.isnan(p)).sum()), n_pairs=int(both.sum()),
               paired_recent_units=float(r[both].sum()), paired_prior_units=float(p[both].sum()))
    if both.sum() < min_pairs:
        out["reason"] = "INSUFFICIENT_VALID_PAIRS"; return out
    if out["paired_prior_units"] <= 0:
        out["reason"] = "ZERO_OR_NEGATIVE_PRIOR"; return out
    out.update(yoy_growth=out["paired_recent_units"] / out["paired_prior_units"] - 1, quality="FULL" if both.sum() == 26 else "PARTIAL")
    return out
