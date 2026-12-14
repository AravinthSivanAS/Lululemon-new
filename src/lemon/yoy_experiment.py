"""One pre-declared experiment: scale existing M2 predictions by (1 + YoY growth known at the origin).

No model is retrained or modified; baseline predictions come unchanged from Data/experiments/multi_series.
Writes only Data/experiments/yoy_adjustment.

Pre-declared (before any adjusted result was computed):
  * growth_factor = 1 + yoy_growth (diagnostics.yoy_growth, >=20 valid week pairs); no growth -> series-origin excluded
  * factor bounds [0.5, 2.0] as a safety net; the number clipped is reported (observed diagnostic growth range was far inside)
  * success criteria C1..C6 below; outcome PROMISING (all pass) / NOT_SUPPORTED (C1 or C2 fails) / MIXED (otherwise)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lemon import diagnostics as dg
from lemon import feature_engineering as fe
from lemon import model_selection as ms

ROOT = fe.ROOT
BASE, ADJ = "M2_BASELINE", "M2_YOY_ADJUSTED"
M2 = "M2_lightgbm_v3_features"


@dataclass(frozen=True)
class YoYConfig:
    mc: Path = ROOT / "Data" / "experiments" / "multi_series"
    out_dir: Path = ROOT / "Data" / "experiments" / "yoy_adjustment"
    min_pairs: int = 20
    factor_min: float = 0.5
    factor_max: float = 2.0
    severe_over_bias_pct: float = 25.0       # C4: series-origin seasonal bias above this counts as severe overforecast
    severe_over_share_max: float = 0.10      # C4: at most 10% of series-origins may be severe
    min_origins_improved: int = 3            # C5: of the evaluated origins
    max_level_worsening_pts: float = 1.0     # C6: no hierarchy level may worsen by more than this; >=2 of 3 must improve


def growth_factors(frames, sel, origins, cfg: YoYConfig) -> pd.DataFrame:
    weeks = pd.DatetimeIndex(sorted(frames["class"].week_start_date.unique()))
    rows = []
    for r in sel.itertuples():
        v = ms.series_values(frames, r.hierarchy_level, r.series)
        for o in origins:
            g = dg.yoy_growth(v, o, weeks, cfg.min_pairs)
            raw = 1 + g["yoy_growth"]
            rows.append(dict(hierarchy_level=r.hierarchy_level, series=r.series, store_id=r.store_id, volume_band=r.volume_band,
                             origin=o.date().isoformat(), **g, growth_factor_raw=raw,
                             growth_factor=float(np.clip(raw, cfg.factor_min, cfg.factor_max)) if pd.notna(raw) else np.nan,
                             clipped_flag=bool(pd.notna(raw) and not (cfg.factor_min <= raw <= cfg.factor_max))))
    f = pd.DataFrame(rows)
    f["growth_band"] = np.where(f.yoy_growth.isna(), "unavailable", dg.band_growth(f.yoy_growth))
    return f


def freeze_keys(F: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    p = P[P.method == M2].groupby(["series", "origin"]).agg(n=("horizon", "size"), act=("actual_units", lambda s: s.notna().sum()),
                                                          pred_ok=("prediction", lambda s: (s.notna() & (s >= 0)).all())).reset_index()
    k = F[["hierarchy_level", "series", "store_id", "volume_band", "origin", "quality", "reason", "n_pairs", "yoy_growth", "growth_band"]].merge(
        p, on=["series", "origin"], how="left")
    ok_pred = (k.n == 13) & (k.act == 13) & k.pred_ok.fillna(False)
    k["included_flag"] = ok_pred & k.yoy_growth.notna()
    k["exclusion_reason"] = np.where(k.included_flag, "", np.where(~ok_pred, "M2_PREDICTIONS_OR_ACTUALS_INCOMPLETE", k.reason.replace("", "YOY_UNAVAILABLE")))
    return k.drop(columns=["n", "act", "pred_ok"])


def adjust(P: pd.DataFrame, K: pd.DataFrame, F: pd.DataFrame) -> pd.DataFrame:
    inc = K[K.included_flag][["series", "origin"]].merge(F[["series", "origin", "growth_factor"]], on=["series", "origin"])
    b = P[P.method == M2].merge(inc, on=["series", "origin"])
    base = b.assign(variant=BASE, growth_factor=1.0)
    adj = b.assign(variant=ADJ, prediction=b.prediction * b.growth_factor)
    cols = ["hierarchy_level", "series", "store_id", "product_id", "origin", "forecast_origin", "target_week", "horizon", "actual_units", "variant",
            "prediction", "growth_factor", "volume_band"]
    return pd.concat([base, adj], ignore_index=True)[cols]


def run_metrics(A: pd.DataFrame, K: pd.DataFrame) -> pd.DataFrame:
    gb = K.set_index(["series", "origin"]).growth_band
    rows = []
    for (v, key, o), g in A.groupby(["variant", "series", "origin"]):
        rows.append(dict(method=v, series=key, origin=o, hierarchy_level=g.hierarchy_level.iloc[0], store_id=g.store_id.iloc[0],
                         volume_band=g.volume_band.iloc[0], growth_band=gb[(key, o)], **ms._sums(g)))
    R = pd.DataFrame(rows)
    R["bias_pct_run"] = 100 * (R.pred_total - R.actual_total) / R.actual_total
    return R


def compare(R: pd.DataFrame, by: list, cfg: YoYConfig) -> pd.DataFrame:
    if not by:
        R, by = R.assign(all="all"), ["all"]
    g = ms._group_metrics(R, by)
    extra = R.groupby(by + ["method"]).agg(share_underforecast=("bias_pct_run", lambda s: (s < 0).mean()), share_overforecast=("bias_pct_run", lambda s: (s > 0).mean()),
                                          share_severe_over=("bias_pct_run", lambda s: (s > cfg.severe_over_bias_pct).mean())).reset_index()
    g = g.merge(extra, on=by + ["method"])
    key = by
    b = g[g.method == BASE].set_index(key); a = g[g.method == ADJ].set_index(key)
    d = pd.DataFrame({"n_series_origins": b.n_series_origins, "actual_total": b.actual_total,
                      "wape_baseline_pct": b.panel_seasonal_wape_pct, "wape_adjusted_pct": a.panel_seasonal_wape_pct,
                      "wape_change_pts": a.panel_seasonal_wape_pct - b.panel_seasonal_wape_pct,
                      "weekly_wape_baseline_pct": b.panel_weekly_wape_pct, "weekly_wape_adjusted_pct": a.panel_weekly_wape_pct,
                      "bias_baseline_pct": b.bias_pct, "bias_adjusted_pct": a.bias_pct, "abs_bias_change_pts": a.bias_pct.abs() - b.bias_pct.abs(),
                      "mae_baseline": b.mae, "mae_adjusted": a.mae, "rmse_baseline": b.rmse, "rmse_adjusted": a.rmse,
                      "mape_nonzero_baseline_pct": b.mape_nonzero_pct, "mape_nonzero_adjusted_pct": a.mape_nonzero_pct,
                      "coverage_baseline": b.coverage, "coverage_adjusted": a.coverage,
                      "under_share_baseline": b.share_underforecast, "under_share_adjusted": a.share_underforecast,
                      "over_share_baseline": b.share_overforecast, "over_share_adjusted": a.share_overforecast,
                      "severe_over_share_baseline": b.share_severe_over, "severe_over_share_adjusted": a.share_severe_over}).reset_index()
    return d


def criteria(overall: pd.Series, by_origin: pd.DataFrame, by_level: pd.DataFrame, cfg: YoYConfig) -> pd.DataFrame:
    c = [("C1", "seasonal WAPE decreases", overall.wape_change_pts < 0, f"{overall.wape_baseline_pct:.1f}% -> {overall.wape_adjusted_pct:.1f}%"),
         ("C2", "absolute signed bias decreases", overall.abs_bias_change_pts < 0, f"{overall.bias_baseline_pct:.1f}% -> {overall.bias_adjusted_pct:.1f}%"),
         ("C3", "coverage unchanged", overall.coverage_baseline == overall.coverage_adjusted, f"{overall.coverage_adjusted:.2f}"),
         ("C4", f"severe overforecast (bias>+{cfg.severe_over_bias_pct:.0f}%) in <= {cfg.severe_over_share_max:.0%} of series-origins",
          overall.severe_over_share_adjusted <= cfg.severe_over_share_max, f"{overall.severe_over_share_adjusted:.1%} (baseline {overall.severe_over_share_baseline:.1%})"),
         ("C5", f"WAPE improves in >= {cfg.min_origins_improved} of {len(by_origin)} origins", (by_origin.wape_change_pts < 0).sum() >= cfg.min_origins_improved,
          f"{int((by_origin.wape_change_pts < 0).sum())}/{len(by_origin)}"),
         ("C6", f"WAPE improves in >= 2 of 3 levels and none worsens by > {cfg.max_level_worsening_pts} pt",
          (by_level.wape_change_pts < 0).sum() >= 2 and (by_level.wape_change_pts <= cfg.max_level_worsening_pts).all(),
          ", ".join(f"{r.hierarchy_level}:{r.wape_change_pts:+.1f}" for r in by_level.itertuples()))]
    return pd.DataFrame(c, columns=["criterion", "description", "pass", "observed"])


def run(cfg: YoYConfig | None = None) -> dict:
    cfg = cfg or YoYConfig()
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    guard = [ROOT / "Data" / "processed", ROOT / "models", ROOT / "Data" / "prepared", ROOT / "Data" / "features_experimental",
             ROOT / "Data" / "experiments" / "single_series", ROOT / "Data" / "experiments" / "multi_series",
             ROOT / "Data" / "experiments" / "growth_diagnostics", ROOT / "Data" / "weekly_sales_forecasting.xlsx"]
    pre = fe.sha_tree(guard)
    frames = fe.load_frames(fe.FeatureConfig())
    P = pd.read_csv(cfg.mc / "series_origin_predictions.csv.gz", parse_dates=["target_week", "forecast_origin"])
    sel = pd.read_csv(cfg.mc / "panel_selection.csv")
    origins = sorted(pd.to_datetime(P.origin.unique()))
    F = growth_factors(frames, sel, origins, cfg)
    K = freeze_keys(F, P)
    A = adjust(P, K, F)
    R = run_metrics(A, K)
    overall = compare(R, [], cfg)
    seg = pd.concat([compare(R, [d], cfg).rename(columns={d: "group"}).assign(dimension=d) for d in
                     ("origin", "hierarchy_level", "store_id", "volume_band", "growth_band")], ignore_index=True)
    # sensitivity (not candidates): tighter bounds; and excluding the top decile of historical growth (population noted)
    sens = []
    for lo, hi in ((0.8, 1.3), (0.9, 1.15)):
        R2 = R.copy(); Aa = A.copy()
        Aa.loc[Aa.variant == ADJ, "prediction"] = A[A.variant == BASE].prediction.to_numpy() * np.clip(A[A.variant == ADJ].growth_factor.to_numpy(), lo, hi)
        s = compare(run_metrics(Aa, K), [], cfg).assign(scenario=f"factor clipped to [{lo},{hi}] (sensitivity)", population="same 104 keys")
        sens.append(s)
    top = F.yoy_growth.quantile(0.9)
    drop = set(map(tuple, F[F.yoy_growth >= top][["series", "origin"]].to_numpy()))
    Rd = R[~R.set_index(["series", "origin"]).index.isin(drop)]
    sens.append(compare(Rd, [], cfg).assign(scenario="excluding top decile of historical YoY growth (sensitivity)", population=f"{Rd.groupby(['series','origin']).ngroups} keys"))
    main = overall.assign(scenario="primary: factor = 1 + YoY, bounds [0.5, 2.0]", population=f"{R.groupby(['series','origin']).ngroups} matched keys")
    cmp_all = pd.concat([main] + sens, ignore_index=True)
    by_o, by_l = seg[seg.dimension == "origin"], seg[seg.dimension == "hierarchy_level"].rename(columns={"group": "hierarchy_level"})
    crit = criteria(overall.iloc[0], by_o, by_l, cfg)
    verdict = "NOT_SUPPORTED" if not (crit.loc[crit.criterion.isin(["C1", "C2"]), "pass"].all()) else ("PROMISING" if crit["pass"].all() else "MIXED")
    F.to_csv(out / "yoy_growth_factors.csv", index=False); K.to_csv(out / "matched_evaluation_keys.csv", index=False)
    A.to_csv(out / "adjusted_predictions.csv.gz", index=False, compression="gzip")
    cmp_all.to_csv(out / "comparison_metrics.csv", index=False); seg.to_csv(out / "segment_comparison.csv", index=False)
    V = validate(frames, P, sel, F, K, A, R, overall, cfg, pre, fe.sha_tree(guard), origins)
    V.to_csv(out / "validation_results.csv", index=False)
    write_findings(out, cfg, F, K, overall.iloc[0], cmp_all, seg, crit, verdict, V)
    return dict(F=F, K=K, A=A, R=R, overall=overall, seg=seg, cmp=cmp_all, crit=crit, verdict=verdict, V=V)


def validate(frames, P, sel, F, K, A, R, overall, cfg, pre, post, origins) -> pd.DataFrame:
    res = []
    add = lambda i, name, ok, obs="": res.append(dict(check=i, item=name, status="PASS" if ok else "FAIL", observed=obs))
    add("Y1", "original M2 predictions, models and all earlier experiment outputs unchanged (hash)", pre == post, len(pre))
    b = A[A.variant == BASE].merge(P[P.method == M2][["series", "origin", "horizon", "prediction"]], on=["series", "origin", "horizon"], suffixes=("", "_orig"))
    add("Y2", "baseline rows equal the original M2 predictions exactly", len(b) == (A.variant == BASE).sum() and np.array_equal(b.prediction, b.prediction_orig))
    # leakage: rewrite everything after each origin, recompute growth factors, compare
    alt_ok, n = True, 0
    weeks = pd.DatetimeIndex(sorted(frames["class"].week_start_date.unique()))
    for o in origins:
        alt = fe.perturb_after(frames, o)
        for r in sel.itertuples():
            a = dg.yoy_growth(ms.series_values(frames, r.hierarchy_level, r.series), o, weeks, cfg.min_pairs)
            c = dg.yoy_growth(ms.series_values(alt, r.hierarchy_level, r.series), o, weeks, cfg.min_pairs)
            alt_ok &= all((a[k] == c[k]) or (isinstance(a[k], float) and np.isnan(a[k]) and np.isnan(c[k])) for k in a); n += 1
    add("Y3", "post-origin data rewritten: YoY inputs, growth and factors unchanged (all origins x series)", bool(alt_ok), f"{n} checks")
    # independent window recomputation with explicit dates
    bad = 0
    for r in F[F.quality != "UNAVAILABLE"].sample(40, random_state=3).itertuples():
        v = ms.series_values(frames, r.hierarchy_level, r.series); o = pd.Timestamp(r.origin)
        cur = [v.get(o - pd.Timedelta(weeks=i), np.nan) for i in range(26)]
        prv = [v.get(o - pd.Timedelta(weeks=i + 52), np.nan) for i in range(26)]
        pairs = [(x, y) for x, y in zip(cur, prv) if pd.notna(x) and pd.notna(y)]
        bad += int(not np.isclose(sum(x for x, _ in pairs) / sum(y for _, y in pairs) - 1, r.yoy_growth))
    add("Y4", "YoY windows (26 recent weeks vs the same weeks 52 weeks earlier, paired) match independent recompute", bad == 0, f"mismatches={bad}/40")
    legacy = dg.yoy_check(frames, pd.read_csv(ROOT / "Data" / "experiments" / "growth_diagnostics" / "seasonal_bias_diagnostics.csv"), sel)
    m = F.merge(legacy[["series", "origin", "yoy_growth_26"]], on=["series", "origin"])
    full = m[m.quality == "FULL"]
    add("Y5", "new YoY equals the earlier diagnostic yoy_check where all 26 pairs are valid", bool(np.allclose(full.yoy_growth, full.yoy_growth_26)), f"{len(full)} keys")
    g = A.groupby(["variant", "series", "origin"]).agg(n=("horizon", "size"), hmin=("horizon", "min"), hmax=("horizon", "max"))
    add("Y6", "horizons 53-65, 13 weeks per key and variant", bool((g.n == 13).all() and (g.hmin == 53).all() and (g.hmax == 65).all()))
    tw = A.groupby(["variant", "series", "origin"]).target_week.apply(lambda s: tuple(s.sort_values()))
    keys_b, keys_a = set(tw[BASE].index), set(tw[ADJ].index)
    add("Y7", "identical evaluation keys and target weeks for baseline and adjusted", keys_b == keys_a and all(tw[BASE][k] == tw[ADJ][k] for k in keys_b),
        f"{len(keys_b)} keys; frozen={int(K.included_flag.sum())}")
    add("Y8", "complete 13-week actuals for every evaluated key", bool(A.actual_units.notna().all()))
    add("Y9", "no negative/missing predictions; growth factors > 0 and inside bounds", bool((A.prediction >= 0).all() and A.prediction.notna().all() and A.growth_factor.between(cfg.factor_min, cfg.factor_max).all()))
    add("Y10", "no duplicate (variant, series, origin, horizon) keys", not A.duplicated(["variant", "series", "origin", "horizon"]).any() and not F.duplicated(["series", "origin"]).any())
    per = A.groupby(["variant", "series", "origin"]).agg(p=("prediction", "sum"), a=("actual_units", "sum"))
    w = per.assign(e=(per.p - per.a).abs()).groupby("variant").agg(e=("e", "sum"), a=("a", "sum"))
    mine = (100 * w.e / w.a)
    add("Y11", "panel seasonal WAPE equals independent recompute", bool(np.isclose(mine[BASE], overall.wape_baseline_pct.iloc[0]) and np.isclose(mine[ADJ], overall.wape_adjusted_pct.iloc[0])))
    ref = pd.read_csv(cfg.mc / "series_origin_metrics.csv").query("method == @M2").merge(K[K.included_flag][["series", "origin"]], on=["series", "origin"])
    rb = R[R.method == BASE].merge(ref[["series", "origin", "abs_season_err", "actual_total"]], on=["series", "origin"], suffixes=("", "_ref"))
    add("Y12", "baseline metrics reproduce the earlier multi-series M2 results on the same keys", bool(np.allclose(rb.abs_season_err, rb.abs_season_err_ref) and np.allclose(rb.actual_total, rb.actual_total_ref)), f"{len(rb)} keys")
    again = adjust(P, K, F)
    add("Y13", "deterministic rerun identical", bool(again.reset_index(drop=True).equals(A.reset_index(drop=True))))
    add("Y14", "clipping documented: number of clipped factors", True, f"{int(F.clipped_flag.sum())} of {int(F.yoy_growth.notna().sum())} available")
    return pd.DataFrame(res)


def write_findings(out, cfg, F, K, o, cmp_all, seg, crit, verdict, V):
    inc, exc = K[K.included_flag], K[~K.included_flag]
    lines = [f"# YoY growth-adjustment experiment: {verdict}", "",
             "Hypothesis only (not an approved correction): adjusted = existing M2 prediction x (1 + YoY growth known at the origin). "
             "M2 models were not retrained or changed. Origins overlap, so this is a correlated development backtest, not independent validation.", "",
             f"Population frozen before evaluation: {len(inc)} series-origin keys ({inc.series.nunique()} series, origins {', '.join(sorted(inc.origin.unique()))}). "
             f"Excluded {len(exc)}: " + "; ".join(f"{k}={v}" for k, v in exc.exclusion_reason.value_counts().items()) + ". "
             f"Factors clipped to [{cfg.factor_min}, {cfg.factor_max}]: {int(F.clipped_flag.sum())}.", "",
             "## Matched result (same keys, same target weeks)", "",
             f"| Metric | M2 baseline | M2 YoY adjusted |", "|---|---|---|",
             f"| Seasonal WAPE | {o.wape_baseline_pct:.1f}% | {o.wape_adjusted_pct:.1f}% ({o.wape_change_pts:+.1f} pts) |",
             f"| Weekly WAPE | {o.weekly_wape_baseline_pct:.1f}% | {o.weekly_wape_adjusted_pct:.1f}% |",
             f"| Signed bias | {o.bias_baseline_pct:.1f}% | {o.bias_adjusted_pct:.1f}% |",
             f"| MAE / RMSE | {o.mae_baseline:.2f} / {o.rmse_baseline:.2f} | {o.mae_adjusted:.2f} / {o.rmse_adjusted:.2f} |",
             f"| Under / over-forecast share | {o.under_share_baseline:.0%} / {o.over_share_baseline:.0%} | {o.under_share_adjusted:.0%} / {o.over_share_adjusted:.0%} |",
             f"| Severe over (>+{cfg.severe_over_bias_pct:.0f}% bias) share | {o.severe_over_share_baseline:.1%} | {o.severe_over_share_adjusted:.1%} |", "",
             "These four origins are not comparable with the earlier 7-origin M2 figure (23.6%).", "",
             "## Pre-declared criteria", "", "| | Criterion | Pass | Observed |", "|---|---|---|---|"]
    lines += [f"| {r.criterion} | {r.description} | {'yes' if r['pass'] else 'no'} | {r.observed} |" for _, r in crit.iterrows()]
    seg_o = seg[seg.dimension == "origin"]
    lines += ["", "## By origin / level / volume (WAPE change in pts; negative = better)", ""]
    for d in ("origin", "hierarchy_level", "volume_band", "store_id", "growth_band"):
        s = seg[seg.dimension == d]
        lines.append(f"- {d}: " + "; ".join(f"{r.group} {r.wape_change_pts:+.1f} (bias {r.bias_baseline_pct:.0f}% -> {r.bias_adjusted_pct:.0f}%, n={r.n_series_origins})" for r in s.itertuples()))
    lines += ["", "## Sensitivity (not candidates)", ""]
    lines += [f"- {r.scenario} [{r.population}]: WAPE {r.wape_baseline_pct:.1f}% -> {r.wape_adjusted_pct:.1f}%, bias {r.bias_baseline_pct:.1f}% -> {r.bias_adjusted_pct:.1f}%" for r in cmp_all.iloc[1:].itertuples()]
    lines += ["", f"Validation: {int((V.status == 'PASS').sum())}/{len(V)} checks pass.", "",
              "Limitations: 26 series, 4 overlapping origins; one-year growth is applied to a forecast 53-65 weeks ahead and assumes growth persists; "
              "factors come from the same series' history (no cross-series shrinkage); the M2 training data are unchanged. "
              "The result does not by itself justify replacing M2."]
    (out / "experiment_findings.md").write_text("\n".join(lines), encoding="utf-8")
