"""Untouched-series holdout test of the pre-declared YoY adjustment (M2 vs M2_YOY).

Reuses model_selection (selection, gating, M2 fit), yoy_experiment (factors, metrics, criteria) and diagnostics.yoy_growth
without changing them.  Writes only Data/experiments/holdout_validation.  Nothing is tuned on holdout accuracy: the
selection and protocol are written (and hashed) before any prediction or metric is computed.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lemon import diagnostics as dg
from lemon import feature_engineering as fe
from lemon import model_selection as ms
from lemon import yoy_experiment as ye

ROOT = fe.ROOT


@dataclass(frozen=True)
class HoldoutConfig:
    out_dir: Path = ROOT / "Data" / "experiments" / "holdout_validation"
    dev_panel: Path = ROOT / "Data" / "experiments" / "multi_series" / "panel_selection.csv"
    dev_result: Path = ROOT / "Data" / "experiments" / "yoy_adjustment" / "comparison_metrics.csv"
    cutoff: str = "2025-06-30"
    origins: tuple = ("2025-06-30", "2025-07-28", "2025-08-25", "2025-09-29")
    sizes: tuple = (("class", 6), ("subclass", 10), ("master_style", 14))


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze(cfg, feats, frames, scfg, ycfg) -> pd.DataFrame:
    dev = frozenset(pd.read_csv(cfg.dev_panel).series)
    sel = ms.select_panel(feats, frames, frames["registry"], pd.Timestamp(cfg.cutoff), dict(cfg.sizes), exclude=dev)
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out / "holdout_selection.csv", index=False)
    protocol = dict(
        purpose="Independent holdout of the YoY growth adjustment; series disjoint from the 26 development-panel series",
        selection_cutoff=cfg.cutoff, origins=list(cfg.origins), targets=dict(cfg.sizes),
        selection_rules=("Candidates: series with PREDICT features at the cutoff and (aggregates) feature_quality OK / (master style) registry-eligible; "
                         "development series removed; volume tercile = rank of 52-week mean at the cutoff within the remaining pool; "
                         "round-robin low/medium/high; greedy diversity over demand class, store, parent groups; ties by series key. "
                         "No actuals, predictions, WAPE or bias are used."),
        development_series_excluded=len(dev), development_series_sha256=hashlib.sha256("|".join(sorted(dev)).encode()).hexdigest(),
        selection_file_sha256=_sha(out / "holdout_selection.csv"),
        m2=dict(params="unchanged V3 LightGBM parameters (models/lightgbm_v3_ST01_MS001.pkl read-only)", train_horizons=[1, 65], predict_horizons=[53, 65]),
        yoy=dict(window_weeks=26, prior_offset_days=364, min_valid_pairs=ycfg.min_pairs, factor_min=ycfg.factor_min, factor_max=ycfg.factor_max,
                 factor="paired recent_26w_units / prior_year_26w_units"),
        criteria="C1-C6 exactly as pre-declared in yoy_experiment (WAPE and |bias| down, coverage unchanged, severe over >+25% in <=10% of runs, "
                 ">=3 of 4 origins improve, >=2 of 3 levels improve and none worsens >1pt)",
        generalization_rule="GENERALIZED if all of C1-C6 pass; PARTIAL if only C1 and C2 pass; NOT_GENERALIZED otherwise",
        tuning="none")
    (out / "holdout_protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True), encoding="utf-8")
    return sel


def build_predictions(frames, feats, sel, origins, params, scfg):
    keys = {l: set(sel[sel.hierarchy_level == l].series) for l, _ in HoldoutConfig().sizes}
    cached = {}
    for l, f in feats.items():
        f = f.assign(_k=ms._key(f))
        cached[l] = f[f._k.isin(keys[l])].copy()
    preds, skipped = [], {}
    for r in sel.itertuples():
        for o in origins:
            try:
                p, why = ms.run_one(frames, cached, r.hierarchy_level, r.series, o, params, scfg, require_baselines=False)
            except Exception as e:
                p, why = None, f"RUN_ERROR:{type(e).__name__}"
            if p is None:
                skipped[(r.series, o.date().isoformat())] = why; continue
            preds.append(p[p.method == ms.METHODS[2]].assign(series=r.series, origin=o.date().isoformat(), volume_band=r.volume_band, demand_class=r.demand_class))
    return pd.concat(preds, ignore_index=True), skipped, cached


def run(cfg: HoldoutConfig | None = None) -> dict:
    cfg = cfg or HoldoutConfig()
    scfg, ycfg = ms.SelectionConfig(), ye.YoYConfig()
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    guard = [ROOT / "Data" / "processed", ROOT / "models", ROOT / "Data" / "prepared", ROOT / "Data" / "features_experimental",
             *[ROOT / "Data" / "experiments" / d for d in ("single_series", "multi_series", "growth_diagnostics", "yoy_adjustment")],
             ROOT / "Data" / "weekly_sales_forecasting.xlsx"]
    pre = fe.sha_tree(guard)
    frames = fe.load_frames(fe.FeatureConfig())
    feats = ms.load_features(scfg)
    sel = freeze(cfg, feats, frames, scfg, ycfg)                         # frozen BEFORE any prediction / metric
    frozen_hash = _sha(out / "holdout_selection.csv")
    origins = [pd.Timestamp(o) for o in cfg.origins]
    params = ms.v3_params(scfg.v3_model)
    P, skipped, cached = build_predictions(frames, feats, sel, origins, params, scfg)
    F = ye.growth_factors(frames, sel, origins, ycfg)
    K = ye.freeze_keys(F, P)
    reason = K.apply(lambda r: skipped.get((r.series, r.origin), r.exclusion_reason), axis=1)
    K["exclusion_reason"] = np.where(K.included_flag, "", reason)
    A = ye.adjust(P, K, F)
    R = ye.run_metrics(A, K)
    overall = ye.compare(R, [], ycfg).drop(columns=["all"])
    seg = pd.concat([ye.compare(R, [d], ycfg).rename(columns={d: "group"}).assign(dimension=d)
                     for d in ("hierarchy_level", "store_id", "volume_band", "origin", "growth_band")], ignore_index=True)
    crit = ye.criteria(overall.iloc[0], seg[seg.dimension == "origin"], seg[seg.dimension == "hierarchy_level"].rename(columns={"group": "hierarchy_level"}), ycfg)
    verdict = "GENERALIZED" if crit["pass"].all() else ("PARTIAL" if crit.loc[crit.criterion.isin(["C1", "C2"]), "pass"].all() else "NOT_GENERALIZED")
    A.to_csv(out / "holdout_predictions.csv.gz", index=False, compression="gzip")
    overall.assign(population=f"{R.groupby(['series', 'origin']).ngroups} matched keys", verdict=verdict).to_csv(out / "holdout_metrics.csv", index=False)
    seg.to_csv(out / "holdout_segment_summary.csv", index=False)
    K.to_csv(out / "holdout_evaluation_keys.csv", index=False)
    F.to_csv(out / "holdout_yoy_factors.csv", index=False)
    V = validate(cfg, frames, feats, cached, sel, P, F, K, A, R, overall, params, scfg, ycfg, origins, pre, fe.sha_tree(guard), frozen_hash)
    V.to_csv(out / "holdout_validation.csv", index=False)
    write_findings(cfg, out, sel, K, overall.iloc[0], seg, crit, verdict, V, F)
    return dict(sel=sel, K=K, overall=overall, seg=seg, crit=crit, verdict=verdict, V=V)


def validate(cfg, frames, feats, cached, sel, P, F, K, A, R, overall, params, scfg, ycfg, origins, pre, post, frozen_hash) -> pd.DataFrame:
    res = []
    add = lambda i, name, ok, obs="": res.append(dict(check=i, item=name, status="PASS" if ok else "FAIL", observed=obs))
    dev = set(pd.read_csv(cfg.dev_panel).series)
    add("H1", "no development-panel series in the holdout (any origin)", not (set(sel.series) & dev) and not (set(K.series) & dev), f"{sel.series.nunique()} series")
    proto = json.loads((Path(cfg.out_dir) / "holdout_protocol.json").read_text())
    pf = Path(cfg.out_dir)
    add("H2", "selection frozen: file hash == protocol hash, written before predictions", proto["selection_file_sha256"] == frozen_hash == _sha(pf / "holdout_selection.csv")
        and (pf / "holdout_selection.csv").stat().st_mtime <= (pf / "holdout_predictions.csv.gz").stat().st_mtime, frozen_hash[:12])
    sizes = dict(cfg.sizes)
    add("H2b", "selection sizes (or all remaining eligible) per level", all(len(sel[sel.hierarchy_level == l]) == n for l, n in sizes.items()), str(sel.hierarchy_level.value_counts().to_dict()))
    # leakage 1: selection unchanged if data after the cutoff are rewritten
    cut = pd.Timestamp(cfg.cutoff)
    alt_frames = fe.perturb_after(frames, cut)
    alt = {l: fe.run_level(alt_frames, fe.FeatureConfig(), [cut], l)[0] for l in sizes}
    s2 = ms.select_panel(alt, alt_frames, frames["registry"], cut, sizes, exclude=frozenset(dev))
    add("H3a", "selection unchanged when post-cutoff data are rewritten",
        s2.drop(columns=["volume", "reason"]).equals(sel.drop(columns=["volume", "reason"])) and bool(np.allclose(s2.volume, sel.volume, rtol=1e-8)))
    # leakage 2: M2 predictions and YoY factors unchanged after rewriting post-origin data (sample for M2, all for factors)
    weeks = pd.DatetimeIndex(sorted(frames["class"].week_start_date.unique()))
    ok_p, n_p, ok_f, n_f = True, 0, True, 0
    for lvl in sizes:
        key = sel[sel.hierarchy_level == lvl].series.iloc[0]
        for o in (origins[0], origins[-1]):
            base = P[(P.series == key) & (P.origin == o.date().isoformat())].sort_values("horizon").prediction.to_numpy()
            if len(base) == 13:
                alt_p, _ = ms.run_series(fe.perturb_after(frames, o), None, lvl, key, o, params, from_files=False)
                ok_p &= bool(np.allclose(base, alt_p[alt_p.method == ms.METHODS[2]].sort_values("horizon").prediction.to_numpy(), atol=1e-9)); n_p += 1
    for o in origins:
        alt = fe.perturb_after(frames, o)
        for r in sel.itertuples():
            a = dg.yoy_growth(ms.series_values(frames, r.hierarchy_level, r.series), o, weeks, ycfg.min_pairs)
            c = dg.yoy_growth(ms.series_values(alt, r.hierarchy_level, r.series), o, weeks, ycfg.min_pairs)
            ok_f &= all((a[k] == c[k]) or (isinstance(a[k], float) and np.isnan(a[k]) and np.isnan(c[k])) for k in a); n_f += 1
    add("H3b", "post-origin rewrite leaves M2 predictions unchanged (sampled; also equals feature-file predictions)", ok_p and n_p > 0, f"{n_p} series-origins")
    add("H3c", "post-origin rewrite leaves YoY inputs/factors unchanged (all series x origins)", ok_f, f"{n_f} checks")
    g = A.groupby(["variant", "series", "origin"]).agg(n=("horizon", "size"), hmin=("horizon", "min"), hmax=("horizon", "max"))
    add("H4", "identical evaluation keys and target weeks for M2 and M2_YOY", set(g.loc[ye.BASE].index) == set(g.loc[ye.ADJ].index) and
        A[A.variant == ye.BASE].sort_values(["series", "origin", "horizon"]).target_week.reset_index(drop=True).equals(
            A[A.variant == ye.ADJ].sort_values(["series", "origin", "horizon"]).target_week.reset_index(drop=True)), f"{len(set(g.loc[ye.BASE].index))} keys")
    add("H5", "horizons exactly 53-65 (13 weeks per key and variant); complete actuals", bool((g.n == 13).all() and (g.hmin == 53).all() and (g.hmax == 65).all() and A.actual_units.notna().all()))
    add("H6", "no negative/missing predictions; factors inside [0.5, 2.0]", bool((A.prediction >= 0).all() and A.prediction.notna().all() and A.growth_factor.between(ycfg.factor_min, ycfg.factor_max).all()),
        f"clipped={int(F.clipped_flag.sum())}")
    per = A.groupby(["variant", "series", "origin"]).agg(p=("prediction", "sum"), a=("actual_units", "sum"))
    w = per.assign(e=(per.p - per.a).abs()).groupby("variant").agg(e=("e", "sum"), a=("a", "sum"))
    mine = 100 * w.e / w.a
    add("H7", "panel seasonal WAPE equals independent recompute", bool(np.isclose(mine[ye.BASE], overall.wape_baseline_pct.iloc[0]) and np.isclose(mine[ye.ADJ], overall.wape_adjusted_pct.iloc[0])))
    # factor definition: recent_26w/prior_26w on paired weeks
    f = F[F.quality != "UNAVAILABLE"]
    add("H7b", "growth factor = paired recent_26w_units / prior_year_26w_units, clipped to bounds only",
        bool(np.allclose(f.growth_factor_raw, f.paired_recent_units / f.paired_prior_units) and np.allclose(f.growth_factor, f.growth_factor_raw.clip(ycfg.factor_min, ycfg.factor_max))))
    keys = list(K[K.included_flag][["series", "origin"]].itertuples(index=False, name=None))[::5]
    again, same = [], True
    for key, o in keys:
        lvl = sel.set_index("series").hierarchy_level[key]
        p, _ = ms.run_one(frames, cached, lvl, key, pd.Timestamp(o), params, scfg, require_baselines=False)
        a0 = P[(P.series == key) & (P.origin == o)].sort_values("horizon").prediction.to_numpy()
        same &= bool(np.array_equal(p[p.method == ms.METHODS[2]].sort_values("horizon").prediction.to_numpy(), a0))
    add("H8", "deterministic rerun: M2 refit identical (sample) and adjustment identical", same and ye.adjust(P, K, F).reset_index(drop=True).equals(A.reset_index(drop=True)), f"{len(keys)} refits")
    add("H9", "no duplicate keys", not A.duplicated(["variant", "series", "origin", "horizon"]).any() and not F.duplicated(["series", "origin"]).any() and not K.duplicated(["series", "origin"]).any())
    add("H10", "V3 models, data, features and ALL earlier experiment outputs unchanged (hash)", pre == post, len(pre))
    add("H11", "exclusions preserved with reasons", bool((K.included_flag | (K.exclusion_reason != "")).all()), str(K[~K.included_flag].exclusion_reason.value_counts().to_dict()))
    return pd.DataFrame(res)


def write_findings(cfg, out, sel, K, o, seg, crit, verdict, V, F):
    inc, exc = K[K.included_flag], K[~K.included_flag]
    dev = pd.read_csv(cfg.dev_result).iloc[0]
    L = [f"# Holdout validation of the YoY adjustment: {verdict}", "",
         "Series disjoint from the 26-series development panel; selection (cutoff 2025-06-30) and protocol were frozen and hashed before any prediction. "
         "Four overlapping origins: correlated development observations, not independent seasons. M2 and the factor rule are unchanged; nothing was tuned.", "",
         f"Holdout: {sel.series.nunique()} series ({dict(sel.hierarchy_level.value_counts())}); {len(inc)} of {len(K)} series-origin keys evaluated; "
         f"excluded {len(exc)}: " + "; ".join(f"{k}={v}" for k, v in exc.exclusion_reason.value_counts().items()) + f". Factors clipped: {int(F.clipped_flag.sum())}.", "",
         "## Matched result", "", "| | M2 | M2_YOY | Development panel (M2 -> M2_YOY) |", "|---|---|---|---|",
         f"| Seasonal WAPE | {o.wape_baseline_pct:.1f}% | {o.wape_adjusted_pct:.1f}% ({o.wape_change_pts:+.1f} pts) | {dev.wape_baseline_pct:.1f}% -> {dev.wape_adjusted_pct:.1f}% ({dev.wape_change_pts:+.1f}) |",
         f"| Weekly WAPE | {o.weekly_wape_baseline_pct:.1f}% | {o.weekly_wape_adjusted_pct:.1f}% | {dev.weekly_wape_baseline_pct:.1f}% -> {dev.weekly_wape_adjusted_pct:.1f}% |",
         f"| Signed bias | {o.bias_baseline_pct:.1f}% | {o.bias_adjusted_pct:.1f}% | {dev.bias_baseline_pct:.1f}% -> {dev.bias_adjusted_pct:.1f}% |",
         f"| MAE / RMSE | {o.mae_baseline:.2f} / {o.rmse_baseline:.2f} | {o.mae_adjusted:.2f} / {o.rmse_adjusted:.2f} | |",
         f"| MAPE (nonzero) | {o.mape_nonzero_baseline_pct:.1f}% | {o.mape_nonzero_adjusted_pct:.1f}% | |",
         f"| Coverage | {o.coverage_baseline:.2f} | {o.coverage_adjusted:.2f} | |",
         f"| Under / over share | {o.under_share_baseline:.0%} / {o.over_share_baseline:.0%} | {o.under_share_adjusted:.0%} / {o.over_share_adjusted:.0%} | |",
         f"| Severe over (>+25%) share | {o.severe_over_share_baseline:.1%} | {o.severe_over_share_adjusted:.1%} | |", "",
         "## Pre-declared criteria", "", "| | Criterion | Pass | Observed |", "|---|---|---|---|"]
    L += [f"| {r.criterion} | {r.description} | {'yes' if r['pass'] else 'no'} | {r.observed} |" for _, r in crit.iterrows()]
    L += ["", "## Segments (WAPE change in pts; negative = better)", ""]
    for d in ("hierarchy_level", "store_id", "volume_band", "origin", "growth_band"):
        s = seg[seg.dimension == d]
        L.append(f"- {d}: " + "; ".join(f"{r.group} {r.wape_change_pts:+.1f} (bias {r.bias_baseline_pct:.0f}% -> {r.bias_adjusted_pct:.0f}%, n={r.n_series_origins})" for r in s.itertuples()))
    L += ["", f"Validation: {int((V.status == 'PASS').sum())}/{len(V)} checks pass.", "",
          "Limitations: small panel (30 series, 4 overlapping origins) from a single 156-week history; one-year growth is assumed to persist 53-65 weeks ahead; "
          "factors use only each series' own history; the holdout shares stores, classes and calendar with the development panel, so it is not fully independent; "
          "no cross-series shrinkage; M2 training unchanged. A single holdout does not by itself justify replacing M2."]
    (out / "holdout_findings.md").write_text("\n".join(L), encoding="utf-8")
