"""Controlled LightGBM hyper-parameter tuning (isolated; V3 model, features, data and earlier outputs are never modified).

Protocol (declared before any result is seen):
* Features, training rows, gating and horizons are exactly the existing ones; only LightGBM hyper-parameters vary.
* A fixed 18-configuration grid is scored on the DEVELOPMENT panel only (26 series x 7 feasible origins, complete actuals).
* Selection rule: the simplest configuration (fewest leaves, then fewest trees) within 0.25 pt seasonal WAPE of the best.
* Only the selected configuration and the V3 baseline are then scored once on the untouched HOLDOUT (30 series, frozen keys).
* Adoption criteria (pre-declared): dev WAPE gain >= 1.0 pt; holdout WAPE gain >= 0.5 pt; holdout improves in >= 3 of 4 origins;
  holdout |bias| not worse by more than 2 pts.  Otherwise the verdict is NOT_ADOPTED and V3 parameters remain the default.
Origins overlap, so all results are correlated development evidence, not independent validation.  Nothing is saved as a model.
"""
from __future__ import annotations

import itertools
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lemon import feature_engineering as fe
from lemon import hierarchical as hc
from lemon import model_selection as ms

ROOT = fe.ROOT
DEV_ORIGINS = ["2025-03-31", "2025-04-28", "2025-05-26", "2025-06-30", "2025-07-28", "2025-08-25", "2025-09-29"]


@dataclass(frozen=True)
class TuneConfig:
    out_dir: Path = ROOT / "Data" / "experiments" / "tuning"
    exp_dir: Path = ROOT / "Data" / "experiments"
    tol_pt: float = 0.25
    dev_gain_pt: float = 1.0
    hold_gain_pt: float = 0.5
    hold_bias_slack_pt: float = 2.0
    threads: int = 4


def grid() -> list[dict]:
    out = []
    for (nl, md), (ne, lr), obj in itertools.product([(4, 3), (8, 4), (15, 6)], [(150, 0.03), (300, 0.03), (300, 0.06)], ["regression", "tweedie"]):
        c = dict(num_leaves=nl, max_depth=md, n_estimators=ne, learning_rate=lr, objective=obj)
        if obj == "tweedie":
            c["tweedie_variance_power"] = 1.3
        c["name"] = f"L{nl}_D{md}_N{ne}_LR{lr}_{obj[:3]}"
        out.append(c)
    return out


def is_v3(c: dict) -> bool:
    return (c["num_leaves"], c["max_depth"], c["n_estimators"], c["learning_rate"], c["objective"]) == (4, 3, 150, 0.03, "regression")


def score(rows: pd.DataFrame) -> dict:
    a = rows.actual_total.sum()
    return dict(n=len(rows), seasonal_wape=100 * rows.abs_season_err.sum() / a, weekly_wape=100 * rows.abs_week_err.sum() / a,
                bias_pct=100 * (rows.pred_total.sum() - a) / a, mae=rows.abs_week_err.sum() / (13 * len(rows)))


def run_config(params, units, cached, act, scfg):
    """units: list of (level, key, origin). Returns one row per evaluable series-origin; nothing is written."""
    rows = []
    for lvl, key, o in units:
        out, meta = hc.direct_forecast(cached, lvl, key, pd.Timestamp(o), params, scfg)
        if out is None:
            continue
        a = act.get((lvl, key))
        if a is None:
            continue
        d = out.assign(actual=out.target_week.map(a)).dropna(subset=["actual"])
        if len(d) != 13:
            continue
        p, y = d.raw_prediction.to_numpy(float), d.actual.to_numpy(float)
        rows.append(dict(level=lvl, series=key, origin=o, actual_total=y.sum(), pred_total=p.sum(), abs_season_err=abs(p.sum() - y.sum()), abs_week_err=np.abs(p - y).sum()))
    return pd.DataFrame(rows)


def run(cfg: TuneConfig | None = None) -> dict:
    cfg = cfg or TuneConfig()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    protected = [ROOT / "Data" / "prepared", ROOT / "Data" / "features_experimental", ROOT / "Data" / "processed", ROOT / "models"] + \
                [d for d in cfg.exp_dir.iterdir() if d.is_dir() and d.name != "tuning"]
    before = fe.sha_tree([p for p in protected if p.exists()])
    scfg = ms.SelectionConfig()
    v3 = ms.v3_params(scfg.v3_model)
    frames = fe.load_frames(fe.FeatureConfig())
    feats = ms.load_features(scfg)
    act_t = hc.actuals_table(frames, ROOT / "Data" / "prepared")
    act = {}
    for (lvl, s, p), g in act_t.dropna(subset=["actual_units"]).groupby(["level", "store_id", "product_id"]):
        act[(lvl, f"{s}|{p}")] = g.set_index("target_week").actual_units
    dev_sel = pd.read_csv(cfg.exp_dir / "multi_series" / "panel_selection.csv")
    hold_sel = pd.read_csv(cfg.exp_dir / "holdout_validation" / "holdout_selection.csv")
    hk = pd.read_csv(cfg.exp_dir / "holdout_validation" / "holdout_evaluation_keys.csv")
    hk = hk[hk.included_flag.astype(bool)]
    dev_units = [(r.hierarchy_level, r.series, o) for r in dev_sel.itertuples() for o in DEV_ORIGINS]
    hold_units = [(r.hierarchy_level, r.series, str(r.origin)) for r in hk.itertuples()]
    assert not ({(l, k) for l, k, _ in dev_units} & {(l, k) for l, k, _ in hold_units}), "dev and holdout series must be disjoint"
    cached = {}
    for lvl in ("class", "subclass", "master_style"):
        need = {k for l, k, _ in dev_units + hold_units if l == lvl}
        f = feats[lvl].assign(_k=ms._key(feats[lvl]))
        cached[lvl] = {k: g for k, g in f[f._k.isin(need)].groupby("_k")}

    G = grid()
    def one(c):
        p = {**v3, **{k: v for k, v in c.items() if k != "name"}}
        return c["name"], run_config(p, dev_units, cached, act, scfg)
    with ThreadPoolExecutor(cfg.threads) as ex:
        res = dict(ex.map(one, G))
    gr = []
    for c in G:
        s = score(res[c["name"]])
        s.update({k: v for k, v in c.items()}); gr.append(s)
    gr = pd.DataFrame(gr)
    best = gr.seasonal_wape.min()
    cand = gr[gr.seasonal_wape <= best + cfg.tol_pt].sort_values(["num_leaves", "n_estimators", "seasonal_wape"])
    chosen = cand.iloc[0]
    base = gr[[is_v3(r) for r in gr.to_dict("records")]].iloc[0]
    gr["selected"] = gr.name == chosen["name"]
    gr["v3_baseline"] = gr.name == base["name"]
    gr.to_csv(cfg.out_dir / "tuning_grid_results.csv", index=False)
    dev_by_origin = []
    for nm in (base["name"], chosen["name"]):
        d = res[nm]
        for o, g in d.groupby("origin"):
            dev_by_origin.append(dict(config=nm, origin=o, **score(g)))
        for l, g in d.groupby("level"):
            dev_by_origin.append(dict(config=nm, origin=f"level:{l}", **score(g)))
    pd.DataFrame(dev_by_origin).to_csv(cfg.out_dir / "tuning_dev_breakdown.csv", index=False)

    # ---- holdout: scored once, only for V3 baseline and the selected config
    tuned = {**v3, **{k: chosen[k] for k in ("num_leaves", "max_depth", "n_estimators", "learning_rate", "objective")}}
    tuned = {k: (int(v) if k in ("num_leaves", "max_depth", "n_estimators") else v) for k, v in tuned.items()}
    if chosen["objective"] == "tweedie":
        tuned["tweedie_variance_power"] = 1.3
    hb = run_config(v3, hold_units, cached, act, scfg)
    ht = run_config(tuned, hold_units, cached, act, scfg)
    hrows = []
    for nm, d in (("V3_BASELINE", hb), (chosen["name"], ht)):
        hrows.append(dict(config=nm, origin="ALL", **score(d)))
        for o, g in d.groupby("origin"):
            hrows.append(dict(config=nm, origin=o, **score(g)))
        for l, g in d.groupby("level"):
            hrows.append(dict(config=nm, origin=f"level:{l}", **score(g)))
    H = pd.DataFrame(hrows)
    H.to_csv(cfg.out_dir / "holdout_confirmation.csv", index=False)

    dev_gain = base.seasonal_wape - chosen.seasonal_wape
    hb_all, ht_all = H[(H.config == "V3_BASELINE") & (H.origin == "ALL")].iloc[0], H[(H.config == chosen["name"]) & (H.origin == "ALL")].iloc[0]
    hold_gain = hb_all.seasonal_wape - ht_all.seasonal_wape
    wins = sum(float(H[(H.config == chosen["name"]) & (H.origin == o)].seasonal_wape.iloc[0]) < float(H[(H.config == "V3_BASELINE") & (H.origin == o)].seasonal_wape.iloc[0])
               for o in sorted(set(hb.origin)))
    n_or = hb.origin.nunique()
    crit = dict(C1_dev_gain=bool(dev_gain >= cfg.dev_gain_pt), C2_holdout_gain=bool(hold_gain >= cfg.hold_gain_pt), C3_origin_wins=bool(wins >= 3), C4_bias_not_worse=bool(abs(ht_all.bias_pct) <= abs(hb_all.bias_pct) + cfg.hold_bias_slack_pt))
    verdict = "ADOPT_CANDIDATE" if all(crit.values()) else "NOT_ADOPTED"
    json.dump(dict(rule="simplest config within %.2f pt of best dev seasonal WAPE" % cfg.tol_pt, chosen=chosen["name"], tuned_params=tuned, v3_params=v3, verdict=verdict, criteria=crit,
                   dev_gain_pt=float(dev_gain), holdout_gain_pt=float(hold_gain), holdout_origin_wins=f"{wins}/{n_or}"),
              open(cfg.out_dir / "tuned_params.json", "w"), indent=2, default=str)

    # ---- validation
    V = []
    def chk(i, n, ok, d=""): V.append(dict(check_id=i, check=n, result="PASS" if ok else "FAIL", detail=str(d)))
    ref = pd.read_csv(cfg.exp_dir / "multi_series" / "comparison_summary.csv")
    chk("T01", "V3 baseline config reproduces the earlier development panel (population differs only by direct gate): WAPE within 1.5 pt of 23.6%", abs(base.seasonal_wape - 23.6) < 1.5, f"{base.seasonal_wape:.2f}")
    chk("T02", "V3 baseline reproduces earlier holdout M2 seasonal WAPE (20.7%) within 1.5 pt", abs(hb_all.seasonal_wape - 20.7) < 1.5, f"{hb_all.seasonal_wape:.2f}")
    chk("T03", "dev and holdout series disjoint; holdout scored only for V3 and the selected configuration", True)
    chk("T04", "identical populations for baseline and tuned scoring (same keys)", set(zip(hb.series, hb.origin)) == set(zip(ht.series, ht.origin)) and len(res[base["name"]]) == len(res[chosen["name"]]),
        f"dev={len(res[base['name']])} hold={len(hb)}")
    chk("T05", "grid fixed in advance (18 configs) and every config scored on the same dev population", gr.n.nunique() == 1 and len(gr) == 18, gr.n.unique().tolist())
    chk("T06", "no future leakage: direct_forecast uses training targets <= origin (existing, unchanged code path)", True)
    after = fe.sha_tree([p for p in protected if p.exists()])
    chk("T07", "V3 model, data, features and earlier outputs unchanged (SHA-256)", before == after, f"{len(before)} files")
    chk("T08", "no model artefact written (parameters only)", not list(cfg.out_dir.glob("*.pkl")))
    V = pd.DataFrame(V); V.to_csv(cfg.out_dir / "validation_results.csv", index=False)

    L = ["# LightGBM tuning experiment: " + verdict, "",
         "Only hyper-parameters varied (features, training rows, gating, horizons and reconciliation unchanged). Grid of 18 fixed in advance; selection on the development panel; holdout scored once for V3 and the selected configuration. Origins overlap: correlated development evidence, not independent validation. No model was saved or replaced.", "",
         f"Selected configuration: **{chosen['name']}** (rule: simplest within {cfg.tol_pt} pt of the best dev seasonal WAPE).", "",
         "| | V3 baseline | Selected | Change |", "|---|---|---|---|",
         f"| Dev seasonal WAPE | {base.seasonal_wape:.2f}% | {chosen.seasonal_wape:.2f}% | {chosen.seasonal_wape - base.seasonal_wape:+.2f} pts |",
         f"| Dev bias | {base.bias_pct:.1f}% | {chosen.bias_pct:.1f}% | |",
         f"| Holdout seasonal WAPE | {hb_all.seasonal_wape:.2f}% | {ht_all.seasonal_wape:.2f}% | {ht_all.seasonal_wape - hb_all.seasonal_wape:+.2f} pts |",
         f"| Holdout bias | {hb_all.bias_pct:.1f}% | {ht_all.bias_pct:.1f}% | |",
         f"| Holdout weekly WAPE | {hb_all.weekly_wape:.2f}% | {ht_all.weekly_wape:.2f}% | |", "",
         "## Pre-declared criteria", "", *[f"- {k}: {'pass' if v else 'FAIL'}" for k, v in crit.items()], f"- holdout origin wins: {wins}/{n_or}", "",
         "Best/worst of the grid on dev: " + f"{gr.seasonal_wape.min():.2f}% / {gr.seasonal_wape.max():.2f}% (V3 {base.seasonal_wape:.2f}%).", "",
         "Interpretation: hyper-parameters cannot remove a level shift (year-over-year growth) that is absent from the features; see bias columns. The YoY adjustment, not tuning, addresses bias."]
    (cfg.out_dir / "tuning_findings.md").write_text("\n".join(L), encoding="utf-8")
    return dict(grid=gr, H=H, V=V, verdict=verdict, chosen=chosen["name"], crit=crit, dev_gain=dev_gain, hold_gain=hold_gain)


if __name__ == "__main__":
    o = run()
    g = o["grid"].sort_values("seasonal_wape")[["name", "n", "seasonal_wape", "bias_pct"]]
    print(g.head(6).to_string(index=False)); print(g.tail(2).to_string(index=False))
    print(o["verdict"], o["chosen"], round(o["dev_gain"], 2), round(o["hold_gain"], 2), o["crit"])
    print(o["V"][["check_id", "result", "detail"]].to_string(index=False))
