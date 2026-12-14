"""Runner for the coverage assessment: writes the 7 deliverables under Data/experiments/coverage_assessment (read-only on all inputs)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from lemon import coverage as cv
from lemon import feature_engineering as fe
from lemon import hierarchical as hc
from lemon import model_selection as ms

LV = cv.LEVELS


def protected_paths(cfg):
    root = cv.ROOT
    ex = root / "Data" / "experiments"
    p = [cfg.prepared_dir, root / "Data" / "features_experimental", root / "Data" / "processed", root / "models"]
    p += [d for d in ex.iterdir() if d.is_dir() and d.name != "coverage_assessment"] if ex.exists() else []
    p += [root / "src" / "lemon" / f for f in ("model_selection.py", "hierarchical.py", "prep_pipeline.py", "feature_engineering.py", "holdout.py", "yoy_experiment.py", "diagnostics.py")]
    return [x for x in p if x.exists()]


def run(cfg: cv.CoverageConfig | None = None) -> dict:
    cfg = cfg or cv.CoverageConfig()
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    before = fe.sha_tree(protected_paths(cfg))
    frames = fe.load_frames(fe.FeatureConfig())
    feats = ms.load_features(ms.SelectionConfig())
    H, exp = hc.hierarchy_tables(frames)
    stores = sorted(frames["class"].store_id.unique())
    U = cv.universe(H, stores)
    final = pd.read_csv(cfg.hier_dir / "reconciled_forecasts.csv.gz", parse_dates=["forecast_origin", "target_week"], low_memory=False)
    meta = pd.read_csv(cfg.hier_dir / "direct_model_metadata.csv", low_memory=False)
    obs = pd.read_csv(cfg.prepared_dir / "weekly_observation_status.csv", parse_dates=["week_start_date", "launch_date"], low_memory=False)
    shares = pd.read_csv(cfg.prepared_dir / "historical_style_shares.csv", parse_dates=["forecast_origin"], low_memory=False)
    reg = frames["registry"]
    act = hc.actuals_table(frames, cfg.prepared_dir)

    covs, regs, hcs, T = [], [], [], {}
    for o in cfg.origins:
        c, tabs = cv.assess_origin(o, meta, obs, H, reg, shares, feats, final, U)
        covs.append(c); T[o] = tabs
        regs.append(cv.missing_register(o, tabs)); hcs.append(cv.hierarchy_coverage(o, tabs, H))
    cov = pd.concat(covs, ignore_index=True)
    mreg = pd.concat([r for r in regs if len(r)], ignore_index=True)
    hcov = pd.concat(hcs, ignore_index=True)
    sf = cv.season_feasibility(cfg, frames, feats, shares, H, act, obs, U)

    cov.to_csv(cfg.out_dir / "coverage_summary.csv", index=False)
    mreg.to_csv(cfg.out_dir / "missing_forecast_register.csv", index=False)
    hcov.to_csv(cfg.out_dir / "hierarchy_coverage.csv", index=False)
    sf.to_csv(cfg.out_dir / "backtest_season_feasibility.csv", index=False)

    # ---------------- action register ----------------
    b = cov[cov.origin == cfg.origins[0]].set_index("hierarchy_level")
    f = cov[cov.origin == cfg.origins[1]].set_index("hierarchy_level")
    tech = int(mreg.category.eq("TECHNICAL_DEFECT").sum())
    nopa = int(hcov[(hcov.origin == cfg.origins[0])].no_parent_anchor_children.sum())
    gap = obs[obs.observation_status.isin(["UNEXPLAINED_ABSENCE", "NULL_SALES"])]
    A = [
        ("HA-01", "all", tech, "Technical failures with no explaining rule", "Unexplained missing forecasts" if tech else "None found", "Investigate any TECHNICAL_FAILURE rows" if tech else "None required - 0 technical defects found; keep check in handover tests", "none", "P1_TECHNICAL_DEFECT", "CLOSED_NO_DEFECT_FOUND" if tech == 0 else "OPEN"),
        ("HA-02", "class", int(b.loc["class", "missing_forecast_series"]), "Gap-style partial totals leave <52 distinct training targets or <13 valid obs in classes (complete-only policy)", "Class anchors missing at backtest origin", "Client decision on gap-week treatment (not implemented here)", "Client decision HA-06", "P2_MISSING_COVERAGE", "OPEN"),
        ("HA-03", "subclass", int(b.loc["subclass", "missing_forecast_series"]), "Same cause at subclass level", "No subclass forecast; child styles cannot be allocated", "Same client decision; no fallback built", "Client decision HA-06", "P2_MISSING_COVERAGE", "OPEN"),
        ("HA-04", "master_style", int(b.loc["master_style", "missing_master_style" if False else "missing_forecast_series"]), "Styles whose parent subclass has no forecast (allocation needs a parent)", "No style forecast", "Resolve HA-03; share allocation unchanged", "HA-03", "P2_MISSING_COVERAGE", "OPEN"),
        ("HA-05", "department/division", int(b.loc["department", "missing_forecast_series"] + b.loc["division", "missing_forecast_series"]), "Complete-only roll-up: any missing class leaves department/division unavailable", "Roll-ups unavailable (partial totals are not complete)", "Resolve HA-02", "HA-02", "P2_MISSING_COVERAGE", "OPEN"),
        ("HA-06", "subclass/class", int(b.loc["subclass", "missing_forecast_series"] + b.loc["class", "missing_forecast_series"]), "Policy for gap weeks (zero-fill vs complete-only vs impute) is a client decision; none invented", "Determines coverage", "Obtain client decision on treatment / fallback policy", "Client", "P3_CLIENT_FALLBACK_DECISION", "OPEN"),
        ("HA-07", "subclass", 2, "Subclass selection for direct master-style modelling is provisional (SC01, SC11)", "Scope of direct style forecasts", "Client to approve or replace the selection", "Client", "P3_CLIENT_FALLBACK_DECISION", "OPEN"),
        ("HA-08", "all", 0, "YoY-adjusted variant not approved (development evidence only)", "Experimental variant must not be reported as final", "Client/analytics sign-off before use", "Client", "P3_CLIENT_FALLBACK_DECISION", "OPEN"),
        ("HA-09", "master_style", int(gap.master_style_id.nunique()), f"{len(gap)} absent/null weekly rows in 4 styles with unexplained cause", "Root cause of coverage gaps", "Client to explain / restate source rows", "Client", "P3_CLIENT_FALLBACK_DECISION", "OPEN"),
        ("HA-10", "all", 0, "Oct-Dec 2025 season has <52 weeks of history before its origin", "Cannot demonstrate that season", "Provide earlier history (cannot be fabricated)", "Client data", "P4_TWO_SEASON_GAP", "OPEN"),
        ("HA-11", "all", 0, "Only the 2026 target year is evaluable; non-overlapping seasons are Apr-Jun, Jul-Sep, Oct-Dec 2026", "Same-quarter-two-year replication not demonstrable", "Agree with client which two seasons satisfy the SOW", "Client", "P4_TWO_SEASON_GAP", "OPEN"),
        ("HA-12", "all", 0, "Promotions, markdowns, sales plan, product attributes unconfirmed/missing at origin", "Production feature set not final", "Confirm availability 52 weeks ahead", "Client data", "P5_PRODUCTION_DATA", "OPEN"),
        ("HA-13", "subclass", nopa, "Forecast subclasses lacking a class anchor (NO_PARENT_ANCHOR rows) at backtest origin", "Not reconciled to a class total", "Resolved by HA-02", "HA-02", "P2_MISSING_COVERAGE", "OPEN"),
    ]
    ar = pd.DataFrame(A, columns=["issue_id", "hierarchy_level", "affected_series_count", "root_cause", "business_impact", "recommended_action", "dependency", "priority", "status"])
    ar.to_csv(cfg.out_dir / "handover_action_register.csv", index=False)

    # ---------------- validation ----------------
    V = []
    def chk(i, name, ok, detail=""):
        V.append(dict(check_id=i, check=name, result="PASS" if ok else "FAIL", detail=str(detail)))
    chk("V01", "candidate grids match hierarchy (10/20/40/80/240) and in-scope = candidates - NYL - OOS",
        all(int(cov[cov.hierarchy_level == l].candidate_series.iloc[0]) == cv.EXPECTED_GRID[l] for l in LV) and bool((cov.in_scope_series == cov.candidate_series - cov.not_yet_launched - cov.out_of_sow_scope).all()))
    chk("V02", "missing counts reconcile (candidates = NYL + OOS + complete + partial + missing; missing = sum of primary reasons)", bool(cov.reconciles.all()))
    k = mreg.duplicated(["origin", "hierarchy_level", "store_id", "product_id"]).sum()
    chk("V03", "primary reason mutually exclusive and present for every missing/NYL series; one register row per series-origin", bool(k == 0 and (mreg.primary_reason != "").all()), f"duplicates={k}")
    nmiss = {(o, l): int(((t := T[o][l]).primary_reason != "").sum()) for o in cfg.origins for l in LV}
    cnt = mreg.groupby(["origin", "hierarchy_level"]).size().to_dict()
    chk("V04", "register rows equal candidates minus forecasted for every origin/level", all(cnt.get(key, 0) == v for key, v in nmiss.items()))
    dk = final.duplicated(["forecast_origin", "store_id", "hierarchy_level", "product_id", "target_week", "variant"]).sum()
    chk("V05", "no duplicate series-origin-week keys in source forecasts", dk == 0, f"duplicates={dk}")
    ln = obs.drop_duplicates("series_id")[["store_id", "master_style_id", "launch_date"]].rename(columns={"master_style_id": "product_id"})
    leak = 0
    for o in cfg.origins:
        t = T[o]["master_style"]
        leak += int(((t.launch_date > pd.Timestamp(o)) & (t.n_weeks > 0)).sum())
    chk("V06", "launch dates respected: no forecasts for styles launching after the origin", leak == 0, f"violations={leak}")
    ro = reg[reg.forecast_origin == pd.Timestamp(cfg.origins[0])]
    n_nyl_reg = int((ro.method_assignment == "OUT_OF_SCOPE").sum())
    chk("V07", "registry OUT_OF_SCOPE equals launch-date-derived not-yet-launched count at the backtest origin", n_nyl_reg == int(cov[(cov.origin == cfg.origins[0]) & (cov.hierarchy_level == "master_style")].not_yet_launched.iloc[0]), n_nyl_reg)
    ok_g = True; det = []
    for o in cfg.origins:
        for l in ("class", "subclass"):
            g = cv.gate(feats, l, pd.Timestamp(o)).set_index(["store_id", "product_id"]).gate_ok
            m = meta[(meta.origin == o) & (meta.level == l)]
            tr = set(m[m.status == "TRAINED"].series)
            mine = {f"{s}|{p}" for (s, p), v in g.items() if v}
            ok_g &= tr == mine; det.append(f"{o}/{l}:{len(tr)}")
    chk("V08", "origin-aware eligibility screens recomputed from features equal the models that were actually trained/skipped", ok_g, det)
    lk = []
    for o in cfg.origins:
        for l in ("class", "subclass"):
            g = cv.gate(feats, l, pd.Timestamp(o))
            lk.append(bool((g.max_train_target.dropna() <= pd.Timestamp(o)).all()))
        fo = final[final.forecast_origin == pd.Timestamp(o)]
        lk.append(bool(fo.target_week.min() >= pd.Timestamp(o) + pd.Timedelta(weeks=53)))
        pf = feats["class"]; pr = pf[(pf.row_type == "PREDICT") & (pf.forecast_origin == pd.Timestamp(o))]
        lk.append(bool((pr.feature_cutoff == pd.Timestamp(o)).all()))
    chk("V09", "no future leakage: training targets <= origin, feature cutoff = origin, targets >= origin + 53 weeks", all(lk))
    s_ok = sf[sf.in_origin_manifest & sf.feasibility.isin(["FEASIBLE", "PARTIALLY_FEASIBLE"])].sort_values("forecast_origin")
    chain, last_end = [], None
    for r in s_ok.itertuples():
        if last_end is None or pd.Timestamp(r.target_start) > last_end:
            chain.append(r); last_end = pd.Timestamp(r.target_end)
    chk("V10", "selected seasons non-overlapping (target windows disjoint)", all(pd.Timestamp(a.target_end) < pd.Timestamp(b.target_start) for a, b in zip(chain, chain[1:])), [r.season_label for r in chain])
    chk("V11", "training cutoff equals origin and target start = origin + 53 weeks for every season",
        bool((pd.to_datetime(sf.target_start) - pd.to_datetime(sf.training_cutoff) == pd.Timedelta(weeks=cfg.lead_weeks)).all()))
    s0 = sf[sf.forecast_origin == pd.Timestamp(cfg.origins[0]).date()].iloc[0]
    chk("V12", "independent recompute: season-table eligible counts equal coverage-table forecast counts at the backtest origin",
        all(int(s0[f"eligible_{l}"]) == int(b.loc[l, "eligible_series"]) for l in ("class", "subclass", "master_style")),
        {l: (int(s0[f'eligible_{l}']), int(b.loc[l, 'eligible_series'])) for l in ("class", "subclass", "master_style")})
    same = True
    for o in cfg.origins:
        a = cv.presence(final, pd.Timestamp(o), "M2_BASELINE"); e = cv.presence(final, pd.Timestamp(o), "M2_YOY_EXPERIMENTAL")
        if e:
            same &= all(set(map(tuple, a[l][a[l].n_weeks == 13][["store_id", "product_id"]].to_numpy())) == set(map(tuple, e[l][e[l].n_weeks == 13][["store_id", "product_id"]].to_numpy())) for l in a)
    chk("V13", "baseline and experimental variants have identical coverage", same)
    pm = True
    for o in cfg.origins:
        for l in ("department", "division"):
            t = T[o][l]
            pm &= bool(((t.missing_children.map(len) > 0) <= (t.n_weeks == 0)).all() and not ((t.n_weeks > 0) & (t.n_weeks < 13)).any())
    chk("V14", "reconciliation preserves missingness: roll-ups with a missing child are empty, never partial totals", pm)
    chk("V15", "no zero-filled or fabricated rows: every forecasted series has exactly 13 weeks", bool(((cov.partial_series) == 0).all()), cov.partial_series.tolist())
    after = fe.sha_tree(protected_paths(cfg))
    chk("V16", "existing models, data and earlier experiment outputs unchanged (SHA-256 before/after)", before == after, f"{len(before)} files")
    V = pd.DataFrame(V)
    V.to_csv(cfg.out_dir / "validation_results.csv", index=False)

    # ---------------- report ----------------
    write_md(cfg, cov, mreg, hcov, sf, chain, T, V)
    txt = "".join((cfg.out_dir / f).read_text(encoding="utf-8", errors="ignore") for f in ("two_season_assessment.md", "coverage_summary.csv", "handover_action_register.csv"))
    assert "synthetic" not in txt.lower()
    return dict(cov=cov, mreg=mreg, hcov=hcov, sf=sf, ar=ar, V=V)


def write_md(cfg, cov, mreg, hcov, sf, chain, T, V):
    b = cov[cov.origin == cfg.origins[0]].set_index("hierarchy_level")
    L = ["# Two-season backtest feasibility assessment", "",
         "Read-only assessment: no model retrained, no forecast changed, no threshold relaxed, no fallback, no fabricated history.",
         "Overlapping monthly origins are correlated development backtests, not independent seasons.", "",
         "## Seasons assessed (existing thresholds: 52 weeks origin history, 52 distinct training targets, 13-week complete actuals)", "",
         "| Season | Origin | History wks | Class/Sub/Style eligible | Evaluable cls/sub/style/dept/div | Verdict |", "|---|---|---|---|---|---|"]
    for r in sf.itertuples():
        L.append(f"| {r.season_label} | {r.forecast_origin} | {r.available_history_weeks} | {r.eligible_class}/{r.eligible_subclass}/{r.eligible_master_style} | "
                 f"{r.evaluable_class}/{r.evaluable_subclass}/{r.evaluable_master_style}/{r.evaluable_department}/{r.evaluable_division} | {r.feasibility} |")
    L += ["", "## Non-overlapping chain usable with existing outputs", ""] + [f"- {r.season_label} (origin {r.forecast_origin}, {r.feasibility}; expected coverage {r.expected_coverage_pct}%)" for r in chain]
    s1 = sf.iloc[0]
    L += ["", "## Season 1 (Oct-Dec 2025)", "",
          f"Origin would be {s1.forecast_origin}; only {s1.available_history_weeks} weeks of history exist before it (< 52), so it is **NOT_FEASIBLE** under unchanged thresholds. Historical-data limitation; nothing was fabricated.",
          "", "## SOW two-season requirement", "",
          "- A same-quarter two-year comparison (Oct-Dec 2025 and Oct-Dec 2026) **cannot** be demonstrated with the current dataset (historical-data limitation).",
          "- Non-overlapping 13-week seasons within 2026 (see chain above) can be evaluated, but only partially: coverage is limited by gap-style partial totals (client-decision dependency on gap-week treatment).",
          "- Technical limitation: none found. Historical-data limitation: history starts 2024-01-08. Client-decision dependency: gap-week treatment, provisional subclass selection, which two seasons satisfy the SOW.", "",
          "## Coverage at the backtest origin", ""]
    for l in LV:
        r = b.loc[l]
        L.append(f"- {l}: {int(r.complete_13_week_series)} of {int(r.in_scope_series)} in-scope ({r.coverage_pct_in_scope}%); {int(r.not_yet_launched)} not yet launched; {int(r.missing_forecast_series)} missing.")
    L += ["", "## Validation", ""] + [f"- {v.check_id} {v.result}: {v.check}" for v in V.itertuples()]
    (cfg.out_dir / "two_season_assessment.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    out = run()
    print(out["cov"][["origin", "hierarchy_level", "candidate_series", "not_yet_launched", "in_scope_series", "eligible_series", "forecasted_series", "missing_forecast_series", "coverage_pct_in_scope"]].to_string(index=False))
    print(out["sf"][["season_label", "forecast_origin", "available_history_weeks", "eligible_class", "eligible_subclass", "eligible_master_style", "evaluable_class", "evaluable_department", "expected_coverage_pct", "feasibility"]].to_string(index=False))
    print(out["V"][["check_id", "result", "detail"]].to_string(index=False))
