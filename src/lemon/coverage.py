"""Forecast-coverage, missing-forecast root-cause and two-season backtest feasibility assessment.

READ-ONLY analysis of existing outputs: no model is fitted, no forecast is created/changed, no threshold is altered.
Writes only Data/experiments/coverage_assessment.  The coverage denominator is IN-SCOPE series (candidates minus
not-yet-launched minus out-of-SOW-scope), never the theoretical grid.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from lemon import feature_engineering as fe
from lemon import hierarchical as hc
from lemon import model_selection as ms

ROOT = fe.ROOT
LEVELS = ["division", "department", "class", "subclass", "master_style"]
MIN_TARGETS = ms.SelectionConfig().min_train_target_weeks        # existing provisional threshold, NOT changed
ORIGIN_HISTORY = 52                                               # PrepConfig.min_origin_history_weeks (existing)
EXPECTED_GRID = dict(division=10, department=20, **{"class": 40}, subclass=80, master_style=240)


@dataclass(frozen=True)
class CoverageConfig:
    out_dir: Path = ROOT / "Data" / "experiments" / "coverage_assessment"
    hier_dir: Path = ROOT / "Data" / "experiments" / "hierarchical_forecasting"
    prepared_dir: Path = ROOT / "Data" / "prepared"
    origins: tuple = ("2025-09-29", "2026-12-28")
    feasible_pct: float = 90.0        # analyst setting for the season verdict only (not a client rule, not an eligibility threshold)
    lead_weeks: int = 53              # first target week = origin + 53 weeks


REMEDY = {"INSUFFICIENT_FEATURE_HISTORY": "Client decision on treatment of unexplained absences/null sales (zero-fill vs complete-only) or supply of the missing weeks. No fallback built.",
          "INSUFFICIENT_TRAINING_HISTORY": "Client decision on gap-week treatment or longer history; the 52-distinct-training-target threshold is unchanged.",
          "NOT_YET_LAUNCHED": "None: forecast only after launch (launch date respected); re-assess once the style has history.",
          "MISSING_PARENT_FORECAST": "Resolve the parent subclass forecast gap (see secondary reason); share allocation needs a parent forecast.",
          "MISSING_ALLOCATION_SHARE": "Client approval of a share fallback for short/partial history; none applied.",
          "INCOMPLETE_HIERARCHY": "Resolve the missing child forecasts; partial totals are never reported as complete.",
          "TECHNICAL_FAILURE": "Investigate: no rule explains this gap."}


# ------------------------------------------------------------------ building blocks
def gate(feats: dict, level: str, origin: pd.Timestamp) -> pd.DataFrame:
    """Existing direct-model screens (hierarchical.direct_forecast) evaluated from the feature files; nothing is fitted."""
    f = feats[level]
    pr = f[(f.row_type == "PREDICT") & (f.forecast_origin == origin)]
    p = pr.groupby(["store_id", "product_id"]).agg(n_predict=("horizon", "size"), valid_obs_52=("valid_obs_52", "first"),
                                                   r52_ok=("rolling_mean_52", lambda s: bool(s.notna().all()))).reset_index()
    tr = f[(f.row_type == "TRAIN") & (f.target_week <= origin) & ~f.feature_quality_flag.isin(["NO_HISTORY", "INSUFFICIENT_HISTORY"])]
    t = tr.groupby(["store_id", "product_id"]).agg(n_train_targets=("target_week", "nunique"), max_train_target=("target_week", "max")).reset_index()
    g = p.merge(t, on=["store_id", "product_id"], how="outer")
    for c in ("n_predict", "valid_obs_52", "n_train_targets"):
        g[c] = g[c].fillna(0)
    g["r52_ok"] = g.r52_ok.fillna(False).astype(bool)
    g["gate_reason"] = np.select([g.n_predict != 13, (g.valid_obs_52 < 13) | ~g.r52_ok, g.n_train_targets < MIN_TARGETS],
                                 ["NO_PREDICT_ROWS_AT_ORIGIN", "INSUFFICIENT_FEATURE_HISTORY", "INSUFFICIENT_TRAINING_HISTORY"], "")
    g["gate_ok"] = g.gate_reason == ""
    return g


def universe(H: pd.DataFrame, stores) -> dict:
    cols = {"master_style": "master_style_id", "subclass": "subclass_id", "class": "class_id", "department": "department_id", "division": "division_id"}
    return {l: pd.MultiIndex.from_product([stores, sorted(H[c].unique())], names=["store_id", "product_id"]).to_frame(index=False) for l, c in cols.items()}


def presence(final: pd.DataFrame, origin: pd.Timestamp, variant="M2_BASELINE") -> dict:
    f = final[(final.forecast_origin == origin) & (final.variant == variant)]
    out = {}
    for lvl, g in f.groupby("hierarchy_level"):
        out[lvl] = g.groupby(["store_id", "product_id"]).agg(n_weeks=("reconciled_prediction", lambda s: int(s.notna().sum())),
                                                             recon_status=("reconciliation_status", lambda s: "|".join(sorted(set(s.astype(str)))))).reset_index()
    return out


def bad_weeks(obs: pd.DataFrame, H: pd.DataFrame, origin: pd.Timestamp) -> dict:
    b = obs[(obs.week_start_date <= origin) & obs.observation_status.isin(["UNEXPLAINED_ABSENCE", "NULL_SALES"])].drop(columns=["subclass_id"], errors="ignore").merge(
        H[["master_style_id", "subclass_id", "class_id"]], on="master_style_id")
    agg = lambda k: b.groupby(["store_id", k]).agg(bad_weeks=("week_start_date", "nunique"), gap_styles=("master_style_id", lambda s: ",".join(sorted(set(s))))).reset_index().rename(columns={k: "product_id"})
    return {"class": agg("class_id"), "subclass": agg("subclass_id")}


# ------------------------------------------------------------------ Parts A-C
def assess_origin(o_s, meta, obs, H, reg, shares, feats, final, U):
    o = pd.Timestamp(o_s)
    pres = presence(final, o)
    bad = bad_weeks(obs, H, o)
    launch = obs.drop_duplicates("series_id")[["store_id", "master_style_id", "launch_date"]].rename(columns={"master_style_id": "product_id"})
    gm = meta[meta.origin == o_s].assign(store_id=lambda d: d.series.str.split("|").str[0], product_id=lambda d: d.series.str.split("|").str[1])
    tabs = {}

    def base(lvl):
        p = pres.get(lvl, pd.DataFrame(columns=["store_id", "product_id", "n_weeks", "recon_status"]))
        t = U[lvl].merge(p, on=["store_id", "product_id"], how="left")
        t["n_weeks"] = t.n_weeks.fillna(0).astype(int)
        t["recon_status"] = t.recon_status.fillna("NO_FORECAST_ROWS")
        return t

    msu = base("master_style").merge(H[["master_style_id", "subclass_id", "class_id"]].rename(columns={"master_style_id": "product_id"}), on="product_id").merge(launch, on=["store_id", "product_id"], how="left")
    msu["nyl"] = msu.launch_date > o
    for lvl, key in (("class", "class_id"), ("subclass", "subclass_id")):
        t = base(lvl).merge(gm[gm.level == lvl][["store_id", "product_id", "n_train_targets"]], on=["store_id", "product_id"], how="left")
        t = t.merge(gate(feats, lvl, o)[["store_id", "product_id", "gate_reason", "gate_ok", "valid_obs_52"]], on=["store_id", "product_id"], how="left")
        t = t.merge(msu.groupby(["store_id", key]).nyl.all().rename("all_nyl").reset_index().rename(columns={key: "product_id"}), on=["store_id", "product_id"], how="left")
        t = t.merge(bad[lvl], on=["store_id", "product_id"], how="left")
        t["bad_weeks"] = t.bad_weeks.fillna(0).astype(int)
        t["gap_styles"] = t.gap_styles.fillna("")
        t["nyl"] = t.all_nyl.fillna(False).astype(bool)
        t["gate_reason"] = t.gate_reason.fillna("")
        t["gate_ok"] = t.gate_ok.fillna(False).astype(bool)
        ok = t.n_weeks == 13
        t["primary_reason"] = np.where(ok, "", np.select([t.nyl, t.gate_reason == "INSUFFICIENT_FEATURE_HISTORY", t.gate_reason == "INSUFFICIENT_TRAINING_HISTORY", t.gate_reason == "NO_PREDICT_ROWS_AT_ORIGIN"],
                                                         ["NOT_YET_LAUNCHED", "INSUFFICIENT_FEATURE_HISTORY", "INSUFFICIENT_TRAINING_HISTORY", "INSUFFICIENT_FEATURE_HISTORY"], "TECHNICAL_FAILURE"))
        t["secondary_reason"] = np.where(t.primary_reason.isin(["INSUFFICIENT_FEATURE_HISTORY", "INSUFFICIENT_TRAINING_HISTORY"]), "CLIENT_DECISION_PENDING", "")
        t["eligible"] = ok | (t.gate_ok & ~t.nyl)
        tabs[lvl] = t
    sub = tabs["subclass"].set_index(["store_id", "product_id"])
    msu = msu.merge(shares[shares.forecast_origin == o][["store_id", "master_style_id", "share_available_flag", "fallback_required_flag"]].rename(columns={"master_style_id": "product_id"}), on=["store_id", "product_id"], how="left")
    msu = msu.merge(reg[reg.forecast_origin == o][["store_id", "master_style_id", "valid_history_weeks"]].rename(columns={"master_style_id": "product_id"}), on=["store_id", "product_id"], how="left")
    msu["share_ok"] = msu.share_available_flag.fillna(False).astype(bool) & ~msu.fallback_required_flag.fillna(True).astype(bool)
    msu["parent_ok"] = [bool(sub.n_weeks.get((s, c), 0) == 13) for s, c in zip(msu.store_id, msu.subclass_id)]
    msu["parent_root"] = [sub.primary_reason.get((s, c), "") for s, c in zip(msu.store_id, msu.subclass_id)]
    ok = msu.n_weeks == 13
    msu["primary_reason"] = np.where(ok, "", np.select([msu.nyl, ~msu.parent_ok, ~msu.share_ok], ["NOT_YET_LAUNCHED", "MISSING_PARENT_FORECAST", "MISSING_ALLOCATION_SHARE"], "TECHNICAL_FAILURE"))
    msu["secondary_reason"] = np.where(msu.primary_reason == "MISSING_PARENT_FORECAST", "ROOT_" + msu.parent_root.astype(str) + ";CLIENT_DECISION_PENDING", "")
    msu["eligible"] = ok | (~msu.nyl & msu.parent_ok & msu.share_ok)
    msu["bad_weeks"] = 0
    tabs["master_style"] = msu
    cl = tabs["class"].set_index(["store_id", "product_id"])
    for lvl, child_tab, kid_col, grp in (("department", cl, "class_id", H.drop_duplicates("class_id").groupby("department_id").class_id.apply(list)), ):
        d = base(lvl)
        d["children"] = d.product_id.map(grp)
        d["missing_children"] = [[c for c in ch if child_tab.n_weeks.get((s, c), 0) != 13] for s, ch in zip(d.store_id, d.children)]
        tabs[lvl] = d
    dp = tabs["department"].set_index(["store_id", "product_id"])
    d = base("division")
    d["children"] = d.product_id.map(H.drop_duplicates("department_id").groupby("division_id").department_id.apply(list))
    d["missing_children"] = [[x for x in ch if dp.n_weeks.get((s, x), 0) != 13] for s, ch in zip(d.store_id, d.children)]
    tabs["division"] = d
    for lvl in ("department", "division"):
        t = tabs[lvl]
        t["primary_reason"] = np.where(t.n_weeks == 13, "", "INCOMPLETE_HIERARCHY")
        t["secondary_reason"] = np.where(t.n_weeks == 13, "", "ROOT_MISSING_" + t.missing_children.map(lambda m: "+".join(m)) + ";CLIENT_DECISION_PENDING")
        t["nyl"] = False; t["eligible"] = True; t["bad_weeks"] = 0
    rows = []
    for lvl in LEVELS:
        t = tabs[lvl]
        n_c, nyl, oos = len(t), int(t.nyl.sum()), 0
        ins = n_c - nyl - oos
        complete = int((t.n_weeks == 13).sum())
        partial = int(((t.n_weeks > 0) & (t.n_weeks < 13)).sum())
        miss = ins - complete - partial
        row = dict(origin=o_s, hierarchy_level=lvl, candidate_series=n_c, not_yet_launched=nyl, out_of_sow_scope=oos, in_scope_series=ins,
                   eligible_series=int(t[~t.nyl].eligible.sum()), forecasted_series=complete + partial, missing_forecast_series=miss, complete_13_week_series=complete, partial_series=partial,
                   coverage_pct_in_scope=round(100 * complete / ins, 2) if ins else np.nan, coverage_pct_of_candidates=round(100 * complete / n_c, 2))
        for code in REMEDY:
            row[f"missing_{code.lower()}"] = int(((t.primary_reason == code) & ~t.nyl).sum())
        row["reconciles"] = bool(n_c == nyl + oos + complete + partial + miss and miss == sum(row[f"missing_{c.lower()}"] for c in REMEDY if c != "NOT_YET_LAUNCHED"))
        rows.append(row)
    return pd.DataFrame(rows), tabs


def missing_register(o_s, tabs):
    out = []
    for lvl in LEVELS:
        t = tabs[lvl]
        m = t[(t.primary_reason != "")]
        if m.empty:
            continue
        r = pd.DataFrame(dict(origin=o_s, store_id=m.store_id, product_id=m.product_id, hierarchy_level=lvl))
        r["launch_status"] = np.where(m.nyl, "NOT_YET_LAUNCHED", "LAUNCHED")
        r["eligibility"] = np.where(m.eligible, "ELIGIBLE", "NOT_ELIGIBLE")
        if lvl in ("class", "subclass"):
            r["valid_training_weeks"] = m.n_train_targets.fillna(0).astype(int)
            r["feature_availability"] = np.where(m.gate_reason == "INSUFFICIENT_FEATURE_HISTORY", "INSUFFICIENT_VALID_OBS_52", "AVAILABLE")
            r["parent_forecast_available"] = "NOT_REQUIRED"; r["allocation_share_available"] = "NOT_APPLICABLE"
            r["gap_bad_weeks_in_history"] = m.bad_weeks; r["gap_styles"] = m.gap_styles
        elif lvl == "master_style":
            r["valid_training_weeks"] = m.valid_history_weeks.fillna(0).astype(int)
            r["feature_availability"] = "NOT_REQUIRED_FOR_ALLOCATION"
            r["parent_forecast_available"] = np.where(m.parent_ok, "YES", "NO"); r["allocation_share_available"] = np.where(m.share_ok, "YES", "NO")
            r["gap_bad_weeks_in_history"] = 0; r["gap_styles"] = ""
        else:
            r["valid_training_weeks"] = np.nan; r["feature_availability"] = "NOT_APPLICABLE"
            r["parent_forecast_available"] = "NO"; r["allocation_share_available"] = "NOT_APPLICABLE"
            r["gap_bad_weeks_in_history"] = 0; r["gap_styles"] = ""
        r["primary_reason"] = m.primary_reason
        r["secondary_reason"] = m.secondary_reason
        pr = m.primary_reason
        r["category"] = np.select([pr == "NOT_YET_LAUNCHED", pr == "TECHNICAL_FAILURE", pr == "MISSING_ALLOCATION_SHARE", pr.isin(["MISSING_PARENT_FORECAST", "INCOMPLETE_HIERARCHY"]), r.gap_bad_weeks_in_history > 0],
                                  ["SOW_SCOPE", "TECHNICAL_DEFECT", "CLIENT_DECISION", "DATA_LIMITATION", "DATA_LIMITATION"], "MODEL_FEASIBILITY")
        r["category_secondary"] = np.where(pr == "NOT_YET_LAUNCHED", "", "MODEL_FEASIBILITY;CLIENT_DECISION")
        r["downstream_allocation_failure"] = np.where(pr == "NOT_YET_LAUNCHED", "NO",
                                              np.where(lvl == "subclass", "YES - child master styles cannot be allocated",
                                              np.where(lvl == "class", "YES - subclass anchor and department roll-up missing", "NO")))
        r["potential_remediation"] = pr.map(REMEDY)
        out.append(r)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["origin", "store_id", "product_id", "hierarchy_level", "primary_reason", "category"])


def hierarchy_coverage(o_s, tabs, H):
    cl, sb, mst, dp, dv = (tabs[k].set_index(["store_id", "product_id"]) for k in ("class", "subclass", "master_style", "department", "division"))
    sub_of = H.drop_duplicates("subclass_id").set_index("subclass_id").class_id
    cl_of = H.drop_duplicates("class_id").set_index("class_id").department_id
    dep_of = H.drop_duplicates("department_id").set_index("department_id").division_id
    rows = []
    for (s, c), r in cl.iterrows():
        subs = list(sub_of.index[sub_of == c]); sub_ok = [x for x in subs if sb.n_weeks.get((s, x), 0) == 13]
        launched = [x for x in H[H.class_id == c].master_style_id if not bool(mst.nyl.get((s, x), False))]
        st_ok = [x for x in launched if mst.n_weeks.get((s, x), 0) == 13]
        cls_ok = r.n_weeks == 13
        coherent = cls_ok and len(sub_ok) == len(subs) and len(st_ok) == len(launched)
        status = "COHERENT" if coherent else ("UNAVAILABLE" if not cls_ok and not sub_ok and not st_ok else "PARTIAL")
        noanchor = [x for x in sub_ok if "NO_PARENT_ANCHOR" in sb.recon_status.get((s, x), "")]
        rows.append(dict(origin=o_s, chain="Class>Subclass>MasterStyle", store_id=s, node_level="class", node_id=c, node_forecast_available=bool(cls_ok),
                         expected_children=len(subs), available_children=len(sub_ok), missing_children=";".join(sorted(set(subs) - set(sub_ok))),
                         expected_grandchildren=len(launched), available_grandchildren=len(st_ok), hierarchy_status=status, no_parent_anchor_children=len(noanchor),
                         affected_by_missing_class=bool((not cls_ok) and sub_ok), affected_by_missing_subclass=len(sub_ok) < len(subs), incomplete_rollup=False))
    for tab, parent_of, lvl, chain in ((dp, cl_of, "department", "Class>Department"), (dv, dep_of, "division", "Department>Division")):
        childtab = cl if lvl == "department" else dp
        for (s, n), r in tab.iterrows():
            ch = list(parent_of.index[parent_of == n]); ok = [x for x in ch if childtab.n_weeks.get((s, x), 0) == 13]
            rows.append(dict(origin=o_s, chain=chain, store_id=s, node_level=lvl, node_id=n, node_forecast_available=bool(r.n_weeks == 13), expected_children=len(ch), available_children=len(ok),
                             missing_children=";".join(sorted(set(ch) - set(ok))), expected_grandchildren=np.nan, available_grandchildren=np.nan,
                             hierarchy_status="COHERENT" if len(ok) == len(ch) and r.n_weeks == 13 else ("UNAVAILABLE" if not ok else "PARTIAL"), no_parent_anchor_children=0,
                             affected_by_missing_class=bool(lvl == "department" and len(ok) < len(ch)), affected_by_missing_subclass=False, incomplete_rollup=bool(len(ok) < len(ch))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Parts D/E
def season_feasibility(cfg, frames, feats, shares, H, act, obs, U):
    man = frames["manifest"]
    weeks = pd.DatetimeIndex(sorted(frames["class"].week_start_date.unique()))
    first, last = weeks.min(), weeks.max()
    launch = obs.drop_duplicates("series_id")[["store_id", "master_style_id", "launch_date"]]
    sub_of = H.set_index("master_style_id").subclass_id
    cands = [(pd.Timestamp("2025-10-06") - pd.Timedelta(weeks=cfg.lead_weeks), "HYPOTHETICAL_SEASON_1_OCT_DEC_2025", False)]
    cands += [(r.forecast_origin, r.origin_type, True) for r in man.itertuples()]
    rows = []
    for origin, otype, in_man in cands:
        origin = pd.Timestamp(origin)
        t0 = origin + pd.Timedelta(weeks=cfg.lead_weeks); t1 = origin + pd.Timedelta(weeks=cfg.lead_weeks + 12)
        hist = int(((weeks <= origin) & (weeks >= first)).sum())
        in_data = bool(t1 <= last)
        row = dict(season_label=f"{t0:%b %Y}-{t1:%b %Y}", forecast_origin=origin.date(), origin_type=otype, in_origin_manifest=in_man, training_cutoff=origin.date(),
                   target_start=t0.date(), target_end=t1.date(), available_history_weeks=hist, target_weeks_in_data=in_data,
                   origin_history_requirement_weeks=ORIGIN_HISTORY, meets_origin_history=hist >= ORIGIN_HISTORY, min_distinct_train_targets_required=MIN_TARGETS)
        if not in_man:
            row.update(distinct_train_targets_class=f"NOT_COMPUTABLE (<= {hist} history weeks)", expected_coverage_pct=0.0, min_level_coverage_pct=0.0, feasibility="NOT_FEASIBLE",
                       blocking_conditions=f"Only {hist} weeks of history exist before the origin (< {ORIGIN_HISTORY} required), so < {MIN_TARGETS} distinct training targets are possible; origin absent from manifest and feature files; thresholds not relaxed.",
                       additional_data_required="Sales history starting about 52 weeks before an Oct-2024 origin (i.e. from about Oct 2023 or earlier); cannot be fabricated.",
                       limitation_type="HISTORICAL_DATA_LIMITATION")
            for l in LEVELS:
                row[f"in_scope_{l}"] = np.nan; row[f"eligible_{l}"] = 0; row[f"evaluable_{l}"] = 0
            rows.append(row); continue
        g = {l: gate(feats, l, origin) for l in ("class", "subclass")}
        row["distinct_train_targets_class"] = f"{int(g['class'].n_train_targets.min())}-{int(g['class'].n_train_targets.max())}"
        nyl = set(zip(launch[launch.launch_date > origin].store_id, launch[launch.launch_date > origin].master_style_id))
        sh = shares[(shares.forecast_origin == origin) & shares.share_available_flag.astype(bool) & ~shares.fallback_required_flag.astype(bool)]
        shok = set(zip(sh.store_id, sh.master_style_id))
        fore = {"class": set(map(tuple, g["class"][g["class"].gate_ok][["store_id", "product_id"]].to_numpy())),
                "subclass": set(map(tuple, g["subclass"][g["subclass"].gate_ok][["store_id", "product_id"]].to_numpy()))}
        fore["master_style"] = {(s, m) for s, m in zip(U["master_style"].store_id, U["master_style"].product_id) if (s, m) not in nyl and (s, m) in shok and (s, sub_of[m]) in fore["subclass"]}
        fore["department"] = {(s, d) for s, d in zip(U["department"].store_id, U["department"].product_id) if all((s, c) in fore["class"] for c in H[H.department_id == d].class_id.unique())}
        fore["division"] = {(s, v) for s, v in zip(U["division"].store_id, U["division"].product_id) if all((s, d) in fore["department"] for d in H[H.division_id == v].department_id.unique())}
        tw = pd.date_range(t0, periods=13, freq="7D")
        a = act[act.target_week.isin(tw)].groupby(["level", "store_id", "product_id"]).actual_units.apply(lambda s: bool(s.notna().all() and len(s) == 13)).rename("complete").reset_index()
        pcts = []
        for l in LEVELS:
            comp = a[a.level == l].set_index(["store_id", "product_id"]).complete
            ins = len(U[l]) - (len(nyl) if l == "master_style" else 0)
            ev = sum(bool(comp.get(k, False)) for k in fore[l]) if in_data else 0
            row[f"in_scope_{l}"] = ins; row[f"eligible_{l}"] = len(fore[l]); row[f"evaluable_{l}"] = ev
            pcts.append(100 * ev / ins if ins else 0)
        row["expected_coverage_pct"] = round(float(np.mean(pcts)), 1)
        row["min_level_coverage_pct"] = round(float(min(pcts)), 1)
        if not in_data:
            row.update(feasibility="NOT_FEASIBLE", blocking_conditions="No actuals exist for the target weeks (final forecast origin).", limitation_type="HISTORICAL_DATA_LIMITATION",
                       additional_data_required="Actuals for the 2028 target weeks (not yet observable).")
        elif hist < ORIGIN_HISTORY or row["eligible_subclass"] == 0:
            row.update(feasibility="NOT_FEASIBLE", blocking_conditions=f"No series meets the existing gates: distinct training targets {row['distinct_train_targets_class']} (< {MIN_TARGETS} required) at an origin with {hist} history weeks; thresholds not relaxed.", limitation_type="HISTORICAL_DATA_LIMITATION", additional_data_required="About 52+ distinct training target weeks before this origin, i.e. earlier-start history (cannot be fabricated).")
        elif min(pcts) >= cfg.feasible_pct:
            row.update(feasibility="FEASIBLE", blocking_conditions="", limitation_type="", additional_data_required="")
        else:
            row.update(feasibility="PARTIALLY_FEASIBLE",
                       blocking_conditions=f"{row['in_scope_class'] - row['eligible_class']} classes and {row['in_scope_subclass'] - row['eligible_subclass']} subclasses ineligible (gap-style partial totals under complete-only); "
                                           f"{row['in_scope_department'] - row['evaluable_department']} department and {row['in_scope_division'] - row['evaluable_division']} division series not evaluable.",
                       limitation_type="HISTORICAL_DATA_LIMITATION; CLIENT_DECISION_DEPENDENCY",
                       additional_data_required="Resolved gap weeks for 4 styles or a client decision on gap-week treatment; any further season needs more history.")
        rows.append(row)
    return pd.DataFrame(rows)
