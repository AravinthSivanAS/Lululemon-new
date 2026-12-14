"""Isolated, forecast-origin-aware data-preparation pipeline (SOW-aligned).

Run:  py src/lemon/prep_pipeline.py          (writes to Data/prepared/, never to Data/processed/)

Scope: validation, observation status, missing-sales treatment, stockout / lost-sales correction,
hierarchy aggregation with completeness, lifecycle, forecastability registry, historical shares,
forecast-origin manifest, input readiness and quality gates.
NOT in scope: lag / rolling features, model training, forecasting, reconciliation.

Design notes
- The source workbook is read-only. `lemon.data_preparation` is NOT imported (it writes Data/processed/ on import).
- Every threshold below is a PROVISIONAL POC default exposed through `PrepConfig`; none is client-approved.
- Origin safety: eligibility and shares only see weeks <= origin. The lost-sales estimate for week t only sees
  weeks < t, so it is valid at any origin >= t. Perturbation replays in the quality gates prove both.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]

HIERARCHY = ["division_id", "department_id", "class_id", "subclass_id", "master_style_id"]
LEVELS = [("master_style", "master_style_id"), ("subclass", "subclass_id"), ("class", "class_id"),
          ("department", "department_id"), ("division", "division_id")]
TARGET_STATUSES = ("OBSERVED_POSITIVE", "OBSERVED_ZERO", "STOCKOUT_ZERO")
ALL_STATUSES = TARGET_STATUSES + ("NULL_SALES", "PRE_LAUNCH", "UNEXPLAINED_ABSENCE", "NOT_RANGED")
CONFIRMED = ("CONFIRMED_FULL_STOCKOUT", "CONFIRMED_PARTIAL_STOCKOUT")
REQUIRED_COLUMNS = [
    "week_start_date", "store_id", "master_style_id", "subclass_id", "class_id", "department_id", "division_id",
    "master_style_name", "subclass_name", "class_name", "department_name", "division_name", "series_id",
    "launch_date", "store_open_date", "eligibility_start_date", "eligibility_end_date", "product_eligible_flag",
    "units_sold", "regular_price", "selling_price", "sales_revenue", "opening_inventory", "received_inventory",
    "closing_inventory", "stockout_flag", "stockout_days", "availability_pct", "holiday_flag", "promotion_flag",
    "missing_data_flag", "data_status", "planned_sales_units"]
_SERIES_COLS = ["store_id", "master_style_id", "subclass_id", "class_id", "department_id", "division_id",
                "launch_date", "store_open_date", "eligibility_start_date", "eligibility_end_date"]
_SRC_COLS = ["units_sold", "missing_data_flag", "data_status", "stockout_flag", "stockout_days", "availability_pct",
             "opening_inventory", "received_inventory", "closing_inventory", "product_eligible_flag", "promotion_flag"]
# EDA checkpoints (from the EDA notebook): used ONLY to reconcile recomputed values, never as pipeline logic.
EDA_CHECKPOINTS = {
    "rows": 33650, "columns": 53, "weeks": 156, "stores": 5, "divisions": 2, "departments": 4, "classes": 8,
    "subclasses": 16, "master_styles": 48, "series": 240, "panel_rows": 37440, "coverage_pct": 89.9,
    "OBSERVED_POSITIVE": 32828, "OBSERVED_ZERO": 573, "STOCKOUT_ZERO": 118, "NULL_SALES": 131, "PRE_LAUNCH": 2880,
    "UNEXPLAINED_ABSENCE": 910, "partial_stockouts": 549, "suspected_stockouts": 201, "partial_subclass_totals": 3921}


@dataclass(frozen=True)
class PrepConfig:
    source_path: Path = PROJECT_DIR / "Data" / "weekly_sales_forecasting.xlsx"
    output_dir: Path = PROJECT_DIR / "Data" / "prepared"
    existing_subclass_file: Path = PROJECT_DIR / "Data" / "processed" / "subclass_sales.csv"  # read-only reference
    # calendar / origins
    lead_time_weeks: int = 52
    target_weeks: int = 13
    min_origin_history_weeks: int = 52
    origins: tuple | None = None            # explicit ISO dates; None -> last Monday of each valid month
    include_final_origin: bool = True       # last data week; target lies beyond the data (no validation period)
    # lifecycle (PROVISIONAL)
    new_age_weeks: int = 26
    established_age_weeks: int = 52
    # eligibility (PROVISIONAL; EDA's 104-week screen cannot hold at a 91-week backtest origin)
    min_valid_history_weeks: int = 52
    max_missing_pct: float = 5.0
    max_longest_missing_gap_weeks: int | None = None
    max_genuine_zero_share: float = 0.05
    allowed_demand_classes: tuple = ("smooth",)
    adi_cutoff: float = 1.32
    cv2_cutoff: float = 0.49
    min_weeks_for_demand_class: int = 26
    direct_subclasses: tuple | None = None  # client-selected subclasses; None = not yet decided (UNCONFIRMED)
    # historical shares (PROVISIONAL)
    share_window_weeks: int = 52
    share_short_history_weeks: int = 26
    share_units_column: str = "units_sold_original"
    # stockout / lost sales (PROVISIONAL)
    suspected_closing_inventory_max: float = 0.0
    lost_sales_lookback_weeks: int = 26
    min_reference_weeks: int = 4
    high_quality_reference_weeks: int = 8
    comparable_match_cols: tuple = ("holiday_flag", "promotion_flag")


# --------------------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------------------
def _row(section, check_id, item, status, observed="", reference="", detail="", leakage=""):
    return dict(section=section, check_id=check_id, item=item, status=status, observed_value=observed,
                reference_value=reference, detail=detail, leakage_sensitive=leakage)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sorted(df):
    return df.sort_values(["series_id", "week_start_date"], kind="mergesort").reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------------
# Step 1: source validation
# --------------------------------------------------------------------------------------------------------------
def load_and_validate_data(cfg: PrepConfig):
    """Read the source workbook (read-only) and return (df, validation_rows). Nothing is corrected."""
    df = pd.read_excel(cfg.source_path)
    R, S = [], "SOURCE_VALIDATION"
    miss = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    R.append(_row(S, "V01", "Required columns present", "BLOCKED" if miss else "PASS", len(df.columns), len(REQUIRED_COLUMNS), f"missing: {miss}" if miss else ""))
    if miss:
        return df, R
    dates = ["week_start_date", "launch_date", "store_open_date", "eligibility_start_date"]
    nums = ["units_sold", "selling_price", "sales_revenue", "opening_inventory", "closing_inventory", "stockout_flag"]
    bad = [c for c in dates if not pd.api.types.is_datetime64_any_dtype(df[c])] + [c for c in nums if not pd.api.types.is_numeric_dtype(df[c])]
    R.append(_row(S, "V02", "Column types (dates datetime, measures numeric)", "BLOCKED" if bad else "PASS", len(bad), 0, f"bad: {bad}" if bad else ""))
    wk = pd.DatetimeIndex(sorted(df.week_start_date.unique()))
    reg = bool((wk.dayofweek == 0).all() and (np.diff(wk.values).astype("timedelta64[D]").astype(int) == 7).all())
    R.append(_row(S, "V03", "Weekly date consistency (Mondays, 7-day spacing)", "PASS" if reg else "BLOCKED", len(wk), "", f"{wk.min().date()} -> {wk.max().date()}"))
    dup = int(df.duplicated(["store_id", "master_style_id", "week_start_date"]).sum())
    R.append(_row(S, "V04", "Unique Store x Style x Week keys", "PASS" if dup == 0 else "BLOCKED", dup, 0))
    neg = int((df.units_sold < 0).sum())
    R.append(_row(S, "V05", "Non-negative units_sold", "PASS" if neg == 0 else "BLOCKED", neg, 0))
    viol = 0
    for child, parent in zip(HIERARCHY[1:][::-1], HIERARCHY[:-1][::-1]):  # master->subclass->class->dept->division
        viol += int((df.groupby(child)[parent].nunique() > 1).sum())
    for k in ["division", "department", "class", "subclass", "master_style"]:
        p = df[[f"{k}_id", f"{k}_name"]].drop_duplicates()
        viol += int(p[f"{k}_id"].duplicated().sum() + p[f"{k}_name"].duplicated().sum())
    R.append(_row(S, "V06", "Hierarchy mappings (child->one parent; id<->name 1:1)", "PASS" if viol == 0 else "BLOCKED", viol, 0))
    ser_var = int((df.groupby("series_id")[["launch_date", "eligibility_start_date", "store_open_date"]].nunique() > 1).any(axis=1).sum())
    R.append(_row(S, "V07", "Launch / eligibility / store-open constant within series", "PASS" if ser_var == 0 else "WARNING", ser_var, 0, f"launch dates null: {int(df.launch_date.isna().sum())}"))
    exp = df[["launch_date", "store_open_date"]].max(axis=1)
    mism = int((exp != df.eligibility_start_date).sum())
    R.append(_row(S, "V08", "eligibility_start_date == max(launch_date, store_open_date)", "PASS" if mism == 0 else "WARNING", mism, 0,
                  f"product_eligible_flag values={sorted(df.product_eligible_flag.dropna().unique().tolist())}; eligibility_end_date non-null={int(df.eligibility_end_date.notna().sum())} (explicit eligibility carries no information)"))
    early = int((df.week_start_date + pd.Timedelta(days=6) < df.eligibility_start_date).sum())
    R.append(_row(S, "V09", "Source rows before eligibility start", "PASS" if early == 0 else "WARNING", early, 0))
    nn = df[df.units_sold.notna()]
    rev = int(((nn.sales_revenue - nn.units_sold * nn.selling_price).abs() > 0.01).sum())
    R.append(_row(S, "V10", "Revenue = units x selling price (tol 0.01)", "PASS" if rev == 0 else "WARNING", rev, 0))
    inv = int(((nn.opening_inventory + nn.received_inventory - nn.units_sold - nn.closing_inventory).abs() > 1e-6).sum())
    s = df.sort_values(["series_id", "week_start_date"])
    prev = s.groupby("series_id").closing_inventory.shift()
    consec = s.groupby("series_id").week_start_date.diff() == pd.Timedelta(days=7)
    chain = int(((s.opening_inventory - prev).abs() > 1e-6)[consec & prev.notna() & s.opening_inventory.notna()].sum())
    R.append(_row(S, "V11", "Inventory balance (open+recv-sold=close) and opening = prior closing", "PASS" if inv + chain == 0 else "WARNING", inv + chain, 0, f"balance breaks={inv}; chain breaks={chain}"))
    ind = int(((df.missing_data_flag == 1) != df.units_sold.isna()).sum() + ((df.data_status == "Missing") != df.units_sold.isna()).sum())
    R.append(_row(S, "V12", "Missing-data indicators agree with null units_sold", "PASS" if ind == 0 else "WARNING", ind, 0))
    return df, R


# --------------------------------------------------------------------------------------------------------------
# Step 2-3: weekly observation status and target availability
# --------------------------------------------------------------------------------------------------------------
def build_weekly_observation_status(df: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    """Expected Store x Style x Week panel with one observation_status per cell. Absent rows are never zero."""
    weeks = pd.DatetimeIndex(sorted(df.week_start_date.unique()))
    st = df.sort_values(["series_id", "week_start_date"]).groupby("series_id")[_SERIES_COLS].first().reset_index()
    grid = pd.MultiIndex.from_product([st.series_id.tolist(), weeks], names=["series_id", "week_start_date"]).to_frame(index=False)
    grid = grid.merge(st, on="series_id", how="left")
    grid["eligibility_end_date"] = pd.to_datetime(grid.eligibility_end_date)   # source column is all-null float
    src =df[["series_id", "week_start_date"] + _SRC_COLS].copy()
    src["source_row_present"] = True
    grid = grid.merge(src, on=["series_id", "week_start_date"], how="left")
    grid["source_row_present"] = grid.source_row_present.fillna(False).astype(bool)
    grid["holiday_flag"] = grid.week_start_date.map(df.groupby("week_start_date").holiday_flag.max())
    grid = _sorted(grid)
    elig = grid.eligibility_start_date.fillna(grid[["launch_date", "store_open_date"]].max(axis=1))
    wk_end = grid.week_start_date + pd.Timedelta(days=6)
    before_start = (wk_end < elig).to_numpy()
    after_end = (grid.eligibility_end_date.notna() & (grid.week_start_date > grid.eligibility_end_date)).to_numpy()
    present = grid.source_row_present.to_numpy()
    u = grid.units_sold
    not_ranged = after_end | (present & (grid.product_eligible_flag == 0).to_numpy())
    grid["observation_status"] = np.select(
        [not_ranged, present & u.isna().to_numpy(), present & ((u == 0) & (grid.stockout_flag == 1)).to_numpy(),
         present & (u == 0).to_numpy(), present, before_start],
        ["NOT_RANGED", "NULL_SALES", "STOCKOUT_ZERO", "OBSERVED_ZERO", "OBSERVED_POSITIVE", "PRE_LAUNCH"], default="UNEXPLAINED_ABSENCE")
    grid["expected_active_flag"] = ~grid.observation_status.isin(["PRE_LAUNCH", "NOT_RANGED"])
    return grid


def prepare_sales_targets(grid: pd.DataFrame) -> pd.DataFrame:
    """Target availability and missing-data treatment. Nulls are preserved; nothing is zero-filled or interpolated."""
    g = grid.copy()
    g = g.rename(columns={"units_sold": "units_sold_original"})
    s = g.observation_status
    g["target_available_flag"] = s.isin(TARGET_STATUSES)
    reason = {"NULL_SALES": "NULL_UNITS_SOLD_IN_SOURCE", "UNEXPLAINED_ABSENCE": "ABSENT_AFTER_LAUNCH_CAUSE_UNCONFIRMED",
              "PRE_LAUNCH": "BEFORE_LAUNCH_OR_ELIGIBILITY", "NOT_RANGED": "EXPLICIT_NOT_RANGED_EVIDENCE"}
    treat = {"NULL_SALES": "EXCLUDE_TARGET_NULL_PRESERVED", "UNEXPLAINED_ABSENCE": "EXCLUDE_TARGET_CLIENT_CONFIRMATION_REQUIRED",
             "PRE_LAUNCH": "NOT_EXPECTED_OBSERVATION", "NOT_RANGED": "NOT_EXPECTED_OBSERVATION",
             "STOCKOUT_ZERO": "USE_AS_RECORDED_CENSORED_DEMAND", "OBSERVED_ZERO": "USE_AS_RECORDED", "OBSERVED_POSITIVE": "USE_AS_RECORDED"}
    g["missing_reason"] = s.map(reason).fillna("")
    g["treatment_status"] = s.map(treat)
    flag = s.isin(["NULL_SALES", "UNEXPLAINED_ABSENCE"])
    run = ((s != s.shift()) | (g.series_id != g.series_id.shift())).cumsum()
    g["missing_run_weeks"] = np.where(flag, flag.groupby(run).transform("size"), 0)
    return g


# --------------------------------------------------------------------------------------------------------------
# Step 4: stockout classification and rule-based lost-sales estimate
# --------------------------------------------------------------------------------------------------------------
def classify_stockouts(grid: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    """Confirmed (source flag) vs suspected (sell-out evidence, no flag) vs none vs unknown. Suspected stays separate."""
    g = grid.copy()
    tav, flag, units = g.target_available_flag, g.stockout_flag, g.units_sold_original
    full_ev = (g.availability_pct == 0) | ((g.opening_inventory + g.received_inventory) == 0)
    g["stockout_status"] = np.select(
        [~tav | flag.isna(), (flag == 1) & (units == 0) & full_ev, flag == 1,
         (flag == 0) & (g.closing_inventory <= cfg.suspected_closing_inventory_max) & (units > 0)],
        ["UNKNOWN", "CONFIRMED_FULL_STOCKOUT", "CONFIRMED_PARTIAL_STOCKOUT", "SUSPECTED_STOCKOUT"], default="NO_STOCKOUT")
    return g


def estimate_lost_sales(grid: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    """Rule: unconstrained demand for a confirmed-stockout week = mean of the series' prior in-stock weeks that are
    comparable (same holiday / promotion state) inside a look-back window. Only weeks strictly BEFORE t are used, so the
    estimate is leakage-safe for any origin >= t. units_sold_original is never replaced; estimates are provisional."""
    g = grid
    n = len(g)
    lost, adj, rmean = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    applied, prov, nref = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, int)
    method, quality = np.full(n, "NOT_APPLICABLE", dtype=object), np.full(n, "TARGET_UNAVAILABLE", dtype=object)
    units, tav, ss = g.units_sold_original.to_numpy(float), g.target_available_flag.to_numpy(bool), g.stockout_status.to_numpy(object)
    nostock, susp, unk = tav & (ss == "NO_STOCKOUT"), tav & (ss == "SUSPECTED_STOCKOUT"), tav & (ss == "UNKNOWN")
    conf = tav & np.isin(ss, CONFIRMED)
    adj[nostock | susp | unk] = units[nostock | susp | unk]
    lost[nostock] = 0.0
    method[nostock], quality[nostock] = "NONE_IN_STOCK", "NOT_REQUIRED"
    method[susp], quality[susp] = "NONE_SUSPECTED_NOT_CORRECTED", "SUSPECTED_NOT_CORRECTED"
    method[unk], quality[unk] = "NONE_STATUS_UNKNOWN", "STOCKOUT_STATUS_UNKNOWN"
    match = [g[c].to_numpy() for c in cfg.comparable_match_cols]
    start = (np.arange(n) - g.groupby("series_id").cumcount().to_numpy())
    label = f"PRIOR_INSTOCK_MEAN_{cfg.lost_sales_lookback_weeks}W_MATCH_{'+'.join(cfg.comparable_match_cols) or 'NONE'}"
    for p in np.flatnonzero(conf):
        idx = np.arange(max(start[p], p - cfg.lost_sales_lookback_weeks), p)
        ok = nostock[idx].copy()
        for m in match:
            ok &= (m[idx] == m[p])
        refs = units[idx][ok]
        nref[p], prov[p], method[p] = len(refs), True, label
        if len(refs) < cfg.min_reference_weeks:
            quality[p] = "INSUFFICIENT_COMPARABLE_HISTORY"   # adjusted demand left unavailable (never invented)
            continue
        rm = float(refs.mean())
        lost[p] = max(0.0, rm - units[p])
        adj[p], rmean[p], applied[p] = units[p] + lost[p], rm, lost[p] > 0
        quality[p] = "HIGH" if len(refs) >= cfg.high_quality_reference_weeks else "MEDIUM"
    out = g.copy()
    out["estimated_lost_sales"], out["adjusted_demand_units"] = lost, adj
    out["correction_applied_flag"], out["correction_method"], out["correction_quality_flag"] = applied, method, quality
    out["correction_provisional_flag"], out["correction_reference_weeks"], out["correction_reference_mean"] = prov, nref, rmean
    return out


# --------------------------------------------------------------------------------------------------------------
# Step 5: hierarchy aggregation with completeness
# --------------------------------------------------------------------------------------------------------------
def aggregate_hierarchy_with_completeness(grid: pd.DataFrame) -> dict:
    """Store x entity x week totals at all five levels. Expected children exclude pre-launch / not-ranged styles.
    A sum of available children is kept separate from a complete total; partial totals are flagged, never scaled."""
    hier = grid[HIERARCHY].drop_duplicates()
    defined = {col: hier.groupby(col).master_style_id.nunique() for _, col in LEVELS}
    leaf = grid[grid.expected_active_flag].copy()
    valid = leaf.target_available_flag.to_numpy()
    leaf["observed_units"] = np.where(valid, leaf.units_sold_original, np.nan)
    leaf["expected_child_count"], leaf["valid_child_count"] = 1, valid.astype(int)
    leaf["expected_style_count"], leaf["valid_style_count"] = 1, valid.astype(int)
    leaf["adjusted_style_count"] = leaf.adjusted_demand_units.notna().astype(int)
    leaf["confirmed_stockout_style_count"] = leaf.stockout_status.isin(CONFIRMED).astype(int)
    leaf["suspected_stockout_style_count"] = (leaf.stockout_status == "SUSPECTED_STOCKOUT").astype(int)
    leaf["correction_unavailable_style_count"] = (leaf.stockout_status.isin(CONFIRMED) & leaf.adjusted_demand_units.isna()).astype(int)
    leaf["complete_actual_flag"] = valid
    frames = {"master_style": leaf}
    prev = leaf
    cnt = ["expected_style_count", "valid_style_count", "adjusted_style_count", "confirmed_stockout_style_count",
           "suspected_stockout_style_count", "correction_unavailable_style_count"]
    for i, (name, col) in enumerate(LEVELS):
        if i > 0:
            a = prev.groupby(["store_id", col, "week_start_date"], as_index=False).agg(
                expected_child_count=(LEVELS[i - 1][1], "size"), valid_child_count=("complete_actual_flag", "sum"),
                observed_units=("observed_units", "sum"), adjusted_demand_units=("adjusted_demand_units", "sum"),
                **{c: (c, "sum") for c in cnt})
            anc = hier[[col] + HIERARCHY[:HIERARCHY.index(col)]].drop_duplicates()
            a = a.merge(anc, on=col, how="left")
            a["observed_units"] = a.observed_units.where(a.valid_style_count > 0)
            a["adjusted_demand_units"] = a.adjusted_demand_units.where(a.adjusted_style_count > 0)
            a["complete_actual_flag"] = a.valid_child_count == a.expected_child_count
            frames[name], prev = a, a
        f = frames[name]
        f["defined_style_count"] = f[col].map(defined[col]).astype(int)
        f["completeness_pct"] = (100 * f.valid_style_count / f.expected_style_count).round(2)
        f["partial_total_flag"] = ~f.complete_actual_flag
        f["adjusted_complete_flag"] = f.adjusted_style_count == f.expected_style_count
        f["styles_not_yet_active_flag"] = f.expected_style_count < f.defined_style_count
        frames[name] = f.sort_values(["store_id", col, "week_start_date"], kind="mergesort").reset_index(drop=True)
    return frames


# --------------------------------------------------------------------------------------------------------------
# Step 8 (before 6/7: the registry joins share availability): historical shares at a forecast origin
# --------------------------------------------------------------------------------------------------------------
def calculate_historical_shares(grid: pd.DataFrame, origin: pd.Timestamp, cfg: PrepConfig) -> pd.DataFrame:
    """Style share of store x subclass units over the latest N weeks ending AT the origin. No later data is read."""
    origin = pd.Timestamp(origin)
    w0 = origin - pd.Timedelta(weeks=cfg.share_window_weeks - 1)
    win = grid[(grid.week_start_date >= w0) & (grid.week_start_date <= origin)]
    u = win[cfg.share_units_column].where(win.target_available_flag)
    a = win.assign(_u=u).groupby(["store_id", "subclass_id", "master_style_id"], as_index=False).agg(
        historical_units=("_u", "sum"), valid_history_weeks=("target_available_flag", "sum"),
        expected_weeks_in_window=("expected_active_flag", "sum"), launch_date=("launch_date", "first"))
    a["subclass_historical_units"] = a.groupby(["store_id", "subclass_id"]).historical_units.transform("sum")
    ok = (a.subclass_historical_units > 0) & (a.valid_history_weeks > 0)
    a["historical_share"] = np.where(ok, a.historical_units / a.subclass_historical_units.where(a.subclass_historical_units > 0), np.nan)
    a["share_available_flag"] = ok
    a["share_quality_flag"] = np.select(
        [a.launch_date > origin, a.valid_history_weeks == 0, a.subclass_historical_units <= 0,
         a.valid_history_weeks < cfg.share_short_history_weeks, a.expected_weeks_in_window > a.valid_history_weeks,
         a.valid_history_weeks < cfg.share_window_weeks, a.historical_units == 0],
        ["NOT_LAUNCHED_AT_ORIGIN", "NO_HISTORY", "ZERO_DENOMINATOR", "SHORT_HISTORY", "MISSING_DATA_AFFECTED",
         "PARTIAL_WINDOW", "ZERO_UNITS_IN_WINDOW"], default="OK")
    a["fallback_required_flag"] = ~a.share_available_flag
    a.insert(0, "window_end", origin)
    a.insert(0, "window_start", w0)
    a.insert(0, "forecast_origin", origin)
    return a.drop(columns="launch_date").sort_values(["store_id", "subclass_id", "master_style_id"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------------
# Step 6-7: lifecycle classification and forecastability registry
# --------------------------------------------------------------------------------------------------------------
def classify_product_lifecycle(launch_date: pd.Series, origin: pd.Timestamp, hist: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    """Product age (from launch) is kept separate from history coverage (valid observed weeks)."""
    age = np.floor((pd.Timestamp(origin) - launch_date).dt.days / 7)
    out = pd.DataFrame(index=hist.index)
    out["product_age_weeks"] = age
    out["age_category"] = np.select(
        [age.isna(), age < 0, age < cfg.new_age_weeks, age < cfg.established_age_weeks],
        ["UNKNOWN", "NOT_YET_LAUNCHED", "NEW", "RECENTLY_ESTABLISHED"], default="ESTABLISHED")
    out["history_class"] = np.select(
        [hist.valid_history_weeks == 0, hist.missing_weeks > 0, hist.valid_history_weeks < cfg.min_valid_history_weeks],
        ["NO_HISTORY_AT_ORIGIN", "MISSING_HISTORY_AFFECTED", "SHORT_HISTORY"], default="SUFFICIENT_HISTORY")
    return out


def evaluate_forecastability(grid: pd.DataFrame, origin: pd.Timestamp, shares_o: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    """One row per Store x Style at an origin, using ONLY weeks <= origin."""
    origin = pd.Timestamp(origin)
    o = grid[grid.week_start_date <= origin]
    miss = o.expected_active_flag & ~o.target_available_flag
    run_grp = (~miss).groupby(o.series_id).cumsum()
    longest = miss.groupby([o.series_id, run_grp]).sum().groupby(level=0).max()
    units_valid = o.units_sold_original.where(o.target_available_flag)
    nz = units_valid.where(units_valid > 0)
    t = o.assign(_miss=miss, _zero=o.observation_status == "OBSERVED_ZERO", _nz=nz, _nz2=nz ** 2, _v=units_valid, _v2=units_valid ** 2)
    h = t.groupby("series_id").agg(
        store_id=("store_id", "first"), master_style_id=("master_style_id", "first"), subclass_id=("subclass_id", "first"),
        launch_date=("launch_date", "first"), expected_weeks=("expected_active_flag", "sum"), valid_history_weeks=("target_available_flag", "sum"),
        missing_weeks=("_miss", "sum"), genuine_zero_weeks=("_zero", "sum"), n_nz=("_nz", "count"), s_nz=("_nz", "sum"), s2_nz=("_nz2", "sum"),
        s_v=("_v", "sum"), s2_v=("_v2", "sum"))
    h["longest_missing_gap"] = longest.reindex(h.index).fillna(0).astype(int)
    h["missing_pct"] = (100 * h.missing_weeks / h.expected_weeks.where(h.expected_weeks > 0)).round(2)
    h["genuine_zero_share"] = (h.genuine_zero_weeks / h.valid_history_weeks.where(h.valid_history_weeks > 0)).round(4)
    h["adi"] = h.valid_history_weeks / h.n_nz.where(h.n_nz > 0)
    m_nz = h.s_nz / h.n_nz.where(h.n_nz > 0)
    h["cv2"] = (((h.s2_nz / h.n_nz.where(h.n_nz > 0)) - m_nz ** 2).clip(lower=0) / m_nz ** 2).where(h.n_nz > 1)
    m_v = h.s_v / h.valid_history_weeks.where(h.valid_history_weeks > 0)
    h["demand_cv"] = (np.sqrt(((h.s2_v / h.valid_history_weeks.where(h.valid_history_weeks > 0)) - m_v ** 2).clip(lower=0)) / m_v.where(m_v > 0)).round(3)
    h["demand_class"] = np.select(
        [h.valid_history_weeks < cfg.min_weeks_for_demand_class, h.cv2.isna(),
         (h.adi < cfg.adi_cutoff) & (h.cv2 < cfg.cv2_cutoff), h.adi < cfg.adi_cutoff, h.cv2 < cfg.cv2_cutoff],
        ["INSUFFICIENT_DATA", "INSUFFICIENT_DATA", "smooth", "erratic", "intermittent"], default="lumpy")
    h = h.join(classify_product_lifecycle(h.launch_date, origin, h, cfg))
    h["min_training_feasible"] = h.valid_history_weeks >= cfg.min_valid_history_weeks
    fails = pd.DataFrame({
        "NOT_LAUNCHED_AT_ORIGIN": h.age_category == "NOT_YET_LAUNCHED",
        "VALID_HISTORY_BELOW_MIN": (h.valid_history_weeks < cfg.min_valid_history_weeks) & (h.age_category != "NOT_YET_LAUNCHED"),
        "MISSING_PCT_ABOVE_MAX": h.missing_pct > cfg.max_missing_pct,
        "GENUINE_ZERO_SHARE_ABOVE_MAX": h.genuine_zero_share > cfg.max_genuine_zero_share,
        "DEMAND_CLASS_NOT_ALLOWED": ~h.demand_class.isin(cfg.allowed_demand_classes) & (h.age_category != "NOT_YET_LAUNCHED")})
    if cfg.max_longest_missing_gap_weeks is not None:
        fails["LONGEST_MISSING_GAP_ABOVE_MAX"] = h.longest_missing_gap > cfg.max_longest_missing_gap_weeks
    h["failure_reasons"] = fails.apply(lambda r: ";".join(r.index[r.to_numpy(bool)]), axis=1)
    h["eligibility_status"] = np.where(h.failure_reasons == "", "ELIGIBLE", "NOT_ELIGIBLE")
    sh = shares_o[["store_id", "master_style_id", "share_available_flag"]]
    h = h.reset_index().merge(sh, on=["store_id", "master_style_id"], how="left")
    sel = cfg.direct_subclasses
    h["subclass_selected_for_direct"] = h.subclass_id.isin(sel) if sel is not None else pd.NA
    elig = (h.eligibility_status == "ELIGIBLE").to_numpy()
    in_sel = h.subclass_id.isin(sel).to_numpy() if sel is not None else np.zeros(len(h), bool)
    h["method_assignment"] = np.select(
        [h.age_category == "NOT_YET_LAUNCHED", elig & (sel is None), elig & in_sel, h.share_available_flag.fillna(False).to_numpy(bool)],
        ["OUT_OF_SCOPE", "UNCONFIRMED", "DIRECT_STYLE", "SHARE_ALLOCATION"], default="FALLBACK_REQUIRED")
    h.insert(0, "forecast_origin", origin)
    cols = ["forecast_origin", "series_id", "store_id", "master_style_id", "subclass_id", "product_age_weeks", "age_category",
            "history_class", "expected_weeks", "valid_history_weeks", "missing_pct", "longest_missing_gap", "genuine_zero_share",
            "demand_class", "adi", "cv2", "demand_cv", "min_training_feasible", "eligibility_status", "failure_reasons",
            "subclass_selected_for_direct", "share_available_flag", "method_assignment"]
    return h[cols].sort_values("series_id").reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------------
# Step 9: forecast-origin manifest
# --------------------------------------------------------------------------------------------------------------
def resolve_origins(weeks: pd.DatetimeIndex, cfg: PrepConfig) -> list:
    """Monthly backtest origins (last Monday of a month) that have enough history AND a full target season inside
    the data, plus the final origin. No validation period is fabricated."""
    first, last = weeks.min(), weeks.max()
    horizon = pd.Timedelta(weeks=cfg.lead_time_weeks + cfg.target_weeks)
    earliest = first + pd.Timedelta(weeks=cfg.min_origin_history_weeks - 1)
    if cfg.origins is not None:
        origins = sorted(pd.Timestamp(o) for o in cfg.origins)
        bad = [o for o in origins if o not in weeks or o < earliest]
        if bad:
            raise ValueError(f"origins without valid history / not on the weekly calendar: {bad}")
    else:
        wk = pd.Series(weeks, index=weeks)
        origins = [d for d in wk.groupby([weeks.year, weeks.month]).max() if earliest <= d <= last - horizon]
    if cfg.include_final_origin and last not in origins:
        origins.append(last)
    return sorted(origins)


def build_forecast_origin_manifest(grid, origins, registry, readiness, cfg) -> pd.DataFrame:
    last = grid.week_start_date.max()
    first = grid.week_start_date.min()
    feat = "; ".join(f"{r['item']}={r['status']}" for r in readiness)
    rows = []
    for o in origins:
        t0 = o + pd.Timedelta(weeks=cfg.lead_time_weeks + 1)
        t1 = t0 + pd.Timedelta(weeks=cfg.target_weeks - 1)
        in_data = bool(t1 <= last)
        reg = registry[registry.forecast_origin == o]
        if in_data:
            tw = grid[(grid.week_start_date >= t0) & (grid.week_start_date <= t1)]
            complete = int((tw.groupby("series_id").target_available_flag.sum() == cfg.target_weeks).sum())
        else:
            complete = np.nan
        typ = "FINAL_FORECAST_ORIGIN" if o == last else ("POC_VALIDATION_ALIGNED" if t1 == last else "ROLLING_BACKTEST")
        rows.append(dict(
            forecast_origin=o, origin_type=typ, training_start=first, training_end=o, training_weeks=int(((grid.week_start_date <= o) & (grid.week_start_date >= first)).sum() / grid.series_id.nunique()),
            lead_time_weeks=cfg.lead_time_weeks, gap_start=o + pd.Timedelta(weeks=1), gap_end=o + pd.Timedelta(weeks=cfg.lead_time_weeks),
            target_start=t0, target_end=t1, target_weeks=cfg.target_weeks, horizon_min=cfg.lead_time_weeks + 1, horizon_max=cfg.lead_time_weeks + cfg.target_weeks,
            target_in_data=in_data, available_series=int((reg.valid_history_weeks > 0).sum()), eligible_series=int((reg.eligibility_status == "ELIGIBLE").sum()),
            complete_target_series=complete, feature_source_availability=feat))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------------------------
# Step 10: input readiness (live evidence where the data allows)
# --------------------------------------------------------------------------------------------------------------
def build_input_readiness(df: pd.DataFrame) -> list:
    S = "INPUT_READINESS"
    nn = df[df.units_sold.notna()]
    corr = float(np.corrcoef(nn.units_sold, nn.planned_sales_units)[0, 1]) if "planned_sales_units" in df else np.nan
    attrs = [c for c in df.columns if any(k in c.lower() for k in ("colour", "color", "fabric", "material")) or c.lower() in ("size", "style_size")]
    lc = int((df.groupby("master_style_id").lifecycle_status.nunique() > 1).sum()) if "lifecycle_status" in df else 0
    L = "LEAKAGE-SENSITIVE"
    return [
        _row(S, "R01", "Historical sales", "AVAILABLE", f"{df.week_start_date.nunique()} weeks", "", "units_sold; nulls are documented, not filled"),
        _row(S, "R02", "Product hierarchy", "AVAILABLE", "5 levels", "", "division -> department -> class -> subclass -> master style"),
        _row(S, "R03", "Store attributes", "AVAILABLE", f"{df.store_id.nunique()} stores", "", "city, state, region, store_type, store_size_sqft, store_open_date"),
        _row(S, "R04", "Product attributes (colour / size / fabric)", "MISSING", f"matching columns: {attrs}", "", "only names, launch_date, lifecycle_status and price exist; none fabricated"),
        _row(S, "R05", "Lifecycle: launch_date", "AVAILABLE", "", "", "product age at an origin is DERIVABLE from it; launch dates of products not yet launched at the origin may be unknown then", L),
        _row(S, "R06", "Lifecycle: lifecycle_status", "ORIGIN_AVAILABILITY_UNCONFIRMED", f"changes over time for {lc} styles", "", "may have been derived from full history; do not use until the as-of definition is confirmed", L),
        _row(S, "R07", "Inventory (opening / received / closing)", "AVAILABLE", "", "", "history only; target-period inventory is not knowable at the origin", L),
        _row(S, "R08", "Stockouts (flag / days / availability)", "AVAILABLE", "", "", "history only; used for correction of past weeks, never for target weeks", L),
        _row(S, "R09", "Promotions", "ORIGIN_AVAILABILITY_UNCONFIRMED", "", "", "history present; a 12-month-ahead promotion calendar is not confirmed", L),
        _row(S, "R10", "Markdowns / discounts", "ORIGIN_AVAILABILITY_UNCONFIRMED", "", "", "history present; future markdown plan not confirmed; realised price and discount are outcomes", L),
        _row(S, "R11", "Sales plan (planned_sales_units / revenue)", "ORIGIN_AVAILABILITY_UNCONFIRMED", f"corr with actual units = {corr:.3f}", "", "tracks actuals too closely to be assumed independent; confirm what was known at the origin", L),
        _row(S, "R12", "Calendar", "DERIVABLE", "", "", "week, month, quarter, season, holiday weeks derive from dates; event names for future weeks are unconfirmed"),
        _row(S, "R13", "Eligibility windows (start)", "DERIVABLE", "", "", "eligibility_start_date = max(launch_date, store_open_date)"),
        _row(S, "R14", "Explicit eligibility (flag / end date)", "MISSING", f"flag values={sorted(df.product_eligible_flag.dropna().unique().tolist())}; end-date non-null={int(df.eligibility_end_date.notna().sum())}", "", "no information in either field; eligibility must come from history and client rules")]


# --------------------------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------------------------
def prepare_core(df: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    g = build_weekly_observation_status(df, cfg)
    g = prepare_sales_targets(g)
    g = classify_stockouts(g, cfg)
    return estimate_lost_sales(g, cfg)


def build_origin_tables(grid, origins, cfg):
    shares = pd.concat([calculate_historical_shares(grid, o, cfg) for o in origins], ignore_index=True)
    registry = pd.concat([evaluate_forecastability(grid, o, shares[shares.forecast_origin == o], cfg) for o in origins], ignore_index=True)
    return shares, registry


def _perturb_future(df, origin):
    d = df.copy()
    m = d.week_start_date > origin
    d.loc[m, "units_sold"] = d.loc[m, "units_sold"] * 3 + 11
    d.loc[m, "stockout_flag"] = 1 - d.loc[m, "stockout_flag"]
    d.loc[m, "closing_inventory"] = 0
    return d


def replay_leakage_check(df, grid, registry, shares, origin, cfg) -> dict:
    """Rewrite every source value AFTER the origin and rebuild: origin-dated outputs must not move."""
    g2 = prepare_core(_perturb_future(df, origin), cfg)
    s2 = calculate_historical_shares(g2, origin, cfg)
    r2 = evaluate_forecastability(g2, origin, s2, cfg)
    r1 = registry[registry.forecast_origin == origin].reset_index(drop=True)
    s1 = shares[shares.forecast_origin == origin].reset_index(drop=True)
    cols = ["adjusted_demand_units", "estimated_lost_sales", "correction_quality_flag", "stockout_status"]
    a, b = grid[grid.week_start_date <= origin][cols], g2[g2.week_start_date <= origin][cols]
    out = {}
    for k, x, y in (("registry", r1, r2), ("shares", s1, s2), ("corrections", a.reset_index(drop=True), b.reset_index(drop=True))):
        try:
            pd.testing.assert_frame_equal(x, y, check_dtype=False)
            out[k] = True
        except AssertionError:
            out[k] = False
    return out


def run_data_quality_checks(df, validation_rows, grid, levels, shares, registry, manifest, readiness, cfg, hash_before, hash_after) -> pd.DataFrame:
    R = list(validation_rows)
    last_week = grid.week_start_date.max()
    cnt = grid.observation_status.value_counts()
    ss = grid.stockout_status.value_counts()
    sub = levels["subclass"]
    # ---- EDA reconciliation (recomputed values vs EDA checkpoints; differences are reported, never forced)
    E, rec = "EDA_RECONCILIATION", {}
    rec.update(rows=len(df), columns=df.shape[1], weeks=df.week_start_date.nunique(), stores=df.store_id.nunique(),
               divisions=df.division_id.nunique(), departments=df.department_id.nunique(), classes=df.class_id.nunique(),
               subclasses=df.subclass_id.nunique(), master_styles=df.master_style_id.nunique(), series=df.series_id.nunique(),
               panel_rows=len(grid), coverage_pct=round(100 * grid.source_row_present.mean(), 1))
    rec.update({k: int(cnt.get(k, 0)) for k in ("OBSERVED_POSITIVE", "OBSERVED_ZERO", "STOCKOUT_ZERO", "NULL_SALES", "PRE_LAUNCH", "UNEXPLAINED_ABSENCE")})
    rec.update(partial_stockouts=int(ss.get("CONFIRMED_PARTIAL_STOCKOUT", 0)), suspected_stockouts=int(ss.get("SUSPECTED_STOCKOUT", 0)),
               partial_subclass_totals=int((sub.valid_style_count < sub.defined_style_count).sum()))
    for k, ref in EDA_CHECKPOINTS.items():
        R.append(_row(E, f"E:{k}", k, "PASS" if rec[k] == ref else "WARNING", rec[k], ref, "matches EDA" if rec[k] == ref else "DIFFERS from EDA - investigate"))
    pre_only = int(((sub.valid_style_count < sub.defined_style_count) & ~sub.partial_total_flag).sum())
    R.append(_row(E, "E:partial_explained", "Partial subclass totals: defined-children view vs expected-children view", "PASS",
                  f"{int(sub.partial_total_flag.sum())} partial vs expected children; {pre_only} complete vs expected but missing a not-yet-launched style",
                  rec["partial_subclass_totals"], "3,921 = cells with a missing/null child vs the 3 defined; of these, cells whose only missing child is pre-launch are complete against the EXPECTED set but still change composition"))
    if cfg.existing_subclass_file.exists():
        ex = pd.read_csv(cfg.existing_subclass_file, parse_dates=["week_start_date"])
        m = ex.merge(sub[["store_id", "subclass_id", "week_start_date", "observed_units"]], on=["store_id", "subclass_id", "week_start_date"], how="outer", indicator=True)
        both = m[m._merge == "both"]
        bad = int(((both.units_sold - both.observed_units).abs() > 1e-9).sum() + (both.units_sold.isna() != both.observed_units.isna()).sum())
        R.append(_row(E, "E:existing_subclass", "Existing processed subclass_sales.csv vs recomputed observed units (read-only)", "PASS" if bad == 0 and (m._merge == "both").all() else "WARNING",
                      f"{len(ex)} rows, {bad} unit mismatches", "", "existing file sums available children with no completeness fields; those partial sums are now flagged in prepared_subclass_weekly"))
    # demand-class reconciliation at the final origin (EDA: 225 smooth / 10 erratic / 5 intermittent / 0 lumpy)
    fin = registry[registry.forecast_origin == last_week].dropna(subset=["adi", "cv2"])
    cls = np.select([(fin.adi < cfg.adi_cutoff) & (fin.cv2 < cfg.cv2_cutoff), fin.adi < cfg.adi_cutoff, fin.cv2 < cfg.cv2_cutoff], ["smooth", "erratic", "intermittent"], "lumpy")
    got = pd.Series(cls).value_counts().to_dict()
    R.append(_row(E, "E:demand_classes", "Demand classes at final origin (cut-offs only, no min-weeks rule)", "PASS" if got == {"smooth": 225, "erratic": 10, "intermittent": 5} else "WARNING", str(got), "{'smooth': 225, 'erratic': 10, 'intermittent': 5}"))
    # ---- unexplained gaps / nulls per style
    G = "UNEXPLAINED_GAPS"
    ua = grid[grid.observation_status == "UNEXPLAINED_ABSENCE"]
    for sty, x in ua.groupby("master_style_id"):
        first_rec = grid[(grid.master_style_id == sty) & grid.source_row_present].week_start_date.min()
        R.append(_row(G, f"G:{sty}", sty, "CLIENT_DECISION_REQUIRED", f"{len(x)} absent rows; {x.series_id.nunique()} stores; max run {int(x.missing_run_weeks.max())} weeks",
                      "", f"launch {x.launch_date.iloc[0].date()}; first record {first_rec.date()}; cause unconfirmed - not treated as zero, stockout or rollout"))
    # ---- quality gates
    Q = "QUALITY_GATE"
    chk = {r["check_id"]: r["status"] for r in validation_rows}
    dups = int(grid.duplicated(["series_id", "week_start_date"]).sum()) + sum(int(f.duplicated(["store_id", dict(LEVELS)[n], "week_start_date"]).sum()) for n, f in levels.items())
    R.append(_row(Q, "G01", "Original source remains unchanged", "PASS" if hash_before == hash_after else "BLOCKED", hash_after[:12], hash_before[:12], "sha256 before vs after"))
    R.append(_row(Q, "G02", "No duplicate business keys (source, panel, all hierarchy levels)", "PASS" if chk.get("V04") == "PASS" and dups == 0 else "BLOCKED", dups, 0))
    R.append(_row(Q, "G03", "Valid weekly dates", chk.get("V03", "BLOCKED"), "", "", "Mondays, 7-day spacing"))
    R.append(_row(Q, "G04", "Valid hierarchy mappings", chk.get("V06", "BLOCKED")))
    unclassified = int((~grid.observation_status.isin(ALL_STATUSES)).sum())
    R.append(_row(Q, "G05", "All panel cells classified", "PASS" if unclassified == 0 else "BLOCKED", unclassified, 0, f"{len(grid)} cells; NOT_RANGED={int(cnt.get('NOT_RANGED', 0))} (no explicit evidence in source)"))
    s = df.set_index(["series_id", "week_start_date"]).units_sold
    gi = grid[grid.source_row_present].set_index(["series_id", "week_start_date"]).units_sold_original
    same = bool(((s.reindex(gi.index) == gi) | (s.reindex(gi.index).isna() & gi.isna())).all())
    R.append(_row(Q, "G06", "Original sales preserved (units_sold_original == source)", "PASS" if same else "BLOCKED", len(gi)))
    c = grid[grid.correction_applied_flag]
    trace = bool(c.correction_method.str.startswith("PRIOR_INSTOCK").all() and (c.correction_reference_weeks >= cfg.min_reference_weeks).all()
                 and np.allclose(c.adjusted_demand_units, c.units_sold_original + c.estimated_lost_sales) and c.correction_provisional_flag.all())
    conf = grid[grid.stockout_status.isin(CONFIRMED)]
    R.append(_row(Q, "G07", "Stockout corrections traceable (method, references, provisional flag)", "PASS" if trace else "BLOCKED", f"{len(c)} applied",
                  "", f"confirmed stockouts={len(conf)}; corrected={int(conf.correction_applied_flag.sum())}; estimate=0 (in-stock-level sales)={int(((conf.estimated_lost_sales == 0)).sum())}; "
                      f"unavailable (insufficient comparable history)={int((conf.correction_quality_flag == 'INSUFFICIENT_COMPARABLE_HISTORY').sum())}; suspected left uncorrected={int(ss.get('SUSPECTED_STOCKOUT', 0))}"))
    flagged_ok = all(bool((f.partial_total_flag == (f.valid_child_count < f.expected_child_count)).all()) for f in levels.values())
    arith = all(np.isclose(f.observed_units.sum(), levels["master_style"].observed_units.sum()) for f in levels.values())
    raw = df[df.units_sold.notna()].groupby(["store_id", "subclass_id", "week_start_date"]).units_sold.sum()
    mine = sub.set_index(["store_id", "subclass_id", "week_start_date"]).observed_units.dropna()
    arith &= bool(np.allclose(raw.sort_index().to_numpy(), mine.sort_index().to_numpy()) and len(raw) == len(mine))
    R.append(_row(Q, "G08", "Partial totals identified and aggregation arithmetic holds", "PASS" if flagged_ok and arith else "BLOCKED",
                  "; ".join(f"{n}: {int(f.partial_total_flag.sum())}/{len(f)} partial" for n, f in levels.items())))
    ref_o = [o for o in manifest.forecast_origin if manifest.set_index("forecast_origin").loc[o, "origin_type"] == "POC_VALIDATION_ALIGNED"]
    origin = ref_o[0] if ref_o else manifest.forecast_origin.iloc[0]
    rp = replay_leakage_check(df, grid, registry, shares, origin, cfg)
    R.append(_row(Q, "G09", "Eligibility computed only from data available at the origin", "PASS" if rp["registry"] else "BLOCKED", str(origin.date()), "", "all source values after the origin were rewritten; registry unchanged"))
    R.append(_row(Q, "G10", "Historical shares computed only from data available at the origin", "PASS" if rp["shares"] else "BLOCKED", str(origin.date()), "", "same perturbation replay; shares unchanged"))
    R.append(_row(Q, "G11", "No future-data leakage (corrections use weeks < t only)", "PASS" if rp["corrections"] and rp["registry"] and rp["shares"] else "BLOCKED", "", "", "corrections for weeks <= origin unchanged by post-origin rewrites"))
    neg = int((grid.adjusted_demand_units < 0).sum() + (grid.estimated_lost_sales < 0).sum())
    R.append(_row(Q, "G12", "No negative adjusted demand or lost sales", "PASS" if neg == 0 else "BLOCKED", neg, 0))
    sa = shares[shares.share_available_flag]
    sums = sa.groupby(["forecast_origin", "store_id", "subclass_id"]).historical_share.sum()
    badshare = int((sa.historical_share < 0).sum() + (sa.subclass_historical_units <= 0).sum() + ((sums - 1).abs() > 1e-9).sum())
    dbl = int(shares.duplicated(["forecast_origin", "store_id", "subclass_id", "master_style_id"]).sum() + registry.duplicated(["forecast_origin", "series_id"]).sum())
    R.append(_row(Q, "G13", "Valid share denominators; shares sum to 1; no double counting", "PASS" if badshare + dbl == 0 else "BLOCKED", badshare + dbl, 0,
                  f"share rows={len(shares)}; unavailable (fallback required)={int(shares.fallback_required_flag.sum())}"))
    R.append(_row(Q, "G14", "Training-target availability explicit", "PASS" if grid.target_available_flag.notna().all() else "BLOCKED",
                  f"{int(grid.target_available_flag.sum())} usable of {int(grid.expected_active_flag.sum())} expected cells", "", f"unusable expected cells: null={int(cnt.get('NULL_SALES', 0))}, unexplained absence={int(cnt.get('UNEXPLAINED_ABSENCE', 0))}"))
    # ---- unresolved items -> CLIENT_DECISION_REQUIRED / WARNING
    U = "UNRESOLVED"
    inc = [("U01", "Unexplained absent history (4 styles)", "CLIENT_DECISION_REQUIRED", int(cnt.get("UNEXPLAINED_ABSENCE", 0)), "excluded from targets; cause needed from client"),
           ("U02", "Null units_sold rows", "CLIENT_DECISION_REQUIRED", int(cnt.get("NULL_SALES", 0)), "recover / impute / exclude decision; preserved as null"),
           ("U03", "Suspected unflagged sell-outs", "CLIENT_DECISION_REQUIRED", int(ss.get("SUSPECTED_STOCKOUT", 0)), "kept separate and uncorrected until the stockout definition is confirmed"),
           ("U04", "Lost-sales correction rule", "CLIENT_DECISION_REQUIRED", "", "POC rule is provisional; lost-sales policy not client-approved"),
           ("U05", "Eligibility thresholds and lifecycle cut-offs", "CLIENT_DECISION_REQUIRED", "", "provisional config defaults; the ~10% direct subclasses / styles are a client decision"),
           ("U06", "Direct-model subclass selection", "CLIENT_DECISION_REQUIRED", "not configured" if cfg.direct_subclasses is None else str(cfg.direct_subclasses), "eligible styles are reported as UNCONFIRMED until set"),
           ("U07", "Inputs with unconfirmed availability at origin", "CLIENT_DECISION_REQUIRED", sum(1 for r in readiness if r["status"] == "ORIGIN_AVAILABILITY_UNCONFIRMED"), "promotions, markdowns, sales plan, lifecycle_status"),
           ("U08", "Product attributes missing", "WARNING", "", "colour / size / fabric absent; not fabricated"),
           ("U09", "Contradictory stockout rows (7 stockout days with sales)", "WARNING", int(((grid.stockout_days == 7) & (grid.units_sold_original > 0)).sum()), "classified partial; flagged for source review"),
           ("U10", "History is 156 weeks (35.6 months)", "WARNING", "", "backtest origins have <= 91 training weeks; only one full validation season exists")]
    for cid, item, status, val, note in inc:
        R.append(_row(U, cid, item, status, val, "", note))
    R.append(_row(Q, "G15", "Unresolved cases documented", "CLIENT_DECISION_REQUIRED", sum(1 for x in inc if x[2] == "CLIENT_DECISION_REQUIRED"), "", "see UNRESOLVED section; dataset is NOT reported as production-ready"))
    R.extend(readiness)
    return pd.DataFrame(R)


def write_quality_report(dq: pd.DataFrame, path: Path) -> None:
    L = ["# Data preparation quality report", "", "Status: preparation pipeline run on the existing POC dataset. NOT production-ready; thresholds are provisional.", ""]
    L += ["## Status counts", ""] + [f"- {sec}: " + ", ".join(f"{k}={v}" for k, v in x.status.value_counts().items()) for sec, x in dq.groupby("section", sort=False)] + [""]
    for sec, title in (("QUALITY_GATE", "Quality gates"), ("UNRESOLVED", "Unresolved items"), ("UNEXPLAINED_GAPS", "Unexplained gaps")):
        L += [f"## {title}", ""] + [f"- **{r.status}** {r.check_id} {r['item']} - {r.observed_value}" + (f" ({r.detail})" if r.detail else "") for _, r in dq[dq.section == sec].iterrows()] + [""]
    e = dq[dq.section == "EDA_RECONCILIATION"]
    L += ["## EDA reconciliation", "", f"{int((e.status == 'PASS').sum())} of {len(e)} checkpoints match.", ""]
    L += [f"- DIFFERS {r['item']}: recomputed {r.observed_value} vs EDA {r.reference_value}" for _, r in e[e.status != "PASS"].iterrows()]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------------------------------------------
# Sample data (actual records only) and the run entry point
# --------------------------------------------------------------------------------------------------------------
def write_sample(path: Path, grid, levels, registry, shares, origins) -> None:
    """Small workbook of REAL records illustrating each case. Nothing here is synthetic."""
    poc = [o for o in origins if o != grid.week_start_date.max()][-1] if len(origins) > 1 else origins[0]
    pick, notes = [], []

    def take(tag, series, w0, w1, note):
        x = grid[(grid.series_id == series) & (grid.week_start_date >= w0) & (grid.week_start_date <= w1)].copy()
        x.insert(0, "example", tag)
        pick.append(x); notes.append((tag, "weekly_observation_status / prepared_master_style_weekly", f"{series} {pd.Timestamp(w0).date()}..{pd.Timestamp(w1).date()}", note))

    W = lambda s: pd.Timestamp(s)
    take("complete_series", "ST01_MS001", W("2025-06-02"), W("2025-07-07"), "all weeks observed and in stock")
    nul = grid[(grid.series_id == "ST01_MS009") & (grid.observation_status == "NULL_SALES")].week_start_date.min()
    take("null_sales", "ST01_MS009", nul - pd.Timedelta(weeks=2), nul + pd.Timedelta(weeks=2), "units_sold null: kept null, target unavailable")
    take("pre_launch_absence", "ST01_MS021", W("2026-10-12"), W("2026-11-16"), "weeks before launch: PRE_LAUNCH, not missing sales")
    take("unexplained_gap", "ST01_MS009", W("2024-06-24"), W("2024-07-22"), "absent after launch (cause unknown) then first record 2024-07-08")
    ce = grid[grid.correction_applied_flag & (grid.correction_quality_flag == "HIGH")].iloc[0]
    take("stockout_correction", ce.series_id, ce.week_start_date - pd.Timedelta(weeks=6), ce.week_start_date, "confirmed stockout: original, estimate and adjusted shown; method and reference count recorded")
    bad = grid[grid.correction_quality_flag == "INSUFFICIENT_COMPARABLE_HISTORY"]
    if len(bad):
        b = bad.iloc[0]
        take("stockout_uncorrectable", b.series_id, b.week_start_date - pd.Timedelta(weeks=2), b.week_start_date, "confirmed stockout without enough comparable in-stock weeks: adjusted demand left unavailable")
    obs = pd.concat(pick, ignore_index=True)
    cols = ["example", "series_id", "week_start_date", "observation_status", "target_available_flag", "missing_reason", "treatment_status", "units_sold_original",
            "missing_data_flag", "data_status", "stockout_flag", "stockout_status", "estimated_lost_sales", "adjusted_demand_units", "correction_applied_flag",
            "correction_method", "correction_quality_flag", "correction_reference_weeks", "correction_reference_mean"]
    obs = obs[cols]
    s = levels["subclass"]
    p = s[(s.store_id == "ST01") & (s.subclass_id == "SC03") & (s.week_start_date >= W("2024-06-24")) & (s.week_start_date <= W("2024-07-22"))].copy()
    p.insert(0, "example", "incomplete_subclass_aggregation"); notes.append(("incomplete_subclass_aggregation", "prepared_subclass_weekly", "ST01 SC03 2024-06-24..2024-07-22", "MS009 absent until 2024-07-08: 2 of 3 expected styles, partial_total_flag"))
    r = registry[(registry.forecast_origin == poc) & (registry.series_id.isin(["ST01_MS001", "ST01_MS009", "ST01_MS018", "ST01_MS021", "ST01_MS042"]))]
    notes.append(("short_history_and_eligibility", "forecastability_registry", f"origin {poc.date()}: ST01 MS001/MS009/MS018/MS021/MS042", "complete, missing-history-affected, short-history and not-yet-launched products"))
    sh = shares[(shares.forecast_origin == poc) & (shares.store_id == "ST01") & (shares.subclass_id == "SC03")]
    notes.append(("historical_share", "historical_style_shares", f"origin {poc.date()}: ST01 SC03", "52-week share, with quality flags"))
    idx = pd.DataFrame(notes, columns=["example", "dataset", "key", "note"]).assign(record_type="ACTUAL_RECORD")
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, d in (("index", idx), ("observation_examples", obs), ("subclass_completeness", p), ("registry_examples", r), ("share_example", sh)):
            d.to_excel(xw, sheet_name=name, index=False)


def run_pipeline(cfg: PrepConfig | None = None) -> dict:
    cfg = cfg or PrepConfig()
    out = cfg.output_dir.resolve()
    if "processed" in out.parts:
        raise ValueError("output_dir must be outside Data/processed/")
    out.mkdir(parents=True, exist_ok=True)
    h0 = file_sha256(cfg.source_path)
    df, val = load_and_validate_data(cfg)
    if any(r["status"] == "BLOCKED" for r in val):
        raise RuntimeError("Source validation BLOCKED: " + "; ".join(r["check_id"] for r in val if r["status"] == "BLOCKED"))
    grid = prepare_core(df, cfg)
    levels = aggregate_hierarchy_with_completeness(grid)
    origins = resolve_origins(pd.DatetimeIndex(sorted(grid.week_start_date.unique())), cfg)
    shares, registry = build_origin_tables(grid, origins, cfg)
    readiness = build_input_readiness(df)
    manifest = build_forecast_origin_manifest(grid, origins, registry, readiness, cfg)
    dq = run_data_quality_checks(df, val, grid, levels, shares, registry, manifest, readiness, cfg, h0, file_sha256(cfg.source_path))
    status_cols = ["series_id", "store_id", "master_style_id", "subclass_id", "week_start_date", "source_row_present", "observation_status", "expected_active_flag",
                   "units_sold_original", "missing_data_flag", "data_status", "stockout_flag", "target_available_flag", "missing_reason", "treatment_status",
                   "missing_run_weeks", "launch_date", "eligibility_start_date", "store_open_date"]
    ms = levels["master_style"]
    ms_cols = ["series_id", "store_id"] + HIERARCHY[::-1] + ["week_start_date", "observation_status", "target_available_flag", "treatment_status", "units_sold_original",
              "stockout_flag", "stockout_days", "availability_pct", "opening_inventory", "received_inventory", "closing_inventory", "stockout_status",
              "estimated_lost_sales", "adjusted_demand_units", "correction_applied_flag", "correction_method", "correction_quality_flag",
              "correction_provisional_flag", "correction_reference_weeks", "correction_reference_mean", "expected_child_count", "valid_child_count",
              "observed_units", "completeness_pct", "complete_actual_flag", "partial_total_flag"]
    ms_cols = list(dict.fromkeys(ms_cols))
    files = {"weekly_observation_status": grid[status_cols], "prepared_master_style_weekly": ms[ms_cols], "forecastability_registry": registry,
             "historical_style_shares": shares, "forecast_origin_manifest": manifest, "data_quality_summary": dq}
    for name, col in LEVELS[1:]:
        f = levels[name]
        keep = ["store_id", col] + HIERARCHY[:HIERARCHY.index(col)][::-1] + ["week_start_date", "expected_child_count", "valid_child_count", "defined_style_count", "expected_style_count",
                "valid_style_count", "observed_units", "adjusted_demand_units", "adjusted_style_count", "completeness_pct", "complete_actual_flag", "partial_total_flag",
                "adjusted_complete_flag", "styles_not_yet_active_flag", "confirmed_stockout_style_count", "suspected_stockout_style_count", "correction_unavailable_style_count"]
        files[f"prepared_{name}_weekly"] = f[keep]
    for name, f in files.items():
        f.to_csv(out / f"{name}.csv", index=False)
    write_quality_report(dq, out / "quality_report.md")
    write_sample(out / "sample_data.xlsx", grid, levels, registry, shares, origins)
    return dict(files=files, grid=grid, levels=levels, origins=origins, dq=dq, out=out)


if __name__ == "__main__":
    res = run_pipeline()
    print("Outputs ->", res["out"])
    for n, f in res["files"].items():
        print(f"  {n:34s} {len(f):>7,d} rows x {f.shape[1]} cols")
    print("Origins:", [str(o.date()) for o in res["origins"]])
    print(res["dq"].groupby(["section", "status"]).size().unstack(fill_value=0).to_string())
