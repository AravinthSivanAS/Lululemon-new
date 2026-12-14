"""Leakage-safe Phase-1 feature engineering (V3 eight-feature set) for class, subclass and
master-style levels.  Reads only ``Data/prepared``; writes only ``Data/features_experimental``.

Definitions (inferred from the V3 artifacts, because the repo contains no V3 feature code;
verified by ``v3_parity``):
  * windows are trailing and include the feature cutoff week; 4/13/52 weeks
  * min valid observations: 4 -> 1, 13 -> 1, 52 -> 13 (std is pandas sample std, ddof=1)
  * calendar features come from the TARGET week (ISO week, month, quarter)
  * horizon = whole weeks between feature cutoff and target week

Row semantics
  * PREDICT: feature cutoff == forecast origin, horizons 53..65.  ``target_units`` is filled only
    when the target week exists in the data and is for later evaluation; it is never a feature.
  * TRAIN: cutoff t, horizon 1..65, target week t+h.  Only targets that are available and complete
    are kept.  ``forecast_origin`` is the earliest manifest origin >= target week, i.e. the first
    origin at which the example may be used; use rows with forecast_origin <= O for origin O.
Nothing here trains, forecasts, allocates or reconciles.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

LEVELS = {
    "class": dict(file="prepared_class_weekly.csv", store="store_id", product="class_id",
                  parents=["department_id", "division_id"]),
    "subclass": dict(file="prepared_subclass_weekly.csv", store="store_id", product="subclass_id",
                     parents=["class_id", "department_id", "division_id"]),
    "master_style": dict(file="prepared_master_style_weekly.csv", store="store_id", product="master_style_id",
                         parents=["subclass_id", "class_id", "department_id", "division_id"]),
}
FEATURES = ["rolling_mean_4", "rolling_mean_13", "rolling_mean_52", "rolling_std_13",
            "target_week_of_year", "target_month", "target_quarter"]
ROLL = ["rolling_mean_4", "rolling_mean_13", "rolling_mean_52", "rolling_std_13"]


@dataclass(frozen=True)
class FeatureConfig:
    prepared_dir: Path = ROOT / "Data" / "prepared"
    output_dir: Path = ROOT / "Data" / "features_experimental"
    min_periods_4: int = 1
    min_periods_13: int = 1
    min_periods_52: int = 13          # V3: at least 13 valid weeks inside the 52-week window
    std_ddof: int = 1
    train_horizon_min: int = 1
    train_horizon_max: int = 65
    predict_horizon_min: int = 53
    predict_horizon_max: int = 65
    # 'complete_only': partial aggregate totals are NOT valid rolling inputs.
    # 'v3_legacy': aggregates use observed_units even when partial (used only to test V3 parity).
    rolling_input_policy: str = "complete_only"
    direct_subclasses: tuple | None = None   # client selection; None -> PENDING_CLIENT_SELECTION
    scope_all_series: bool = False           # parity checks only: ignore eligibility scope


# ----------------------------------------------------------------------------- loading
def load_frames(cfg: FeatureConfig) -> dict:
    d = Path(cfg.prepared_dir)
    frames = {lvl: pd.read_csv(d / s["file"], parse_dates=["week_start_date"]) for lvl, s in LEVELS.items()}
    frames["registry"] = pd.read_csv(d / "forecastability_registry.csv", parse_dates=["forecast_origin"])
    frames["manifest"] = pd.read_csv(d / "forecast_origin_manifest.csv", parse_dates=["forecast_origin"])
    return frames


def build_matrices(df: pd.DataFrame, level: str, cfg: FeatureConfig, weeks: pd.DatetimeIndex, series: list | None = None):
    """Week x series arrays for one level.  Absent rows stay NaN / not-ok; nothing is zero-filled."""
    spec = LEVELS[level]
    df = df.copy()
    df["_key"] = df[spec["store"]] + "|" + df[spec["product"]]
    keys = sorted(df["_key"].unique()) if series is None else list(series)
    df = df[df["_key"].isin(keys)]
    wi = weeks.get_indexer(df["week_start_date"])
    ki = pd.Index(keys).get_indexer(df["_key"])
    T, N = len(weeks), len(keys)

    def fill(values, dtype=float, empty=np.nan):
        a = np.full((T, N), empty, dtype=dtype)
        a[wi, ki] = values
        return a

    present = fill(True, bool, False)
    if level == "master_style":
        recorded = fill(df["units_sold_original"].to_numpy(float))
        avail = fill(df["target_available_flag"].to_numpy(bool), bool, False)
        complete = avail.copy()
        status = np.full((T, N), "NOT_EXPECTED_ACTIVE", dtype=object)
        status[wi, ki] = df["observation_status"].to_numpy(object)
        value = np.where(avail, recorded, np.nan)
        extra = {"target_correction_quality_flag": fill(df["correction_quality_flag"].to_numpy(object), object, None)}
    else:
        obs = df["observed_units"].to_numpy(float)
        valid = (df["valid_child_count"].to_numpy() > 0)
        comp = df["complete_actual_flag"].to_numpy(bool)
        # v3_legacy reproduces V3, which summed all-null weeks to 0; the default keeps them missing
        recorded = fill(obs if cfg.rolling_input_policy == "v3_legacy" else np.where(valid, obs, np.nan))
        avail = fill(valid, bool, False)
        complete = fill(comp, bool, False)
        status = np.full((T, N), "NOT_EXPECTED_ACTIVE", dtype=object)
        st = np.where(comp, "COMPLETE", np.where(valid, "PARTIAL_TOTAL", "NO_VALID_CHILD"))
        status[wi, ki] = st
        value = np.where(complete, recorded, np.nan) if cfg.rolling_input_policy == "complete_only" else recorded
        extra = {"target_partial_total_flag": fill(df["partial_total_flag"].to_numpy(bool), bool, False)}
    adjusted = fill(df["adjusted_demand_units"].to_numpy(float))
    return dict(keys=keys, weeks=weeks, present=present, recorded=recorded, avail=avail, complete=complete,
                status=status, value=value, adjusted=adjusted, extra=extra)


def rolling_features(M: dict, cfg: FeatureConfig) -> dict:
    """Trailing-window statistics for every (cutoff week, series); computed once per level."""
    v = pd.DataFrame(M["value"], index=M["weeks"])
    ok = v.notna()
    out = dict(
        rolling_mean_4=v.rolling(4, min_periods=cfg.min_periods_4).mean().to_numpy(),
        rolling_mean_13=v.rolling(13, min_periods=cfg.min_periods_13).mean().to_numpy(),
        rolling_mean_52=v.rolling(52, min_periods=cfg.min_periods_52).mean().to_numpy(),
        rolling_std_13=v.rolling(13, min_periods=cfg.min_periods_13).std(ddof=cfg.std_ddof).to_numpy(),
        valid_obs_52=ok.rolling(52, min_periods=1).sum().to_numpy(),
        expected_obs_52=pd.DataFrame(M["present"], index=M["weeks"]).rolling(52, min_periods=1).sum().to_numpy(),
    )
    q = np.full(v.shape, "OK", dtype=object)
    q[out["expected_obs_52"] > out["valid_obs_52"]] = "MISSING_IN_WINDOW"
    q[np.isnan(out["rolling_mean_4"]) & ~np.isnan(out["rolling_mean_13"])] = "NO_RECENT_OBS"
    q[np.isnan(out["rolling_mean_52"])] = "INSUFFICIENT_HISTORY"
    q[out["valid_obs_52"] == 0] = "NO_HISTORY"
    out["feature_quality_flag"] = q
    return out


# ----------------------------------------------------------------------------- row builders
def _calendar(target: pd.Series) -> dict:
    return dict(target_week_of_year=target.dt.isocalendar().week.astype("int64").to_numpy(),
                target_month=target.dt.month.to_numpy(), target_quarter=target.dt.quarter.to_numpy())


def _assemble(level, spec, M, R, statics, j, ci, ti_dates, h, ti, origin, cutoff_dates, row_type, cfg, selection):
    """Build a frame for series columns ``j`` at cutoff indices ``ci`` and horizons ``h``."""
    keys = np.array(M["keys"], dtype=object)[j]
    store = np.array([k.split("|")[0] for k in keys])
    product = np.array([k.split("|")[1] for k in keys])
    inb = ti < len(M["weeks"])                      # target week exists in the prepared panel
    tj = np.where(inb, ti, 0)
    rec = np.where(inb, M["recorded"][tj, j], np.nan)
    ok = np.where(inb, M["complete"][tj, j], False)
    av = np.where(inb, M["avail"][tj, j], False)
    status = np.where(inb, M["status"][tj, j], "TARGET_NOT_IN_DATA")
    tdates = pd.Series(ti_dates)
    f = pd.DataFrame(dict(
        store_id=store, hierarchy_level=level, product_id=product,
        feature_cutoff=cutoff_dates, forecast_origin=origin, target_week=ti_dates, horizon=h,
        **{c: R[c][ci, j] for c in ROLL}, **_calendar(tdates),
        target_units=np.where(ok | av, rec, np.nan),
        target_available_flag=av.astype("int8"), target_complete_flag=ok.astype("int8"),
        target_status=status,
        target_adjusted_demand_units=np.where(inb, M["adjusted"][tj, j], np.nan),
        feature_quality_flag=R["feature_quality_flag"][ci, j], valid_obs_52=R["valid_obs_52"][ci, j].astype("int16"),
    ))
    for name, arr in M["extra"].items():
        f[name] = np.where(inb, arr[tj, j], None if arr.dtype == object else False)
    f["target_exclusion_reason"] = np.where(ok, "", status)
    f.insert(0, "row_type", row_type)
    for col in LEVELS[level]["parents"]:
        f[col] = statics.loc[keys, col].to_numpy()
    if selection is not None:
        f["direct_selection_status"] = selection
    pre = "TRAIN" if row_type == "TRAIN" else "PREDICT"
    tag = np.where(pd.Series(origin).notna(), f["forecast_origin"].dt.strftime("%Y-%m-%d"), "")
    f["example_id"] = (level + "|" + f["store_id"] + "|" + f["product_id"] + "|" + pre + "|" +
                       f["feature_cutoff"].dt.strftime("%Y-%m-%d") + "|" + f["horizon"].astype(str) +
                       ("|" + tag if pre == "PREDICT" else ""))
    return f


def build_level_features(frames: dict, level: str, cfg: FeatureConfig, origins: list, scope: dict | None = None,
                         train_scope: list | None = None):
    """Return (features, exclusions).  ``scope[origin]`` limits series for PREDICT rows (master style)."""
    spec = LEVELS[level]
    df = frames[level]
    weeks = pd.DatetimeIndex(sorted(frames["class"]["week_start_date"].unique()))
    assert (np.diff(weeks.values).astype("timedelta64[D]").astype(int) == 7).all(), "weekly grid broken"
    series = None if train_scope is None else sorted(train_scope)
    if scope is not None:
        series = sorted(set(series or []) | {k for v in scope.values() for k in v})
    M = build_matrices(df, level, cfg, weeks, series)
    T, N = len(weeks), len(M["keys"])
    if N == 0:                                   # e.g. client selection excludes every eligible style
        return (pd.DataFrame(columns=["row_type", "example_id"]),
                pd.DataFrame(columns=["hierarchy_level", "row_type", "reason", "n_rows"]), M)
    R = rolling_features(M, cfg)
    statics = df.assign(_key=df[spec["store"]] + "|" + df[spec["product"]]).drop_duplicates("_key").set_index("_key")
    selection = None
    if level == "master_style":
        sc = statics.loc[M["keys"], "subclass_id"]
        selection = np.full(N, "PENDING_CLIENT_SELECTION", dtype=object)
        if cfg.direct_subclasses is not None:
            selection = np.where(sc.isin(cfg.direct_subclasses), "SELECTED", "NOT_SELECTED")
    sel = (lambda j: None if selection is None else selection[j])
    origin_idx = np.array([weeks.get_loc(o) for o in origins])

    # ---- TRAIN: cutoff i, horizon h, target i+h; whole grid of (i,h) pairs, then masked by series
    ii, hh = np.meshgrid(np.arange(T), np.arange(cfg.train_horizon_min, cfg.train_horizon_max + 1), indexing="ij")
    keep = (ii + hh) <= origin_idx.max()
    ci, h = ii[keep], hh[keep]
    ti = ci + h
    target_ok = M["complete"][ti, :]                           # (pairs, series)
    hist_ok = R["valid_obs_52"][ci, :] > 0
    use = target_ok & hist_ok
    p, j = np.nonzero(use)
    # exclusion accounting over every (pair, series) the panel could produce
    reason = np.where(target_ok, np.where(hist_ok, "INCLUDED", "NO_FEATURE_HISTORY"), M["status"][ti, :])
    if level != "master_style":
        reason = np.where(M["status"][ti, :] == "COMPLETE", reason, M["status"][ti, :])
    ex = pd.Series(reason.ravel()).value_counts().rename_axis("reason").reset_index(name="n_rows")
    ex.insert(0, "row_type", "TRAIN")
    ex.insert(0, "hierarchy_level", level)
    f_orig = pd.DatetimeIndex(weeks[origin_idx[np.searchsorted(origin_idx, ti[p], side="left")]])
    train = _assemble(level, spec, M, R, statics, j, ci[p], weeks[ti[p]], h[p], ti[p], f_orig, weeks[ci[p]],
                      "TRAIN", cfg, sel(j))

    # ---- PREDICT: cutoff == origin, horizons 53..65
    parts = []
    hs = np.arange(cfg.predict_horizon_min, cfg.predict_horizon_max + 1)
    for o, oi in zip(origins, origin_idx):
        cols = np.arange(N) if scope is None else np.array([M["keys"].index(k) for k in sorted(scope[o])], dtype=int)
        if len(cols) == 0:
            continue
        jj = np.repeat(cols, len(hs)); hq = np.tile(hs, len(cols)); cq = np.full(len(jj), oi)
        tdates = weeks[oi] + pd.to_timedelta(hq * 7, unit="D")
        tix = oi + hq
        parts.append(_assemble(level, spec, M, R, statics, jj, cq, tdates, hq, tix,
                               pd.DatetimeIndex([o] * len(jj)), pd.DatetimeIndex([weeks[oi]] * len(jj)),
                               "PREDICT", cfg, sel(jj)))
    pred = pd.concat(parts, ignore_index=True)
    out = pd.concat([train, pred], ignore_index=True)
    out["target_week_of_year"] = out["target_week_of_year"].astype("int16")
    out["target_month"] = out["target_month"].astype("int8")
    out["target_quarter"] = out["target_quarter"].astype("int8")
    return out, ex, M


def master_style_scope(frames: dict, cfg: FeatureConfig):
    """Per-origin direct-model candidates from the origin-aware registry (no invented selection)."""
    r = frames["registry"]
    ok = (r["eligibility_status"] == "ELIGIBLE") & r["min_training_feasible"].astype(bool)
    if cfg.scope_all_series:
        ok = ok | True
    if cfg.direct_subclasses is not None:
        ok &= r["subclass_id"].isin(cfg.direct_subclasses)
    r = r[ok].assign(_key=r["store_id"] + "|" + r["master_style_id"])
    return {pd.Timestamp(o): set(g["_key"]) for o, g in r.groupby("forecast_origin")}


def run_level(frames: dict, cfg: FeatureConfig, origins: list, level: str):
    if level != "master_style":
        return build_level_features(frames, level, cfg, origins)
    scope = master_style_scope(frames, cfg)
    scope = {o: scope.get(o, set()) for o in origins}
    return build_level_features(frames, level, cfg, origins, scope=scope,
                                train_scope=sorted(set().union(*scope.values())))


def run_levels(frames: dict, cfg: FeatureConfig, origins: list):
    return {lvl: run_level(frames, cfg, origins, lvl) for lvl in LEVELS}


# ----------------------------------------------------------------------------- validation helpers
def perturb_after(frames: dict, origin: pd.Timestamp) -> dict:
    """In-memory copy with every value / flag after ``origin`` rewritten (source files untouched)."""
    out = dict(frames)
    for lvl in LEVELS:
        d = frames[lvl].copy()
        m = d["week_start_date"] > origin
        for c in ("units_sold_original", "observed_units", "adjusted_demand_units"):
            if c in d:
                d.loc[m, c] = d.loc[m, c] * 3 + 7
        for c in ("target_available_flag", "complete_actual_flag", "partial_total_flag"):
            if c in d:
                d.loc[m, c] = ~d.loc[m, c].astype(bool)
        if "valid_child_count" in d:
            d.loc[m, "valid_child_count"] = (d.loc[m, "valid_child_count"] + 1) % 4
        out[lvl] = d
    return out


def _fingerprint(f: pd.DataFrame, cols) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(f[cols].reset_index(drop=True), index=False).to_numpy().tobytes()).hexdigest()


def leakage_replay(frames, cfg, origins, test_origin, level):
    """Features at ``test_origin`` must not change when later source values change."""
    base, _, _ = run_level(frames, cfg, origins, level)
    alt, _, _ = run_level(perturb_after(frames, test_origin), cfg, origins, level)
    sub = lambda f: f[((f.row_type == "PREDICT") & (f.forecast_origin == test_origin)) |
                       ((f.row_type == "TRAIN") & (f.target_week <= test_origin))].sort_values("example_id")
    a, b = sub(base), sub(alt)
    cols = ["example_id", *ROLL, *FEATURES[4:], "feature_quality_flag", "valid_obs_52", "feature_cutoff", "horizon"]
    train_cols = cols + ["target_units", "target_available_flag", "target_complete_flag"]
    pa, pb = a[a.row_type == "PREDICT"], b[b.row_type == "PREDICT"]
    ta, tb = a[a.row_type == "TRAIN"], b[b.row_type == "TRAIN"]
    return dict(predict_rows=len(pa), train_rows=len(ta),
                predict_unchanged=_fingerprint(pa, cols) == _fingerprint(pb, cols),
                train_unchanged=_fingerprint(ta, train_cols) == _fingerprint(tb, train_cols))


def independent_recompute(frames, cfg, level, feats, n=300, seed=7):
    """Recompute sampled rows with plain numpy slicing (different code path than rolling())."""
    weeks = pd.DatetimeIndex(sorted(frames["class"]["week_start_date"].unique()))
    M = build_matrices(frames[level], level, cfg, weeks, sorted(set(feats.store_id + "|" + feats.product_id)))
    kix = {k: i for i, k in enumerate(M["keys"])}
    s = feats.sample(min(n, len(feats)), random_state=seed)
    bad = 0
    for r in s.itertuples():
        col = M["value"][: weeks.get_loc(r.feature_cutoff) + 1, kix[r.store_id + "|" + r.product_id]]
        def win(w, mp):
            x = col[-w:]; x = x[~np.isnan(x)]
            return (x, len(x) >= mp)
        exp = []
        for w, mp, fn in ((4, cfg.min_periods_4, np.mean), (13, cfg.min_periods_13, np.mean),
                          (52, cfg.min_periods_52, np.mean), (13, cfg.min_periods_13, lambda a: a.std(ddof=cfg.std_ddof))):
            x, ok = win(w, mp)
            exp.append(fn(x) if ok and len(x) > (cfg.std_ddof if fn is not np.mean else 0) else np.nan)
        got = [r.rolling_mean_4, r.rolling_mean_13, r.rolling_mean_52, r.rolling_std_13]
        bad += int(not np.allclose(exp, got, equal_nan=True, rtol=1e-9))
    return dict(sampled=len(s), mismatches=bad)


V3_FILES = {"class": ("class", "class_id"), "subclass": ("subclass", "subclass_id"),
            "master_style": ("master_style", "master_style_id")}


def v3_parity(feats: pd.DataFrame, level: str, origin: pd.Timestamp, processed_dir: Path) -> dict:
    """Compare PREDICT rows at ``origin`` with the V3 batch backtest feature columns (read-only)."""
    sub, pid = V3_FILES[level]
    ref = pd.read_csv(Path(processed_dir) / sub / "batch_backtest_predictions.csv", parse_dates=["target_date"])
    ref = ref[ref.model_version == "V3"].rename(columns={pid: "product_id", "roll_mean_4": "rolling_mean_4",
              "roll_mean_13": "rolling_mean_13", "roll_mean_52": "rolling_mean_52", "roll_std_13": "rolling_std_13",
              "week_of_year": "target_week_of_year", "month": "target_month", "quarter": "target_quarter"})
    mine = feats[(feats.row_type == "PREDICT") & (feats.forecast_origin == origin)]
    m = ref.merge(mine, on=["store_id", "product_id", "horizon"], suffixes=("_v3", ""), how="left", indicator=True)
    cmp = {}
    for c in ROLL + FEATURES[4:] + ["target_week"]:
        a = m[c + "_v3"] if c != "target_week" else m["target_date"]
        b = m[c]
        cmp[c] = int((~np.isclose(a.astype(float), b.astype(float), equal_nan=True, rtol=1e-9)).sum()) if c != "target_week" \
            else int((a != b).sum())
    bad = m[m[ROLL].isna().any(axis=1) | (m["_merge"] != "both")]
    row_bad = np.zeros(len(m), bool)
    for c in ROLL:
        row_bad |= ~np.isclose(m[c + "_v3"].astype(float), m[c].astype(float), equal_nan=True, rtol=1e-9)
    return dict(v3_rows=len(ref), unmatched_rows=int((m["_merge"] != "both").sum()), mismatch_by_feature=cmp,
                mismatched_rows=int(row_bad.sum()),
                mismatched_series=int(m[row_bad].groupby(["store_id", "product_id"]).ngroups),
                series_compared=int(m.groupby(["store_id", "product_id"]).ngroups))


def sha_tree(paths) -> dict:
    out = {}
    for p in paths:
        p = Path(p)
        for f in sorted([p] if p.is_file() else [x for x in p.rglob("*") if x.is_file()]):
            out[str(f)] = hashlib.sha256(f.read_bytes()).hexdigest()
    return out


OPTIONAL = [
    ("Historical sales trends", "DERIVABLE", "Computable from past sales at each level; not implemented."),
    ("Historical seasonal profiles", "DERIVABLE", "Only 156 weeks exist (<=91 train weeks at the POC origin): <2 seasonal cycles."),
    ("Product lifecycle features", "DERIVABLE", "launch_date/age derivable for launched products; lifecycle_status origin availability unconfirmed."),
    ("Store attributes", "AVAILABLE", "store_type, size, region, open_date are static in the source."),
    ("Product attributes", "MISSING", "No product-attribute columns in the source."),
    ("Historical stockout indicators", "DERIVABLE", "Past stockout flags/days exist; must be lagged to the cutoff."),
    ("Promotion features", "ORIGIN_AVAILABILITY_UNCONFIRMED", "Future promotion calendar not confirmed as known 12 months ahead."),
    ("Markdown features", "ORIGIN_AVAILABILITY_UNCONFIRMED", "Future markdown plan not confirmed as known at origin."),
    ("Sales-plan features", "ORIGIN_AVAILABILITY_UNCONFIRMED", "planned_sales_units availability at origin not confirmed."),
]


# ----------------------------------------------------------------------------- run
def run(cfg: FeatureConfig | None = None, leak_origins=("2025-09-29", "2025-06-30")) -> dict:
    cfg = cfg or FeatureConfig()
    guard = [ROOT / "Data" / "processed", ROOT / "models", ROOT / "Data" / "prepared", ROOT / "Data" / "weekly_sales_forecasting.xlsx"]
    if Path(cfg.output_dir).resolve().is_relative_to((ROOT / "Data" / "processed").resolve()) or \
       Path(cfg.output_dir).resolve().is_relative_to(Path(cfg.prepared_dir).resolve()):
        raise ValueError("output_dir must not be inside Data/processed or Data/prepared")
    before = sha_tree(guard)
    frames = load_frames(cfg)
    origins = list(frames["manifest"]["forecast_origin"])
    res = run_levels(frames, cfg, origins)
    rows = []
    add = lambda lvl, cid, item, ok, obs="", note="": rows.append(
        dict(hierarchy_level=lvl, check_id=cid, item=item, status="PASS" if ok else "FAIL", observed=obs, detail=note))
    out = Path(cfg.output_dir); out.mkdir(parents=True, exist_ok=True)
    summary, excl = [], []
    for lvl, (f, ex, M) in res.items():
        tr, pr = f[f.row_type == "TRAIN"], f[f.row_type == "PREDICT"]
        add(lvl, "F01", "unique example_id", f.example_id.is_unique, len(f))
        st = frames[lvl]; spec = LEVELS[lvl]
        keymap = st.drop_duplicates([spec["store"], spec["product"]]).set_index([spec["store"], spec["product"]])
        mapped = keymap.loc[list(zip(f.store_id, f.product_id)), spec["parents"]].to_numpy()
        add(lvl, "F02", "parent hierarchy matches prepared data", bool((mapped == f[spec["parents"]].to_numpy()).all()))
        rc = independent_recompute(frames, cfg, lvl, f)
        add(lvl, "F03", "independent recomputation of sampled rows", rc["mismatches"] == 0, rc["sampled"], f"mismatches={rc['mismatches']}")
        hs = set(tr.horizon.unique())
        add(lvl, "F05", "training horizons within 1-65 and all present", hs == set(range(1, 66)), f"{min(hs)}..{max(hs)}")
        ph = pr.groupby(["forecast_origin", "store_id", "product_id"]).horizon.agg(["min", "max", "count"])
        add(lvl, "F06", "prediction horizons exactly 53-65 per series-origin", bool((ph["min"] == 53).all() & (ph["max"] == 65).all() & (ph["count"] == 13).all()), len(ph))
        cal_ok = ((f.target_week - f.feature_cutoff).dt.days == f.horizon * 7).all() and (f.target_week.dt.dayofweek == 0).all() \
            and (f.target_week_of_year == f.target_week.dt.isocalendar().week).all() and (f.target_month == f.target_week.dt.month).all() \
            and (f.target_quarter == f.target_week.dt.quarter).all()
        add(lvl, "F07", "target calendar = cutoff + 7h; calendar features from target week", bool(cal_ok))
        add(lvl, "F08a", "TRAIN: cutoff < target <= forecast_origin", bool(((tr.feature_cutoff < tr.target_week) & (tr.target_week <= tr.forecast_origin)).all()))
        add(lvl, "F08b", "PREDICT: cutoff == forecast_origin", bool((pr.feature_cutoff == pr.forecast_origin).all()))
        for o in leak_origins:
            lk = leakage_replay(frames, cfg, origins, pd.Timestamp(o), lvl)
            add(lvl, f"F08c_{o}", f"perturb all post-origin values: PREDICT + TRAIN rows unchanged", lk["predict_unchanged"] and lk["train_unchanged"], f"predict={lk['predict_rows']} train={lk['train_rows']}")
        nofill = ((f.rolling_mean_52.isna()) == (f.valid_obs_52 < cfg.min_periods_52)).all() and \
                 (f.loc[f.target_available_flag == 0, "target_units"].isna()).all()
        add(lvl, "F09", "no zero-filling (NaN features/targets stay NaN)", bool(nofill))
        add(lvl, "F10", "TRAIN contains only complete, available targets", bool((tr.target_complete_flag == 1).all() & tr.target_units.notna().all()))
        if lvl == "master_style":
            r = frames["registry"].assign(_k=lambda d: d.store_id + "|" + d.master_style_id)
            elig = set(zip(r[(r.eligibility_status == "ELIGIBLE") & r.min_training_feasible.astype(bool)].forecast_origin,
                           r[(r.eligibility_status == "ELIGIBLE") & r.min_training_feasible.astype(bool)]._k))
            got = set(zip(pr.forecast_origin, pr.store_id + "|" + pr.product_id))
            add(lvl, "F11", "PREDICT series == registry-eligible series at each origin", got == elig, len(got))
            add(lvl, "F11b", "direct selection status", bool((f.direct_selection_status == "PENDING_CLIENT_SELECTION").all()) or cfg.direct_subclasses is not None,
                f.direct_selection_status.value_counts().to_dict())
        par = {}
        for pol in ("v3_legacy", "complete_only"):
            pcfg = FeatureConfig(**{**cfg.__dict__, "rolling_input_policy": pol, "scope_all_series": True})
            pf = run_level(frames, pcfg, [pd.Timestamp("2025-09-29")], lvl)[0] if (pol != cfg.rolling_input_policy or lvl == "master_style") else f
            par[pol] = v3_parity(pf, lvl, pd.Timestamp("2025-09-29"), ROOT / "Data" / "processed")
        pl = par["v3_legacy"]
        add(lvl, "F04a", "V3 parity (legacy input policy): 4 rolling + 3 calendar + target date", pl["mismatched_rows"] == 0 and pl["unmatched_rows"] == 0 and not any(pl["mismatch_by_feature"].values()),
            f"rows={pl['v3_rows']} series={pl['series_compared']} mismatched_rows={pl['mismatched_rows']}")
        pc = par["complete_only"]
        rows.append(dict(hierarchy_level=lvl, check_id="F04b", item="V3 parity (default complete_only policy) - difference report", status="REPORT",
                         observed=f"mismatched_series={pc['mismatched_series']}/{pc['series_compared']}", detail=str(pc["mismatch_by_feature"])))
        summary.append(dict(hierarchy_level=lvl, series=int(f.groupby(["store_id", "product_id"]).ngroups), train_rows=len(tr), predict_rows=len(pr),
                            train_series=int(tr.groupby(["store_id", "product_id"]).ngroups), predict_origins=int(pr.forecast_origin.nunique())))
        excl.append(ex)
        f2 = f.copy()
        f2.to_csv(out / f"{lvl}_features.csv.gz", index=False, float_format="%.10g", compression="gzip")
    # reproducibility: second run must hash identically
    for lvl in LEVELS:
        a, b = res[lvl][0], run_level(frames, cfg, origins, lvl)[0]
        add(lvl, "F12", "re-run identical", _fingerprint(a, a.columns) == _fingerprint(b, b.columns))
    after = sha_tree(guard)
    add("all", "F13", "Data/processed, models, Data/prepared and source Excel unchanged", before == after, len(before))
    pd.DataFrame(rows).to_csv(out / "feature_validation_summary.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "feature_dataset_summary.csv", index=False)
    pd.concat(excl).to_csv(out / "feature_exclusions.csv", index=False)
    pd.DataFrame(OPTIONAL, columns=["feature_group", "classification", "note"]).to_csv(out / "optional_feature_availability.csv", index=False)
    return dict(validation=pd.DataFrame(rows), summary=pd.DataFrame(summary), exclusions=pd.concat(excl))


if __name__ == "__main__":
    r = run()
    pd.set_option("display.width", 250, "display.max_colwidth", 90)
    print(r["summary"].to_string(index=False))
    v = r["validation"]
    print(v.groupby(["hierarchy_level", "status"]).size().unstack(fill_value=0))
    print(v[v.status != "PASS"][["hierarchy_level", "check_id", "status", "observed", "detail"]].to_string(index=False))
