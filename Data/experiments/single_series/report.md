# Single-series model-selection experiment (isolated; nothing here feeds V3 or Data/processed)

Origin 2025-09-29, targets 2026-10-05..2026-12-28 (horizons 53-65). Series ST04|MS003 (master style, selected by rule, see selected_series.csv).
Feasibility threshold (>=52 distinct training target weeks) is a provisional analyst setting, not client-approved.

Method formulas (history <= origin only):
- M0 seasonal naive: y[T-728d]. The conventional lag-52 date T-364d falls inside the 52-week lead-time gap.
- M1 seasonal average: mean of valid y[T-364k d + 7j d], k>=1, j in {-1,0,1}, dates <= origin (k=2 for all horizons; k=1, j=-1 also qualifies for h=53 only, because that date is the origin week).
- M2 LightGBM: eight V3 features, V3 hyper-parameters (n_jobs=1 for determinism), new instance, horizons 1-65, rows with
  insufficient 52-week history dropped; predictions floored at 0 (0 were clipped).

Limitations
- One series, one origin: no general ranking of methods. A single 13-week window is also sensitive to level shifts
  (M0/M1 under-forecast by ~52%, M2 by ~36%, which suggests year-over-year growth the seasonal baselines cannot see).
- Training window is <=78 distinct target weeks, below two full seasonal cycles; hyper-parameters are untuned.
- Class policy comparison is one class (ST04|CL05) and is not evidence for either policy; 8 of 15 affected classes
  have complete validation targets and could be compared on an identical population.
- Master-style direct selection is still pending client input; the chosen series is a test vehicle, not a selection.
- The final origin 2026-12-28 has no validation targets, so it cannot be evaluated.

Next step: extend to a small, rule-based panel (class + subclass + a handful of eligible styles) across the feasible
origins 2025-03-31..2025-09-29 using the same code, then report seasonal WAPE per level, before any tuning.
