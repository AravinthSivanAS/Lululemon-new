# Two-season backtest feasibility assessment

Read-only assessment: no model retrained, no forecast changed, no threshold relaxed, no fallback, no fabricated history.
Overlapping monthly origins are correlated development backtests, not independent seasons.

## Seasons assessed (existing thresholds: 52 weeks origin history, 52 distinct training targets, 13-week complete actuals)

| Season | Origin | History wks | Class/Sub/Style eligible | Evaluable cls/sub/style/dept/div | Verdict |
|---|---|---|---|---|---|
| Oct 2025-Dec 2025 | 2024-09-30 | 39 | 0/0/0 | 0/0/0/0/0 | NOT_FEASIBLE |
| Jan 2026-Mar 2026 | 2024-12-30 | 52 | 0/0/0 | 0/0/0/0/0 | NOT_FEASIBLE |
| Feb 2026-Apr 2026 | 2025-01-27 | 56 | 0/0/0 | 0/0/0/0/0 | NOT_FEASIBLE |
| Mar 2026-May 2026 | 2025-02-24 | 60 | 0/0/0 | 0/0/0/0/0 | NOT_FEASIBLE |
| Apr 2026-Jun 2026 | 2025-03-31 | 65 | 25/60/160 | 25/60/160/10/0 | PARTIALLY_FEASIBLE |
| May 2026-Jul 2026 | 2025-04-28 | 69 | 25/60/160 | 25/60/160/10/0 | PARTIALLY_FEASIBLE |
| Jun 2026-Aug 2026 | 2025-05-26 | 73 | 25/60/160 | 25/60/160/10/0 | PARTIALLY_FEASIBLE |
| Jul 2026-Sep 2026 | 2025-06-30 | 78 | 25/60/160 | 25/60/160/10/0 | PARTIALLY_FEASIBLE |
| Aug 2026-Oct 2026 | 2025-07-28 | 82 | 25/60/160 | 25/60/160/10/0 | PARTIALLY_FEASIBLE |
| Aug 2026-Nov 2026 | 2025-08-25 | 86 | 25/60/160 | 25/60/160/10/0 | PARTIALLY_FEASIBLE |
| Oct 2026-Dec 2026 | 2025-09-29 | 91 | 25/62/166 | 25/62/166/10/0 | PARTIALLY_FEASIBLE |
| Jan 2028-Mar 2028 | 2026-12-28 | 156 | 40/80/240 | 0/0/0/0/0 | NOT_FEASIBLE |

## Non-overlapping chain usable with existing outputs

- Apr 2026-Jun 2026 (origin 2025-03-31, PARTIALLY_FEASIBLE; expected coverage 52.0%)
- Jul 2026-Sep 2026 (origin 2025-06-30, PARTIALLY_FEASIBLE; expected coverage 52.0%)
- Oct 2026-Dec 2026 (origin 2025-09-29, PARTIALLY_FEASIBLE; expected coverage 53.1%)

## Season 1 (Oct-Dec 2025)

Origin would be 2024-09-30; only 39 weeks of history exist before it (< 52), so it is **NOT_FEASIBLE** under unchanged thresholds. Historical-data limitation; nothing was fabricated.

## SOW two-season requirement

- A same-quarter two-year comparison (Oct-Dec 2025 and Oct-Dec 2026) **cannot** be demonstrated with the current dataset (historical-data limitation).
- Non-overlapping 13-week seasons within 2026 (see chain above) can be evaluated, but only partially: coverage is limited by gap-style partial totals (client-decision dependency on gap-week treatment).
- Technical limitation: none found. Historical-data limitation: history starts 2024-01-08. Client-decision dependency: gap-week treatment, provisional subclass selection, which two seasons satisfy the SOW.

## Coverage at the backtest origin

- division: 0 of 10 in-scope (0.0%); 0 not yet launched; 10 missing.
- department: 10 of 20 in-scope (50.0%); 0 not yet launched; 10 missing.
- class: 25 of 40 in-scope (62.5%); 0 not yet launched; 15 missing.
- subclass: 62 of 80 in-scope (77.5%); 0 not yet launched; 18 missing.
- master_style: 166 of 220 in-scope (75.45%); 20 not yet launched; 54 missing.

## Validation

- V01 PASS: candidate grids match hierarchy (10/20/40/80/240) and in-scope = candidates - NYL - OOS
- V02 PASS: missing counts reconcile (candidates = NYL + OOS + complete + partial + missing; missing = sum of primary reasons)
- V03 PASS: primary reason mutually exclusive and present for every missing/NYL series; one register row per series-origin
- V04 PASS: register rows equal candidates minus forecasted for every origin/level
- V05 PASS: no duplicate series-origin-week keys in source forecasts
- V06 PASS: launch dates respected: no forecasts for styles launching after the origin
- V07 PASS: registry OUT_OF_SCOPE equals launch-date-derived not-yet-launched count at the backtest origin
- V08 PASS: origin-aware eligibility screens recomputed from features equal the models that were actually trained/skipped
- V09 PASS: no future leakage: training targets <= origin, feature cutoff = origin, targets >= origin + 53 weeks
- V10 PASS: selected seasons non-overlapping (target windows disjoint)
- V11 PASS: training cutoff equals origin and target start = origin + 53 weeks for every season
- V12 PASS: independent recompute: season-table eligible counts equal coverage-table forecast counts at the backtest origin
- V13 PASS: baseline and experimental variants have identical coverage
- V14 PASS: reconciliation preserves missingness: roll-ups with a missing child are empty, never partial totals
- V15 PASS: no zero-filled or fabricated rows: every forecasted series has exactly 13 weeks
- V16 PASS: existing models, data and earlier experiment outputs unchanged (SHA-256 before/after)