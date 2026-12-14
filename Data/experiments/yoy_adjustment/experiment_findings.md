# YoY growth-adjustment experiment: PROMISING

Hypothesis only (not an approved correction): adjusted = existing M2 prediction x (1 + YoY growth known at the origin). M2 models were not retrained or changed. Origins overlap, so this is a correlated development backtest, not independent validation.

Population frozen before evaluation: 104 series-origin keys (26 series, origins 2025-06-30, 2025-07-28, 2025-08-25, 2025-09-29). Excluded 78: INSUFFICIENT_HISTORY=78. Factors clipped to [0.5, 2.0]: 0.

## Matched result (same keys, same target weeks)

| Metric | M2 baseline | M2 YoY adjusted |
|---|---|---|
| Seasonal WAPE | 23.9% | 11.4% (-12.5 pts) |
| Weekly WAPE | 26.2% | 16.9% |
| Signed bias | -23.7% | -10.0% |
| MAE / RMSE | 23.78 / 41.06 | 15.37 / 27.50 |
| Under / over-forecast share | 90% / 10% | 69% / 31% |
| Severe over (>+25% bias) share | 0.0% | 1.0% |

These four origins are not comparable with the earlier 7-origin M2 figure (23.6%).

## Pre-declared criteria

| | Criterion | Pass | Observed |
|---|---|---|---|
| C1 | seasonal WAPE decreases | yes | 23.9% -> 11.4% |
| C2 | absolute signed bias decreases | yes | -23.7% -> -10.0% |
| C3 | coverage unchanged | yes | 1.00 |
| C4 | severe overforecast (bias>+25%) in <= 10% of series-origins | yes | 1.0% (baseline 0.0%) |
| C5 | WAPE improves in >= 3 of 4 origins | yes | 4/4 |
| C6 | WAPE improves in >= 2 of 3 levels and none worsens by > 1.0 pt | yes | class:-12.5, master_style:-12.6, subclass:-12.5 |

## By origin / level / volume (WAPE change in pts; negative = better)

- origin: 2025-06-30 -11.6 (bias -26% -> -13%, n=26); 2025-07-28 -12.9 (bias -24% -> -10%, n=26); 2025-08-25 -13.3 (bias -24% -> -11%, n=26); 2025-09-29 -12.3 (bias -22% -> -7%, n=26)
- hierarchy_level: class -12.5 (bias -24% -> -11%, n=24); master_style -12.6 (bias -22% -> -8%, n=48); subclass -12.5 (bias -24% -> -10%, n=32)
- volume_band: high -15.0 (bias -28% -> -13%, n=32); low -6.3 (bias -15% -> -4%, n=36); medium -11.5 (bias -20% -> -8%, n=36)
- store_id: ST01 -12.1 (bias -26% -> -12%, n=52); ST02 -9.0 (bias -16% -> -4%, n=12); ST03 -18.0 (bias -30% -> -12%, n=16); ST04 -5.7 (bias -16% -> -4%, n=12); ST05 -10.6 (bias -13% -> -3%, n=12)
- growth_band: flat(-5..5%) -0.1 (bias -11% -> -11%, n=25); moderate(5..15%) -5.6 (bias -17% -> -8%, n=28); strong(>15%) -17.7 (bias -29% -> -10%, n=51)

## Sensitivity (not candidates)

- factor clipped to [0.8,1.3] (sensitivity) [same 104 keys]: WAPE 23.9% -> 12.8%, bias -23.7% -> -11.4%
- factor clipped to [0.9,1.15] (sensitivity) [same 104 keys]: WAPE 23.9% -> 16.0%, bias -23.7% -> -15.1%
- excluding top decile of historical YoY growth (sensitivity) [93 keys]: WAPE 22.1% -> 12.0%, bias -21.9% -> -10.5%

Validation: 14/14 checks pass.

Limitations: 26 series, 4 overlapping origins; one-year growth is applied to a forecast 53-65 weeks ahead and assumes growth persists; factors come from the same series' history (no cross-series shrinkage); the M2 training data are unchanged. The result does not by itself justify replacing M2.