# Holdout validation of the YoY adjustment: GENERALIZED

Series disjoint from the 26-series development panel; selection (cutoff 2025-06-30) and protocol were frozen and hashed before any prediction. Four overlapping origins: correlated development observations, not independent seasons. M2 and the factor rule are unchanged; nothing was tuned.

Holdout: 30 series ({'master_style': np.int64(14), 'subclass': np.int64(10), 'class': np.int64(6)}); 114 of 120 series-origin keys evaluated; excluded 6: DISTINCT_TRAIN_TARGETS_LT_52=3; NOT_ELIGIBLE_OR_NO_PREDICT_ROWS_AT_ORIGIN=2; INSUFFICIENT_VALID_PAIRS=1. Factors clipped: 0.

## Matched result

| | M2 | M2_YOY | Development panel (M2 -> M2_YOY) |
|---|---|---|---|
| Seasonal WAPE | 20.7% | 13.1% (-7.6 pts) | 23.9% -> 11.4% (-12.5) |
| Weekly WAPE | 25.2% | 19.3% | 26.2% -> 16.9% |
| Signed bias | -20.4% | -10.8% | -23.7% -> -10.0% |
| MAE / RMSE | 17.34 / 28.37 | 13.30 / 21.38 | |
| MAPE (nonzero) | 27.8% | 25.6% | |
| Coverage | 1.00 | 1.00 | |
| Under / over share | 95% / 5% | 76% / 24% | |
| Severe over (>+25%) share | 0.0% | 0.0% | |

## Pre-declared criteria

| | Criterion | Pass | Observed |
|---|---|---|---|
| C1 | seasonal WAPE decreases | yes | 20.7% -> 13.1% |
| C2 | absolute signed bias decreases | yes | -20.4% -> -10.8% |
| C3 | coverage unchanged | yes | 1.00 |
| C4 | severe overforecast (bias>+25%) in <= 10% of series-origins | yes | 0.0% (baseline 0.0%) |
| C5 | WAPE improves in >= 3 of 4 origins | yes | 4/4 |
| C6 | WAPE improves in >= 2 of 3 levels and none worsens by > 1.0 pt | yes | class:-11.1, master_style:-1.6, subclass:-6.5 |

## Segments (WAPE change in pts; negative = better)

- hierarchy_level: class -11.1 (bias -24% -> -10%, n=24); master_style -1.6 (bias -14% -> -10%, n=54); subclass -6.5 (bias -20% -> -12%, n=36)
- store_id: ST01 -7.5 (bias -20% -> -10%, n=50); ST02 -9.0 (bias -25% -> -16%, n=24); ST03 -8.9 (bias -19% -> -7%, n=16); ST04 -6.7 (bias -22% -> -15%, n=12); ST05 -4.9 (bias -16% -> -6%, n=12)
- volume_band: high -9.3 (bias -22% -> -12%, n=32); low -8.3 (bias -20% -> -9%, n=42); medium -4.7 (bias -18% -> -11%, n=40)
- origin: 2025-06-30 -7.7 (bias -22% -> -14%, n=29); 2025-07-28 -7.8 (bias -22% -> -13%, n=28); 2025-08-25 -8.1 (bias -22% -> -12%, n=28); 2025-09-29 -6.7 (bias -16% -> -6%, n=29)
- growth_band: decline(<-5%) +7.5 (bias -14% -> -22%, n=8); flat(-5..5%) -1.5 (bias -15% -> -13%, n=33); moderate(5..15%) -6.0 (bias -19% -> -10%, n=46); strong(>15%) -12.7 (bias -25% -> -10%, n=27)

Validation: 15/15 checks pass.

Limitations: small panel (30 series, 4 overlapping origins) from a single 156-week history; one-year growth is assumed to persist 53-65 weeks ahead; factors use only each series' own history; the holdout shares stores, classes and calendar with the development panel, so it is not fully independent; no cross-series shrinkage; M2 training unchanged. A single holdout does not by itself justify replacing M2.