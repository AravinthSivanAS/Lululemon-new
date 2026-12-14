# LightGBM tuning experiment: ADOPT_CANDIDATE

Only hyper-parameters varied (features, training rows, gating, horizons and reconciliation unchanged). Grid of 18 fixed in advance; selection on the development panel; holdout scored once for V3 and the selected configuration. Origins overlap: correlated development evidence, not independent validation. No model was saved or replaced.

Selected configuration: **L4_D3_N300_LR0.06_reg** (rule: simplest within 0.25 pt of the best dev seasonal WAPE).

| | V3 baseline | Selected | Change |
|---|---|---|---|
| Dev seasonal WAPE | 23.59% | 21.76% | -1.84 pts |
| Dev bias | -22.8% | -21.1% | |
| Holdout seasonal WAPE | 20.65% | 19.09% | -1.56 pts |
| Holdout bias | -20.4% | -18.1% | |
| Holdout weekly WAPE | 25.15% | 24.53% | |

## Pre-declared criteria

- C1_dev_gain: pass
- C2_holdout_gain: pass
- C3_origin_wins: pass
- C4_bias_not_worse: pass
- holdout origin wins: 4/4

Best/worst of the grid on dev: 21.76% / 24.15% (V3 23.59%).

Interpretation: hyper-parameters cannot remove a level shift (year-over-year growth) that is absent from the features; see bias columns. The YoY adjustment, not tuning, addresses bias.