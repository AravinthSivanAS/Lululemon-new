# Hierarchical forecasting workflow (technical demonstration; not production)

Variants: M2_BASELINE, M2_YOY_EXPERIMENTAL. Origins: 2025-09-29, 2026-12-28 (accuracy only at 2025-09-29; the final origin has no actuals).
Selected subclasses ['SC01', 'SC11']: **PROVISIONAL_POC_NOT_CLIENT_APPROVED**. Eligibility thresholds and share rules are provisional defaults, not client-approved.
YoY experimental variant: holdout verdict GENERALIZED; status EXPERIMENTAL_NOT_APPROVED.

## Models by level (trained / skipped)

status                   SKIPPED  TRAINED
origin     level                         
2025-09-29 class              15       25
           master_style        0       30
           subclass           18       62
2026-12-28 class               0       40
           master_style        0       30
           subclass            0       80

## Master-style coverage at the evaluation origin

- direct: 30, allocated: 136 of 240 store-style series; unresolved/out-of-scope: 74 (see unresolved_cases.csv)

## Accuracy before/after reconciliation (matched series, seasonal WAPE %)

- M2_BASELINE class: 16.6 -> 16.6 (+0.0); bias -16.0% -> -16.0% (n=25/25)
- M2_BASELINE department: 22.7 -> 22.7 (+0.0); bias -22.7% -> -22.7% (n=10/20)
- M2_BASELINE master_style_allocated: 21.9 -> 22.4 (+0.4); bias -11.5% -> -12.1% (n=136/166)
- M2_BASELINE master_style_direct: 16.6 -> 17.7 (+1.1); bias -14.9% -> -15.4% (n=30/166)
- M2_BASELINE subclass: 17.2 -> 17.9 (+0.8); bias -14.6% -> -15.4% (n=62/62)
- M2_YOY_EXPERIMENTAL class: 8.7 -> 8.7 (+0.0); bias -1.0% -> -1.0% (n=25/25)
- M2_YOY_EXPERIMENTAL department: 7.4 -> 7.4 (+0.0); bias -4.5% -> -4.5% (n=10/20)
- M2_YOY_EXPERIMENTAL master_style_allocated: 17.9 -> 17.9 (-0.0); bias 3.1% -> 1.6% (n=136/166)
- M2_YOY_EXPERIMENTAL master_style_direct: 12.3 -> 13.4 (+1.2); bias 1.6% -> -1.4% (n=30/166)
- M2_YOY_EXPERIMENTAL subclass: 10.6 -> 11.0 (+0.4); bias -0.5% -> -2.0% (n=62/62)

Validation: 17/18 checks pass.

Populations differ by level (completeness and eligibility), so metrics are comparable only within a level and variant. Reconciled class = raw class by construction (class is the anchor), hence department and division are unchanged by reconciliation.