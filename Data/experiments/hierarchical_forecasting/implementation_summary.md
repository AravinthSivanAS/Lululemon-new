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

- M2_BASELINE class: 20.4 -> 20.4 (+0.0); bias -20.4% -> -20.4% (n=25/25)
- M2_BASELINE department: 28.2 -> 28.2 (+0.0); bias -28.2% -> -28.2% (n=10/20)
- M2_BASELINE master_style_allocated: 23.8 -> 23.8 (+0.0); bias -15.4% -> -15.5% (n=136/166)
- M2_BASELINE master_style_direct: 20.8 -> 21.0 (+0.2); bias -20.1% -> -20.2% (n=30/166)
- M2_BASELINE subclass: 21.3 -> 21.0 (-0.3); bias -19.2% -> -19.0% (n=62/62)
- M2_YOY_EXPERIMENTAL class: 9.4 -> 9.4 (+0.0); bias -6.3% -> -6.3% (n=25/25)
- M2_YOY_EXPERIMENTAL department: 12.1 -> 12.1 (+0.0); bias -11.2% -> -11.2% (n=10/20)
- M2_YOY_EXPERIMENTAL master_style_allocated: 17.6 -> 18.1 (+0.6); bias -1.9% -> -2.6% (n=136/166)
- M2_YOY_EXPERIMENTAL master_style_direct: 9.7 -> 10.6 (+1.0); bias -5.5% -> -6.9% (n=30/166)
- M2_YOY_EXPERIMENTAL subclass: 11.1 -> 11.3 (+0.2); bias -6.2% -> -6.4% (n=62/62)

Validation: 18/18 checks pass.

Populations differ by level (completeness and eligibility), so metrics are comparable only within a level and variant. Reconciled class = raw class by construction (class is the anchor), hence department and division are unchanged by reconciliation.