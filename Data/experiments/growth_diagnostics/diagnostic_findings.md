# Under-forecast diagnostics: 26 series x 7 origins = 182 series-origin evaluations (diagnostics only; no model changed)

Origins overlap and share target weeks, so every statistic below is descriptive. Correlations are Spearman; intervals are
series-clustered bootstrap (500 resamples, seed 42). Thresholds (window validity, growth bands) are analyst settings.
Validation: 10/10 checks pass (validation_results.csv), including a post-origin data rewrite on 3 origins.

## Confirmed facts (from the existing predictions/actuals)
- M2 under-forecasts in 82% of series-origins and 74% of weeks. Panel signed bias -22.8%; median series-origin bias -15.7%; median forecast/actual ratio 0.84.
- M0/M1 under-forecast by about 26%: the bias is shared by backward-looking methods, not specific to LightGBM.
- Bias is spread across all months (-18% to -29%) and all horizons 53-65 (-19.6% to -27.3%, no monotonic drift).
- Median actual target-season level is 1.22x the 52-week history level (1.27x the last 13 weeks); M2's prediction is 0.95x / 1.00x of those levels.

## Hypotheses
| # | Hypothesis | Verdict | Evidence | Limitation |
|---|---|---|---|---|
| H1a | Adjacent-window history growth (13/26 wk) explains bias | NOT_SUPPORTED | growth_26 rho +0.02 [-0.13, 0.23]; growth_13 rho -0.21 [-0.42, 0.02]; sign flips across origins (+0.23 to -0.35); strong-growth band is least under-forecast (-10.5% vs -15.5% decline band). Median trailing growth is negative (-4%) | Trailing windows mix seasonality with growth |
| H1b | Year-over-year growth explains bias | SUPPORTED (association, not causation) | YoY growth known at the origin (last 26 wk vs same weeks a year earlier) vs M2 bias: rho -0.63 (n=104, 4 origins, 26 series); per origin -0.57 to -0.72; class -0.45, subclass -0.75, master style -0.50. Outcome side: panel Apr-Dec level +17% in 2025 and +17% in 2026; two years of 17% growth is about 1.37x, matching M0's -26% bias | Only origins with >=78 weeks of history (4 of 7); series-origins are correlated, so the effective sample is closer to 26 series |
| H2 | Sales-level shift / trend explains bias | NOT_SUPPORTED | level_shift_13_vs_52 rho -0.16 (class -0.06, subclass +0.01, master style -0.18); trend_pct_per_year rho 0.00 | Same seasonal confounding as H1a |
| H3 | Stockout-constrained history explains bias | NOT_SUPPORTED | Confirmed stockout exposure mean 1% of weeks (max 7.7%); estimated lost sales 0.2-0.4% of recorded units (max 2.7%); rho +0.02; bias is not monotonic in exposure (none -15.2%, below-median -20.7%, above-median -11.7%) | Lost-sales corrections are provisional, and the aggregate-level lost-sales figure is derived from adjusted minus recorded demand |
| H4 | Holiday / seasonal demand explains bias | PARTIALLY_SUPPORTED | Holiday weeks -28.1% vs non-holiday -21.2%; Black Friday week -34.3% (52 weeks); top 3 of 13 weeks carry 44.7% of absolute error. But non-holiday weeks are still -21% | Holiday dates come from the dataset's dated calendar; M2 has no holiday feature (not tested as a cause) |
| H5 | Forecasts anchored to historical level | SUPPORTED (descriptive) | M2/52-wk level 0.95, M2/recent-13 level 1.00, actual/52-wk 1.22. M2 tracks realised level only partly (slope 0.45, rho 0.77) | No training-error evidence, so this does NOT show underfitting |
| H6 | Store / hierarchy / volume differences | PARTIALLY_SUPPORTED | High volume -27.7% vs low -12.7%; ST03 -28.3%, ST01 -24.9%, ST02 -11.3%; class/subclass/master style similar (-23.6/-21.0/-22.6%) | Panel is unbalanced across stores (ST01 has 91 of 182 runs); effects are not isolated |

## Recommended next experiment (one; not implemented)
Add a leakage-safe year-over-year growth signal known at the origin (last 26 weeks vs the same weeks a year earlier) as an
explicit level adjustment or feature, and compare against the unchanged M2 on the same matched populations and origins.
Caveat to plan for: it needs 78+ weeks of history, so the 3 earliest origins cannot use it and training rows shrink.
Pre-declare the success metric (seasonal WAPE and signed bias on the 4 usable origins) before running.
