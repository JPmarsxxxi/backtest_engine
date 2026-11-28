# Cell 12 — pre-committed rule (D5)

Written before any code exists for this cell. Not to be edited after seeing a result.

## Sub-claim under test (D5)

> R's movers are not the top traders.

This is a sub-claim supporting the larger claim that a rise in `count_long_short_ratio` (R) over
the trailing 24h predicts a negative forward perp return at 4-24h, because R's movers are small,
uninformed position-takers rather than top traders.

## Named test

Ordinary least squares regression of Δlog R (`count_long_short_ratio`) on Δlog
`count_toptrader_long_short_ratio` (the ACCOUNT-count-weighted top-trader ratio, the natural
"same units" comparator to R since both are account-count ratios, not position-weighted). The
test statistic is the **R²** of that regression — the share of R's variance in changes that is
linearly explained by changes in the top-trader account ratio.

This is a different series and a different statistic from what the earlier cell already
established: that cell used Spearman on the *position-weighted* `sum_toptrader_long_short_ratio`
and found ρ = −0.222 (k = 1h), negative in every populated quarter. This cell checks whether the
*count-weighted* top-trader series — the more natural comparator to R, itself a count ratio —
behaves the same way, using a variance-explained (R²) statistic rather than a rank correlation.

## Floor row and slice

- **Floor row: assumption.** D5 backs an assumption in the causal story, not the core claim
  itself. The bar for "supported" is therefore low: it only needs to be true that top-trader
  ratio changes are NOT the dominant driver of R's changes. It does not need R² near zero.
- **Slice: descriptive, predictor-vs-predictor only.** No forward return is used, so this may
  run on all of TRAIN (no explore/confirm split required).

## Parameters, fixed in advance

- Instrument/venue: BTCUSDT perpetual, Binance USD-M futures. File:
  `data/btcusdt_metrics_5m.parquet`, time column `t`, native bar 5 minutes.
- TRAIN window: 2017-08-18 → 2023-03-19, exactly as given.
- Both series resampled to non-overlapping k-minute bins (last observation in each bin), then
  Δlog is a single non-overlapping k-step difference — not a rolling/overlapping window — so
  regression residuals aren't mechanically autocorrelated within a quarter.
- **Decision window fixed in advance: k = 60 minutes (1h).** This is the only k with decision
  weight.
- Census k grid (no decision weight, reported for completeness): 5m, 15m, 30m, 1h, 2h, 4h, 8h,
  24h.
- Regression: `Δlog(count_long_short_ratio) ~ Δlog(count_toptrader_long_short_ratio)` with
  intercept, OLS, computed once pooled over all of TRAIN at k=1h and once per calendar quarter
  (quarters read before pooling, per protocol). Pearson r reported alongside R² for reference
  (R² of a single-predictor OLS with intercept equals the squared Pearson r, so this is a
  consistency check on the arithmetic, not a second statistic).

## Thresholds, fixed in advance

Applied to the **pooled TRAIN, k = 1h** R² only:

- **Supported** if pooled R² ≤ 0.05 — top-trader account-ratio changes explain at most 5% of the
  variance in R's changes at 1h. Consistent with R's movers being a largely distinct population
  from top traders.
- **Refuted** if pooled R² ≥ 0.20 — top-trader changes explain a fifth or more of R's variance,
  meaning top traders are a material driver of R's moves, contradicting the sub-claim.
- **Inconclusive** if 0.05 < pooled R² < 0.20.

Quarter-by-quarter R² is read for consistency (does every quarter agree with the pooled verdict,
or is the pooled number carried by one era?) but the verdict is read off the pooled k=1h number
per the floor-row/slice statement above ("descriptive... may run on all of TRAIN").

## My expectation before looking

I expect pooled R² at k=1h to land **low, in the supported range (roughly 0.02–0.08)**, close to
but not necessarily inside the ≤0.05 cutoff — because the given prior finding (Spearman −0.222 on
the position-weighted comparator) already implies a modest, not dominant, relationship, and a
squared Spearman-scale correlation of that magnitude corresponds to roughly R² ≈ 0.05 if the
relationship were similarly linear-monotonic here. The count-weighted series could plausibly
correlate a bit more or less strongly than the position-weighted one — top-trader *accounts*
flipping might track retail-account flipping in R more than top-trader *position size* does,
since both are account-count constructs and account counts are dominated by small accounts on
both sides of a ratio. So I'd put confidence at **roughly 60%** on landing in "supported" (R² ≤
0.05), **30%** on "inconclusive" (0.05–0.20), and **10%** on "refuted" (R² ≥ 0.20). I do not expect
a strong positive surprise here (i.e., a very high R²) because the earlier finding was already
negative-signed and modest in magnitude, and a driver relationship (top traders literally causing
most of R's moves) seems mechanically unlikely given R and the top-trader ratio are constructed
from different account subsets.
