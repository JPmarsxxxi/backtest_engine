# cell_C1.5 — rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C1.5`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C1.5 | C1 | shape | Is the reversal linear across deciles or extreme-decile-only (a tail effect)? Regress forward return on raw z (linear) vs decile dummies (nonparametric), compare fit | decile dummy model does not beat linear-in-z by ≥10% variance explained (i.e. no evidence of tail-only behavior worth separately flagging) | `count_long_short_ratio`, `o/h/l/c` | - |

Belongs to claim **C1 — Retail-crowd fade** (`CLAIMS.md`): an extreme `count_long_short_ratio`
(all-account headcount, BTC) predicts a **reversal** of the perp's return over the next 6-24h,
because the headcount ratio is dominated by many small, structurally slow-to-reposition accounts;
at an extreme they are maximally tilted with no incremental buying/selling power left, so the
marginal price-setting flow must come from the other side.

## Context from the sibling cell this one follows up

`cell_C1.4_report.md` (independently produced, read before writing this rule) measured the 7d-z
**quintile** portfolio spread (Q1 − Q5) at the 12h horizon on explore and found **SUPPORTED**, but
by a thin margin (spread +44.67bp ≥ 5bp; t = 2.14 ≥ 2, only ~7% above the bar) — and it explicitly
flagged a **non-monotone** quintile pattern as a caveat for this row: Q1 +23.65bp, **Q2 +32.77bp**
(bigger than Q1), Q3 −2.58bp, Q4 −19.71bp, Q5 −21.03bp. Q2 > Q1 already defeats a *strictly*
monotone linear story at 5-bucket resolution. C1.5 is the pre-planned, formal follow-up that tests
this properly at decile resolution with an explicit linear-vs-nonparametric model comparison, rather
than eyeballing five bucket means. A **SUPPORTED** verdict here (decile dummies clearly beat linear)
would say the effect C1.4 found is concentrated in specific buckets, not a smooth straight-line
relationship in z — consistent with the caveat C1.4 already raised. A **REFUTED** verdict would say
that, despite the visible Q2-over-Q1 wrinkle, a flexible nonparametric fit does not actually capture
materially more of the variance than a straight line — i.e. the wrinkle is noise at finer resolution,
not a real tail/bucket-specific structure.

Also read for context: `cell_C1.1_report.md` (existence: |IC| 0.063–0.083 at 6h/12h/24h, all
negative, matching TRAIN) and `cell_C1.3_report.md` (assumption: raw ratio 1-day autocorrelation
0.84, supported) — neither changes this row's design, both establish that C1 has cleared its
existence and assumption floor questions before this shape question is asked.

## Named test and menu row

Menu: `skills/14c-eda.md`, floor question **#7 "Shape"** ("monotone across the range, or carried by
one tail or bucket?"), tool row **"X is monotone in Y"**: *"quantile sorts of Y, plot mean(X) by
quantile bin; least-squares fit on a custom basis matrix you have a reason to expect
(`np.linalg.lstsq`), judged by MSE ... the parametric twin of the quantile sort."* Same design as
sibling row `C3.6` (`funding` linear-z vs decile-dummy comparison for C3), which was itself built
from this same menu row and sub-claim wording before `cell_C1.5` existed — this cell reuses that
already-reviewed construction on `count_long_short_ratio` instead of `funding`, for direct
comparability across the two claims' shape rows.

## Construction (point-in-time)

- **Load:** `G.panel("btcusdt", RUN, CELL, cols=["count_long_short_ratio", "o", "h", "l", "c"],
  with_funding=False)` — guard-clipped to discovery, tz-normalised, `c` renamed `bar_close`.
- **7-day trailing causal z-score (pre-registered lookback, not swept here):** identical
  construction to `cell_C1.1`/`cell_C1.4` — `SUBCLAIMS.md`'s C1 PIT-rule table fixes this at
  **7 days, trailing causal window ending at bar t** (2016 bars at 5-minute resolution,
  `min_periods=288` = 1 day warm-up floor). Raw `count_long_short_ratio`, rolling mean/std,
  inclusive of bar t. This is the "raw z" the sub-claim's own wording asks the linear model to use
  — not the raw ratio level, and not a different window.
- **Decile cut (design choice this row must make; C1's PIT table only fixes the z-lookback, not the
  quantile-cut method):** static, **computed once from the full explore-window distribution** of
  the (already-causal, trailing) z-score, split into 10 equal-count buckets
  (`pd.qcut(z, 10, labels=0..9)`) — the same static, full-explore-window quantile-cut convention
  `cell_C1.4_rule.md` already established for this exact z-score (extended from 5 buckets to 10).
  Reusing C1.4's own documented convention rather than introducing a second, uncompared cut method
  (e.g. C3.6's expanding-quantile cut, built for a sparse 8-hourly print series, not a dense
  5-minute z that C1.4 already treats as a portfolio-sort input). As with C1.4, a fixed
  explore-wide quantile cut does not leak forward-return information — it only fixes the bucket
  boundaries of an already-causal input series.
- **Forward return, headline horizon:** **12h (144 bars)**, `entry_lag=1` (guard-enforced minimum)
  — the same headline horizon `cell_C1.4`'s own sub-claim text specifies ("12h horizon"), since
  C1.5 exists specifically to characterize the *shape* of the effect C1.4 already measured at that
  horizon, not to open a new, unregistered horizon choice. **6h and 24h** (the other two horizons
  `cell_C1.1` already tested for existence) are run and reported as **robustness only, no headline
  number attached** — consistent with how `cell_C3.6` treated its own 24h/48h rows.
- **Window:** explore only, `SUBCLAIMS.md`'s fixed boundary, **2020-09-01 → 2022-12-31** (i.e.
  `index < 2023-01-01 UTC`).

## Models compared (at the headline 12h horizon, and as robustness at 6h/24h)

1. **Linear-in-z:** OLS of forward return on the continuous 7d-z (`fwd = a + b*z`). R² reported is
   the squared Pearson correlation between z and forward return (equivalent to simple-OLS R²).
2. **Decile-dummy (nonparametric):** one-way ANOVA-style fit — forward return regressed on 10
   decile indicator dummies (no continuous term), i.e. fitted value = that decile's own group mean.
   R² computed directly as `1 - (within-group SS / total SS)`.

No swept parameter is unique to this row beyond the horizon choice above (fixed grid, PIT rule
stated) and the decile-cut method (fixed to C1.4's own convention, stated above). The z-window,
alignment and explore-window boundary are inherited fixed choices from C1.1/C1.4, not swept here.

## Supported / refuted / inconclusive

- **Supported if:** at the headline 12h horizon, `R²_decile − R²_linear ≥ 0.10` (10 percentage
  points of additional variance explained by the flexible decile-dummy model over the linear term)
  **and** every one of the 10 decile buckets has **n ≥ 1,000** 5-minute bars at that horizon (a
  floor so a higher R² isn't just a few sparsely-populated, noisy bucket means overfitting the
  comparison) — matching `cell_C3.6`'s sparsity floor for the identical test design.
- **Refuted if:** at the headline 12h horizon, `R²_decile − R²_linear < 0.10` (verbatim sub-claim
  language: "decile dummy model does not beat linear-in-z by ≥10% variance explained").
- **Inconclusive if:** any of the 10 decile buckets at the 12h horizon has **n < 1,000** bars
  (bucket too sparse to trust its mean as a stable input to R²_decile), or fewer than 10 distinct
  decile labels are actually populated (quantile ties collapsing buckets) — in either case the
  decile-dummy side of the comparison is not trustworthy enough to decide the row, reported as
  inconclusive rather than forced into supported/refuted.

## Cost

Not applicable — this is a shape/functional-form check on R², not a P&L comparison. Per
`04-costs.md` §4b, economics belongs to C1.9, downstream and conditional on C1.4. No spread is
measured in this dataset regardless; any cost figure elsewhere in this claim's chain is an estimate,
per that same section — noted here for completeness even though this row makes no cost claim.
