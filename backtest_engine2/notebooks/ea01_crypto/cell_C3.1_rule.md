# cell_C3.1 — rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C3.1`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C3.1 | C3 | existence | Raw Spearman IC between `funding` (BTC, causal expanding z) and forward BTC perp return exists at 8h/24h/48h on explore | \|IC\| < 0.03 at all three horizons on explore | `funding`, `o/h/l/c` | - |

Belongs to claim **C3 — Funding-extremity reversal** (`CLAIMS.md`): a deeply positive/negative
`funding` (8-hourly, BTC) predicts reversal of the BTC perp's return over the next 8–48h, because
funding is a real, repeatedly-charged cash cost that forces over-levered longs (or shorts) to close,
removing the marginal buyer/seller.

## Named test and menu row

Menu: `skills/14c-eda.md`, floor question **#1 Existence** ("does the input exist, vary, and have
enough usable coverage... before cells are spent on it") combined with the "X predicts forward Y"
tool row (IC — Pearson/Spearman — at multiple horizons). This is the first (existence) sub-claim of
the C3 decomposition, on-menu, not off-menu.

## Construction (point-in-time)

- **Funding z-score:** loaded raw via `G.load("funding", "btcusdt", RUN, CELL, cols=["funding"])`
  (8-hourly, clipped to discovery, i.e. strictly before the 2023-03-20 seal). Z-scored with an
  **expanding** mean/std computed print-by-print, using only that print and everything published
  before it (no lookahead) — this is `SUBCLAIMS.md`'s pre-registered PIT rule for C3's swept
  z-construction parameter ("computed as an expanding z-score", threshold itself is a separate,
  non-swept-here design choice — C3.1 only needs the sign/existence of IC, not a threshold).
  `min_periods=90` (~30 days at 3 prints/day) is applied before the first z is emitted, to avoid a
  degenerate early-sample std; this drops the first ~30 days of explore from the z series, not from
  the return series.
- **Alignment to the 5-minute BTC panel:** the 8-hourly z series is reindexed onto the BTC 5-minute
  bar-open index with `ffill` — the last **published** value only, exactly the alignment
  `guard.panel(with_funding=True)` performs internally for the raw column (`DATA_CARD.md` §3: "a join
  forward-fills a stale value for up to 480 minutes" — stated here, not skipped).
- **Forward return:** `G.forward_return(df, "bar_close", "bar_close", horizon, RUN, CELL,
  entry_lag=1)` at horizon = 96 bars (8h), 288 bars (24h), 576 bars (48h) of the 5-minute grid.
  `entry_lag=1` is the guard's enforced minimum (never trade on the same bar a ratio is stamped at).
- **Window:** explore only, per `SUBCLAIMS.md`'s fixed boundary — **2020-09-01 → 2022-12-31**. The
  BTC panel is loaded via `G.panel("btcusdt", RUN, CELL, cols=["c"])` (discovery-clipped already by
  the guard) and then further sliced to `index < 2023-01-01 UTC`.
- **Statistic:** raw Spearman correlation (`scipy.stats.spearmanr`, dropping rows with either input
  NaN) between the z-funding series and each forward-return horizon, computed on **all** overlapping
  5-minute bars in explore (this row asks only whether IC magnitude clears a threshold, not whether a
  non-overlapping t-stat clears significance — that finer-grained stability/economics question is
  C3.5/C3.7/C3.9, not this row). A Newey-West-style effective-t is reported alongside for context
  only, flagged as not part of this row's decision rule.

No swept parameter belongs to this row specifically — the z-construction is fixed by the table above
(expanding, not a swept threshold), and there is nothing else to sweep for an existence check at
three fixed, pre-named horizons.

## Supported / refuted / inconclusive

- **Supported if:** `|IC| >= 0.03` at **at least one** of 8h/24h/48h on explore (the row's own
  falsification bar is the complement of this).
- **Refuted if:** `|IC| < 0.03` at **all three** horizons on explore (verbatim from the sub-claim's
  own falsified-if language).
- **Inconclusive:** not applicable here — the rule as written is binary (refuted iff all three fail
  the bar) and cannot land outside "supported" or "refuted" given the |IC| stated is always
  computable on this data (no coverage gate blocks it — funding has no comparable gap per
  `DATA_CARD.md` §3). If the coverage-matched sample after the join is not large enough to trust
  (e.g. explore usable rows collapse well below the whole-window row count), that will be reported
  as a caveat next to the verdict, not as a separate "inconclusive" bucket.
