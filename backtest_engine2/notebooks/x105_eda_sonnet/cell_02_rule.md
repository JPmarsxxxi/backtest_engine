# cell_02 rule — C3.12 timeliness

**Sub-claim (added row, not floor):** `t` marks the moment each of the 3 ratio legs
(`count_long_short_ratio`, `count_toptrader_long_short_ratio`, `sum_toptrader_long_short_ratio`) was
genuinely knowable — not a coarser-cadence snapshot forward-filled and relabelled onto a 5-min grid.
No price/return needed (per decomposition report); ratio columns + own timestamps only, EXPLORE only.

**Test — off-menu**, adapted from two 14c menu rows: "run-length of clipped bars" (outlier-detection
row) applied to exact-value duplication instead of clipping, plus ACF (long-memory row) applied to a
duplicate indicator instead of levels. Tests C3.12 directly: real ~continuous data refreshed every 5
min should almost never repeat a float bit-for-bit; a hidden coarser true cadence disguised at 5-min
timestamps would repeat in runs with a periodic signature.

Per column, on EXPLORE, native 5-min bars:
1. `dup_rate` = % of consecutive non-null pairs with `value_t == value_{t-1}` exactly.
2. Run-length of consecutive exact duplicates: median, p90, max; % of bars inside a run ≥3 (≥15 min
   stale) and ≥12 (≥60 min stale).
3. Autocorrelation of the binary is-duplicate indicator at lag 12 (1h) and lag 288 (1d) — fixed ex
   ante from calendar units, not swept or chosen post-hoc.

**Parameter statement:** no sweep. The two ACF lags (12, 288) are fixed before running from calendar
units, not tuned on the result.

## Decision thresholds (pre-committed, not revised after seeing output)

- **SUPPORTED**: `dup_rate` < 10% **and** % of bars in runs ≥12 < 2%, **for all three columns**.
  Genuine near-continuous refresh; occasional exact ties are noise, not systematic staleness.
- **REFUTED**: (`dup_rate` ≥ 40% **or** % of bars in runs ≥12 ≥ 20%) **for at least one column**,
  **and** autocorr(is-duplicate, lag=12) ≥ 0.3 on that column — a periodic hourly-or-coarser update
  pattern hidden at 5-min granularity: the true refresh moment is not the labelled `t`, and a fixed
  `entry_lag` cannot fix an unknown, time-varying stale window.
- **INCONCLUSIVE**: anything between (elevated but non-periodic duplication, or columns disagree).

## Pre-committed likelihood ratios

C3.12 is a **data-quality gate on the instrument**, not direct evidence on C3's economic mechanism —
LR on P(C3) itself ≈ 1.0 either way.
- If **REFUTED**: downstream EXPLORE cells (C3.2 onward) proceed but every IC/effect number from here
  is flagged as needing a lag correction not yet built; do not treat later "supported" verdicts as
  full-strength tier-1 until re-examined with lag accounted for.
- If **SUPPORTED**: removes a standing uncertainty discount — later cells may take the native 5-min
  timestamp and a 1-bar `entry_lag` at face value, tier-1 fresh measurement, no further caveat needed.
