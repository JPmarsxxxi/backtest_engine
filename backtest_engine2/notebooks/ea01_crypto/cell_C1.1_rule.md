# cell_C1.1 — rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C1.1`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C1.1 | C1 | existence | Raw Spearman IC between `count_long_short_ratio` z (7d) and forward return exists on explore, BTC, at the three horizons already logged | \|IC\| < 0.03 at all of 6h/12h/24h on explore, OR sign disagrees with `alpha_log.md:81`'s TRAIN sign at all three | `count_long_short_ratio`, `o/h/l/c` | - |

Belongs to claim **C1 — Retail-crowd fade** (`CLAIMS.md`): an extreme `count_long_short_ratio`
(all-account headcount, BTC) predicts a **reversal** of the perp's return over the next 6-24h,
because the headcount ratio is dominated by many small, structurally slow-to-reposition accounts;
at an extreme they are maximally tilted with no incremental buying/selling power left, so the
marginal price-setting flow must come from the other side.

## Falsifier fit-check (per this run's known copy-paste defect on a different row)

I checked whether this row's `falsified if` text actually matches its own sub-claim, per the
instruction that another row in this table was found to have a mismatched, copy-pasted falsifier.
**This row fits.** `alpha_log.md:81` reads:

> "IC (Spearman, non-overlapping): **6h −0.0727 (t −4.38) · 12h −0.0874 (t −3.72) · 24h −0.0573**.
> Sign consistent across all windows and horizons tested."

This is exactly the "three horizons already logged" the sub-claim text refers to (6h/12h/24h,
TRAIN = this run's own discovery/explore window), and the sign at all three is **negative** (high
ratio -> negative forward return, i.e. fade). The falsifier's two clauses (|IC|<0.03 at all three,
OR sign disagreement with this specific negative TRAIN sign at all three) are internally consistent
with the sub-claim being tested. No reinterpretation needed; proceeding as written.

## Named test and menu row

Menu: `skills/14c-eda.md`, floor question **#1 Existence** ("does the input exist, vary, and have
enough usable coverage... before cells are spent on it") combined with the "X predicts forward Y"
tool row (IC — Pearson/Spearman — at multiple horizons). This is the first (existence) sub-claim of
the C1 decomposition, on-menu, not off-menu, and structurally the same design as `cell_C3.1` (C3's
own existence row) — same tool, different column/coin/horizon set, kept consistent with that
precedent for comparability across the run.

## Construction (point-in-time)

- **Load:** `G.panel("btcusdt", RUN, CELL, cols=["count_long_short_ratio", "o", "h", "l", "c"],
  with_funding=False)` — guard-clipped to discovery, tz-normalised, `c` renamed `bar_close`.
- **7-day trailing causal z-score (pre-registered lookback, not swept here):** `SUBCLAIMS.md`'s C1
  PIT-rule table fixes the swept z-lookback parameter at **7 days**, "computed as a trailing causal
  window ending at bar t" (`alpha_log.md:76`'s own prior choice). 7 days at 5-minute bars = 2016
  bars. Rolling mean/std of the raw `count_long_short_ratio` over a trailing 2016-bar window,
  inclusive of bar t (the ratio at t is known at t; only the forward return needs the lag, enforced
  separately by `entry_lag`). `min_periods=288` (1 day) is the warm-up floor, matching `cell_C1.4`'s
  identical construction — not a second swept parameter, just how early in explore the z series can
  start emitting values. Other lookbacks (1d/3d/14d) are **not** run in this cell: per the PIT table
  they are explore-only robustness that "do not produce a headline number" — only 7d does, and this
  row asks for exactly that one number, not a sweep.
- **Alignment:** none needed beyond the rolling window itself — the ratio and the panel share the
  same 5-minute index already (`G.panel` returns one aligned frame).
- **Forward return:** `G.forward_return(df, "bar_close", "bar_close", horizon, RUN, CELL,
  entry_lag=1)` at horizon = 72 bars (6h), 144 bars (12h), 288 bars (24h) of the 5-minute grid —
  the exact three horizons `alpha_log.md:81` logged. `entry_lag=1` is the guard's enforced minimum
  (never trade on the same bar a ratio is stamped at, per `DATA_CARD.md`'s open/close trap).
- **Window:** explore only, `SUBCLAIMS.md`'s fixed boundary, **2020-09-01 -> 2022-12-31** (i.e.
  `index < 2023-01-01 UTC`).
- **Statistic:** raw Spearman correlation (`scipy.stats.spearmanr`, dropping rows with either input
  NaN) between the 7d-z ratio series and each forward-return horizon, computed on **all**
  overlapping 5-minute bars in explore — same convention as `cell_C3.1` (this row asks only whether
  IC magnitude/sign clears the stated bar on the full distribution, not a non-overlapping t-stat;
  that finer-grained portfolio-magnitude question is C1.4, already run and supported). A
  large-n naive t is reported alongside for context only, flagged as not part of this row's decision
  rule (overlapping 5-minute windows over 6-24h horizons are heavily autocorrelated; the |IC|>=0.03
  bar exists precisely to avoid the large-n significance trap).

No swept parameter belongs to this row beyond the fixed 7-day z-lookback above — C1's PIT table
reserves lookback-sweeping as an explore-only robustness side-note, not something this existence row
itself needs to run to answer its own question (three fixed, pre-named horizons, one fixed
pre-registered z-window).

## Supported / refuted / inconclusive

- **Supported if:** `|IC| >= 0.03` at **at least one** of 6h/12h/24h on explore, **and** that IC's
  sign matches `alpha_log.md:81`'s TRAIN sign (negative) — the complement of the two-part falsifier.
- **Refuted if:** `|IC| < 0.03` at **all three** horizons on explore, **OR** the sign disagrees with
  `alpha_log.md:81`'s negative TRAIN sign at **all three** horizons (verbatim, both clauses, from the
  sub-claim's own falsified-if language — either one being true on its own is sufficient to refute).
- **Inconclusive:** not applicable as a separate bucket — the rule as written is binary given the
  data (funding-style coverage gaps do not apply to `count_long_short_ratio`, which is 97.85%
  covered in BTC discovery per `DATA_CARD.md` §1, so a usable sample is not in doubt). If the
  post-join usable row count collapses well below the count-column's own coverage would suggest, that
  will be reported as a caveat next to the verdict, not as a separate inconclusive bucket.
