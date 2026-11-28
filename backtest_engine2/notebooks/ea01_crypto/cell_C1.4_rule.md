# cell_C1.4 — rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C1.4`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C1.4 | C1 | the effect | 7d-z quintile portfolio (top vs bottom quintile, fade direction) forward return, 12h horizon, explore only | mean spread <5bp OR t<2 on explore | `count_long_short_ratio`, `o/h/l/c` | - |

Belongs to claim **C1 — Retail-crowd fade** (`CLAIMS.md`): an extreme `count_long_short_ratio`
(all-account headcount, BTC) predicts a **reversal** of the perp's return over the next 6-24h,
because the headcount ratio is dominated by many small, structurally slow-to-reposition accounts;
at an extreme they are maximally tilted with no incremental buying/selling power left, so the
marginal price-setting flow must come from the other side.

`CLAIMS.md` already logs this exact effect on TRAIN (this run's discovery window) at tier 3:
Spearman IC, non-overlapping, **12h -0.0874 (t -3.72)** — negative sign, i.e. high ratio (crowd
net-long) leads negative forward return. C1.4 restates this as a portfolio-sort magnitude/spread
test rather than a raw correlation, which is the row this decomposition asks for.

## Named test and menu row

Menu: `skills/14c-eda.md`. Floor question **#5 "The effect"** ("does X predict Y, at the stated
horizon, in the stated direction? — the actual test"). Tool-menu row **"X predicts forward Y"**
(IC at horizons) is the nearest listed tool, but this sub-claim asks for the **portfolio-sort /
quantile-spread** variant of that same test (top-vs-bottom bucket mean-return spread, the standard
finance-literature way to report an IC-type effect's *economic* magnitude in bp rather than only a
correlation coefficient) — closer to the **"X is monotone in Y"** menu row's quantile-sort
machinery, applied here specifically at the two extreme buckets (Q1 vs Q5) rather than across all
deciles (the full-decile monotonicity question is C1.5, not this row). This is on-menu by
combination of two listed rows, not off-menu.

## Construction (point-in-time)

- **Load:** `G.panel("btcusdt", RUN, CELL, cols=["count_long_short_ratio", "o", "h", "l", "c"],
  with_funding=False)` — guard-clipped to discovery, tz-normalised, `c` renamed `bar_close`.
- **7-day z-score (pre-registered lookback, not swept here):** `SUBCLAIMS.md`'s C1 PIT-rule table
  fixes the swept z-lookback parameter at **7 days**, "computed as a trailing causal window ending
  at bar t" (`alpha_log.md:76`'s own prior choice). 7 days at 5-minute bars = 2016 bars. Rolling
  mean/std of raw `count_long_short_ratio` over a trailing 2016-bar window, **inclusive of bar t**
  (the ratio at t is known at t; only the *forward return* needs the lag, enforced separately by
  `entry_lag`). `min_periods=288` (1 day) so the z series starts one day into discovery rather than
  requiring a full 7 days of warm-up before any observation is usable — this is a warm-up floor, not
  a second swept parameter. No other lookback (1d/3d/14d) is run in this cell; the sub-claim asks
  for 7d only, robustness sweep across lookbacks belongs to C1.1/other rows, not here.
- **Quintile cut (design choice this row must make; not covered by C1's PIT table, which only fixes
  the z-lookback):** quintile boundaries computed **once, from the full explore-window distribution**
  of the (already-causal, trailing) z-score — a standard portfolio-sort construction for measuring
  whether an effect exists and how large it is, not a live, expanding, real-time-computable trading
  threshold (that stricter bar is what C2's PIT rule requires for its tercile *signal*, because C2
  is testing a threshold a strategy would actually use; C1.4 is testing whether the effect exists at
  all, per floor question #5). Using a fixed explore-wide quantile cut does **not** leak forward
  return information — it only fixes the bucket boundaries of an already-causal input series — but it
  is flagged explicitly here as a design decision, not smuggled in.
- **Forward return:** `G.forward_return(df, "bar_close", "bar_close", 144, RUN, CELL, entry_lag=1)`
  — 144 bars = 12h at 5-minute bars (the row's stated horizon), `entry_lag=1` is the guard's enforced
  minimum (never trade on the same bar a ratio is stamped at, per `DATA_CARD.md`'s open/close trap).
- **Window:** explore only, `SUBCLAIMS.md`'s fixed boundary, **2020-09-01 -> 2022-12-31** (i.e.
  `index < 2023-01-01 UTC`).
- **Fade direction, defined before running:** the claim's mechanism and the already-logged TRAIN sign
  (`alpha_log.md:76-101`, negative IC) both say **high ratio (crowd net-long extreme) -> negative
  forward return; low ratio (crowd net-short extreme) -> positive forward return**. The fade
  portfolio is therefore defined as **long Q1 (lowest z) minus short Q5 (highest z)**:
  `spread = mean(fwd_ret | Q1) - mean(fwd_ret | Q5)`. A positive spread supports the claim's stated
  direction; this sign is fixed before the code runs, not chosen after seeing the result.
- **Statistic — overlapping vs non-overlapping, decided in advance:** forward 12h returns computed
  bar-by-bar (every 5 minutes) overlap by construction (each 12h window shares 143 of its 144 bars
  with its neighbour), which inflates any naive t-stat. `CLAIMS.md`'s own cited TRAIN evidence for
  C1 explicitly used **non-overlapping** IC. To stay comparable and to avoid reporting an inflated
  t-stat as the decision statistic, this cell reports **two numbers**:
  - the **full overlapping-sample** mean spread (descriptive, all bars, largest n) — informational
    context only, not the decision statistic, exactly as C3.1 treated its overlapping t-stat;
  - the **decision statistic**: mean spread and Welch's t-test (`scipy.stats.ttest_ind`,
    `equal_var=False`) computed on a **non-overlapping** sub-sample stepped every 144 bars (one
    observation per 12h window, starting at the first valid index after warm-up) — this is the
    number the supported/refuted call below is made on.

No swept parameter belongs to this row beyond the two already fixed above (7d z-lookback from the
C1 PIT table; quintile-cut method decided here in writing) — there is no grid to sweep for this
specific row.

## Supported / refuted / inconclusive

- **Supported if:** non-overlapping mean fade spread (Q1 - Q5) **>= 5bp AND t >= 2** — both legs of
  the stated bar, since "falsified if <5bp OR t<2" makes supported the strict complement (>=5bp AND
  t>=2).
- **Refuted if:** non-overlapping mean fade spread **< 5bp, OR** its t-stat **< 2** (verbatim from
  the sub-claim's own falsified-if language; either failure alone is enough to refute).
- **Inconclusive if:** the non-overlapping decision sample has fewer than 200 observations after
  warm-up and NaN-dropping (too few 12h non-overlapping windows in ~2.3 years of explore to trust a
  t-stat at all) — not expected given `count_long_short_ratio`'s 97.85% BTC coverage, but stated as
  the fallback so a low-power result is not silently reported as a clean refutation.
