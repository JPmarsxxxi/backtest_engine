# cell_01 — pre-committed decision rule

**Written BEFORE cell_01.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**C1** — *The retail-vs-top-trader positioning gap is a well-defined, non-degenerate series with
enough usable TRAIN coverage to test the claim at all, and the two legs are not near-duplicates of
each other (so that the gap carries information beyond either leg alone).*

## Why it matters to the hypothesis

C1 is the load-bearing floor. If `sum_toptrader_long_short_ratio` is blank across most of TRAIN, or
if the two ratios track each other one-for-one so the difference is only measurement noise, then
every downstream sub-claim (C2-C8) is being measured on a sample or a quantity that cannot support
it. Nothing survives C1's failure; the whole claim would have to be re-aimed at a different pair of
series.

## Definitions pre-committed here (used by every later cell)

- **Primary gap**: `G_t = log(count_long_short_ratio_t) - log(sum_toptrader_long_short_ratio_t)`.
  Log because the two legs are ratios on different natural scales; the log difference is scale-free
  and symmetric in sign. `G > 0` = retail leaning longer than top traders.
- **Secondary (descriptive only, NOT selected on outcome)**: raw difference
  `D_t = count_long_short_ratio_t - sum_toptrader_long_short_ratio_t`. Reported for shape only.
- **Sampling**: native 5-min grid, aggregated to hourly by taking the LAST 5-min observation at or
  before each hour stamp. No forward fill across gaps; a missing leg makes the hour unusable.
- **Knowability / lookahead**: the exchange stamp is treated as the END of the window it describes.
  Any *predictive* use in later cells lags `G` by one full 5-min bar before it meets a forward
  return. C1 makes no predictive use, but the convention is fixed here so C4 inherits it.
- **Window**: TRAIN only, `2017-08-18` -> `2023-03-19` inclusive. The metrics archive begins
  2020-09, so the effective window is 2020-09 -> 2023-03-19. The parquet is sliced to the TRAIN
  bound at read time and the realised range is printed and logged.

## Parameters

**No parameter is swept or selected in this cell.** The gap definition, the hourly aggregation, and
the split bound are all fixed above before running, and none of them is chosen by looking at an
outcome number. There is therefore no point-in-time selection rule to state and no headline number
picked from a sweep. Later cells that do sweep (C4's horizon) will carry their own PIT rule.

## Test

1. **Coverage census** — count of usable hourly bars in TRAIN (both legs non-null), by calendar
   month, for BTCUSDT and ETHUSDT.
2. **Degeneracy check** — Pearson and Spearman correlation between the two legs, `log(count_ls)` vs
   `log(sum_top_ls)`, on usable bars.
3. **Dispersion check** — distribution of `G`: IQR in log units, and the share of bars sitting on
   the single most common `G` value (a quantisation-dominance check).

## Decision rule

I will consider C1:

- **SUPPORTED** if ALL of:
  (a) BTCUSDT has **>= 8,000 usable hourly bars** inside TRAIN (the rough n needed to separate an
      IC of ~0.02 from zero, before any overlap penalty), AND
  (b) `|Spearman(log count_ls, log sum_top_ls)| < 0.90` — the legs are not near-duplicates, AND
  (c) `IQR(G) > 0.05` log units AND the modal `G` value holds **< 5%** of bars — the gap has real
      dispersion and is not pinned by publication rounding.

- **REFUTED** if ANY of:
  (a) BTCUSDT has **< 2,000 usable hourly bars** inside TRAIN, OR
  (b) `|Spearman(log count_ls, log sum_top_ls)| >= 0.95`, OR
  (c) `IQR(G) <= 0.02` log units OR the modal `G` value holds **>= 15%** of bars.

- **INCONCLUSIVE** if the results fall between the supported and refuted bands on any criterion
  without tripping a refuted trigger (e.g. 2,000-8,000 usable bars, or Spearman in [0.90, 0.95)).

## What I expect

Given the hazards already flagged at Step 1 (top-trader legs blank for ~all of 2022), I expect
coverage to clear 8,000 hourly bars but to be split into two disjoint blocks either side of a 2022
hole, and I expect the two legs to be only loosely related (Spearman well under 0.9) because they
measure different populations by different units (accounts vs notional). If coverage lands between
2,000 and 8,000, C1 is inconclusive and the honest read is that TRAIN is too thin for the claim.
