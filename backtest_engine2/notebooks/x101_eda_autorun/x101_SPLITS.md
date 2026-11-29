# x101_SPLITS — the internal EXPLORE / CONFIRM split inside TRAIN

**Declared 2026-09-14, in the Step-1 restart invocation. Never revised after this date.** If a later
invocation needs a different split, it writes a NEW file with a new name and logs why in `ATTEMPTS.md`;
this one stays as written.

## What this split lives inside

TRAIN only: **2017-08-18 → 2023-03-19** (`notebooks/x099_prob_ev_btc/SPLITS.md` rule 1). Nothing in this
file refers to, or makes room for, any date after 2023-03-19. VAL, TEST, SEALED and the embargo gaps
between them are not part of this run.

## What it was set from: coverage counts only

At the time of writing, **no forward return has been measured conditional on any predictor in this run.**
Earlier cells measured:
- existence and coverage (cells 01, 05);
- how often a forward mid is *available*, and its unconditional scale (cells 02, 03);
- contemporaneous and trailing return distributions by coverage set (cell 04);
- which instrument each file is (cell 06);
- the correlation between the two positioning legs (cell 07).

Every input below is a count of available hours. None is a return.

| input | source | what it says |
|---|---|---|
| G usable hours per calendar quarter (both legs present) | cell_07 (`cell_07_report.md`, quarter table) | 2020Q3 719 · Q4 2,208 · 2021Q1 2,153 · Q2 2,173 · Q3 2,208 · Q4 2,175 · 2022Q1 23 · Q2 672 · Q3 1 · Q4 416 · 2023Q1 1,872 |
| top-trader column per month | cell_05 (`DATA_ADDED.md` §2) | 2022 is 12.73% present, concentrated in 2022-06 (79%) and 2022-12 (56%) |
| retail column (`count_long_short_ratio`) | cells 01/05 | present throughout 2020-09-01 → 2023-03-19, except 2022-01-15; 267,339 of 267,840 five-minute stamps (99.81%) |
| taker column (`sum_taker_long_short_vol_ratio`) | cell_05 | blank 2022-01 → 2022-04 |
| perp klines | cell_06 | every minute from 2020-01-01 to 2023-03-19 is present |
| spot klines | cells 04/06 | 2017-08-17 onward, with 2,348 real minute gaps from 2020 to 2023 |

## The rule

**Calendar-quarter parity.**

| slice | quarters |
|---|---|
| **EXPLORE** | Q1 (Jan–Mar) and Q3 (Jul–Sep) of every year |
| **CONFIRM** | Q2 (Apr–Jun) and Q4 (Oct–Dec) of every year |

Equivalently, let q = 4·year + (quarter − 1). If q is even the quarter is EXPLORE; if q is odd it is CONFIRM.

**Why this parity rather than the reverse.** It is decided by coverage alone. CONFIRM carries the
verdict, so it gets the parity with more hours on the scarcest candidate series (G). It must also
contain at least 3 quarters with at least 300 hours each, so the decay-first gate can read eras inside it.

| series | EXPLORE | CONFIRM | populated quarters (≥300 h) E / C |
|---|---|---|---|
| G (both legs), from cell_07 counts | **6,976 h** (47.7%) | **7,644 h** (52.3%) | 4 / 5 |
| retail leg / perp, calendar hours 2020-09-01 → 2023-03-19 | 11,328 h (50.8%) | 10,992 h (49.2%) | 6 / 5 |
| spot, calendar days 2017-08-18 → 2023-03-19 | 1,033 d (50.6%) | 1,007 d (49.4%) | 12 / 11 |

(E + C spot days = 2,040 = the TRAIN length in `SPLITS.md`. The retail and perp row is counted in calendar
hours; the realised retail loss is 0.19% of stamps and is spread evenly.)

The reverse parity would put 7,644 G hours in EXPLORE and 6,976 in CONFIRM. It was rejected on the
criterion above. That is the only choice that was made.

## Purge and embargo at every quarter boundary

A sample stamped at time t in quarter Q, with a forward label covering [t, t+h], belongs to Q's slice
**only if both of these hold**:

1. **Purge:** t + h ≤ the end of Q. No label may reach into the next quarter, which belongs to the other
   slice. This is horizon-specific: a 24h label loses the last 24h of every quarter.
2. **Embargo:** t ≥ the start of Q + 24h. The first day of every quarter is dropped from both slices, so
   an autocorrelated state that started in the previous quarter's slice does not carry across the
   boundary.

A **feature's lookback may reach across a boundary** into the other slice. It reads predictor data and
past prices only, and no outcome that is being scored. What may not cross a boundary is a **label**.

## How the slices are used

1. **Every forward-return test runs on EXPLORE first.** Parameters (horizon, lookback, z-window,
   threshold) are swept only on EXPLORE, and each has a point-in-time selection rule, as the runner
   definition requires.
2. **CONFIRM opens once per frozen specification.** A rule file written after the EXPLORE result
   freezes the claim, sign, horizon or PIT rule, the grid and the decision rule. CONFIRM then runs
   that rule exactly once.
   - In CONFIRM, a PIT mechanism may use any data strictly before t, from either slice. That is what
     running live looks like.
   - What is forbidden is choosing the mechanism, the grid or the rule after any CONFIRM outcome has
     been seen.
3. **An idea born on EXPLORE is confirmed on CONFIRM and never on EXPLORE.** An idea born on CONFIRM
   (for example, noticed while running a confirmation) has no untouched slice left inside TRAIN. It is
   recorded as a future-hunt candidate and is not tested in this run.
4. **Every CONFIRM look is its own row in `ATTEMPTS.md`, marked `CONFIRM`.** A running count is kept in
   `BELIEFS.md`. A confirmation that fails is not re-run with a changed rule.
5. **Descriptive and existence cells** (coverage, what a column is, relations between predictors) may
   run on all of TRAIN, as cells 01–07 did. They score no forward return.

## What this split does NOT cure (stated so nobody reads more into it)

- **It is fresh relative to this run, not relative to the programme.** Earlier studies of this exact
  data fitted features on all of TRAIN.
  - `SPLITS.md`'s VAL-crossing section names one of those features: `retail_ls z7`.
  - The batch tracker's #045 and #046 used Binance positioning and funding from 2020-09 onward.
  - A claim those studies selected will look good on CONFIRM partly because it was selected on data
    that includes CONFIRM. `BELIEFS.md` flags every claim this touches.
- **The state bias found in cell_04 (C19) is split between the slices, not removed.** Almost all of
  G's 2022 hours (the bear market) fall in CONFIRM: 1,088 of 1,112 are in 2022Q2 and Q4. EXPLORE's G
  hours are mostly 2020H2, 2021 and 2023Q1. So for G, CONFIRM tests a partly different market state
  from EXPLORE. That makes it a harder test, and it is also a confound.
- **Quarter-of-year is confounded with the slice.** Q1 and Q3 always explore; Q2 and Q4 always confirm.
  Any quarter-of-year seasonality would look like an explore-versus-confirm difference. I judge this
  immaterial for hour-to-day signals and note it here.
- **The taker column's 2022-01 → 2022-04 blank** falls in EXPLORE for Jan–Mar and in CONFIRM for April.
  A taker claim that uses the perp klines' `taker_buy_base` instead has no blank.
