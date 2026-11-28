# cell_C1.6 — rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C1.6`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C1.6 | C1 | stability | Split explore into 2020-09/2021-06/2022-03/2022-12 quarters; is the sign stable within explore itself, i.e. does the flip already start before confirm? | sign disagrees in ≥2 of 4 explore sub-periods (pre-registered threshold) | `count_long_short_ratio`, `o/h/l/c` | C1.4 |

Belongs to claim **C1 — Retail-crowd fade** (`CLAIMS.md`): an extreme `count_long_short_ratio`
predicts a reversal of BTC's perp return over 6-24h. `CLAIMS.md` already records that this exact
effect **inverted sign on VAL** (2023-03-25 → 2023-11-30, outside this run). C1.6 asks whether that
instability is visible *already*, inside explore, before confirm even opens — i.e. whether C1.4's
+44.67bp / t=2.14 (thin-margin, per `cell_C1.4_report.md`) is a stable era-by-era effect or an
average that is propped up by one or two lucky sub-periods while others already disagree in sign.

## Named test and menu row

Menu: `skills/14c-eda.md`, floor question **#8 "Stability — era by era, never pooled first"**
(monotone decay = crowded; alternating = noise; flat or strongest-recent = survives). This is the
first stability row written for C1, so there is no prior era convention to match — the era
boundaries are fixed here, from the sub-claim's own literal wording, before any code runs.

## Construction (point-in-time)

**Reuses C1.4's exact effect construction unchanged** (same z-score, same static quintile cut, same
forward return, same non-overlapping decision sample) so that C1.6 reads C1.4's own effect era by
era rather than building a new, not-directly-comparable statistic:

- **Load:** `G.panel("btcusdt", RUN, CELL, cols=["count_long_short_ratio","o","h","l","c"],
  with_funding=False)`.
- **7-day trailing causal z-score** of raw `count_long_short_ratio`: rolling window 2016 bars
  (7 days at 5-min bars), `min_periods=288` (1 day warm-up floor), inclusive of bar t. Identical to
  `cell_C1.4.py`'s construction — the C1 PIT table fixes this lookback at 7 days, not swept here.
- **Explore window:** `index < 2023-01-01 UTC` (2020-09-01 → 2022-12-31 inclusive), same boundary as
  every other C1 row.
- **Forward return:** `G.forward_return(df, "bar_close","bar_close", 144, RUN, CELL, entry_lag=1)` —
  144 bars = 12h, the same horizon C1.4 tested "the effect" at. No other horizon is tested here;
  C1.6 is a stability check on C1.4's own specific result, not a fresh sweep.
- **Quintile cut:** static, computed **once from the full explore-window distribution** of the z-score
  (`pd.qcut(z, 5)`) — identical to C1.4's design choice, reused unchanged here so Q1/Q5 mean the same
  thing in every era (a genuinely apples-to-apples era-by-era read of one fixed effect, not four
  separately-re-cut quantile splits that could manufacture or hide instability by shifting the
  boundary itself).
- **Non-overlapping decision sample:** identical to C1.4 — one observation per 144-bar (12h) window,
  stepped from the first valid index in the usable (z & fwd both present) explore frame. This
  reproduces C1.4's n=1,656 (329 in Q1, 329 in Q5) before any era split is applied.
- **Fade spread, same sign convention as C1.4:** `spread = mean(fwd_12h | Q1) - mean(fwd_12h | Q5)`
  (long low-z / most net-short crowd, short high-z / most net-long crowd). C1.4 found this **positive**
  (+44.67bp) over the whole explore window — that is the reference sign C1.6 checks for stability.

## Era boundaries — literal reading of the sub-claim's own dates, fixed before running

The sub-claim names four dates: **2020-09, 2021-06, 2022-03, 2022-12**. These are used as the
**start** of each of the four sub-periods, with the next named date (or explore's own end) as the
exclusive upper bound — the only reading that uses all four dates as given without inventing new
ones or silently re-centering them into equal calendar quarters (which the dates themselves are not:
they are 9 months apart for the first three gaps, and then only 1 month to explore's end):

| era | start (inclusive) | end (exclusive) | approx. length |
|---|---|---|---|
| A | 2020-09-01 | 2021-06-01 | ~9 months |
| B | 2021-06-01 | 2022-03-01 | ~9 months |
| C | 2022-03-01 | 2022-12-01 | ~9 months |
| D | 2022-12-01 | 2023-01-01 (= explore end) | ~1 month |

Era D is deliberately thin **by construction of the sub-claim's own chosen boundary**, not an
analyst choice — it isolates December 2022, the last data point before confirm opens (per
`SUBCLAIMS.md`'s explore/confirm-boundary note that "Dec's partial recovery is the last data point
before confirm opens"), which is exactly the sub-period most likely to show an early flip if one is
starting. Its thinness is flagged as a power caveat below, not smoothed over.

Each non-overlapping decision-sample row is assigned to exactly one era by its own timestamp.

## Statistics computed, per era and pooled

For each era: n(Q1), n(Q5), mean fwd_12h in Q1 and Q5 (bp), fade spread (Q1−Q5, bp), sign of that
spread, Welch t-stat (context, not the deciding statistic — the deciding statistic is the **sign**,
per the sub-claim's own falsification wording). As a secondary, non-headline cross-check (per the
skill's era-by-era, decay-vs-alternating framing), the era's raw Spearman IC (z vs fwd_12h, on the
same non-overlapping rows) is also reported, to see whether any sign flip is a clean monotone decay,
alternation, or a flat continuation — descriptive only, does not change the verdict.

## Supported / refuted / inconclusive — each with a number, fixed now

- **Supported if:** the fade-spread sign **disagrees with C1.4's overall-explore sign (positive) in
  at most 1 of the 4 eras** — the strict complement of the falsification bar below.
- **Refuted if:** the fade-spread sign disagrees with the overall-explore positive sign in **≥2 of
  the 4 eras** (verbatim from `SUBCLAIMS.md`).
- **Inconclusive if:** **2 or more of the 4 eras have fewer than 15 non-overlapping observations
  combined (n(Q1)+n(Q5) < 15)** — too thin in more than one era to assign a trustworthy sign to it at
  all, which would make a mechanical "≥2 of 4 disagree" count a report on noise rather than on
  stability. This floor is fixed now, before running, precisely because era D (December 2022 only,
  ~1/28th of explore's duration) is known in advance to be the thinnest slice and is exactly the era
  the sub-claim most wants read correctly — a single thin era failing the floor is disclosed as a
  caveat on that era specifically but does not by itself make the whole row inconclusive; two or more
  thin eras would.

No swept parameter belongs to this row — z-lookback (7d) and quintile-cut method are both inherited
unchanged from C1.4, per the C1 PIT table and C1.4's own rule file.
