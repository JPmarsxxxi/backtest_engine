# cell_C1.3 — rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C1.3`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C1.3 | C1 | assumption | Retail accounts are actually "structurally slow to reposition" — check the day-over-day autocorrelation of the raw ratio (not its z-score) is high (i.e. it's a slow-moving stock, consistent with the mechanism) | 1-day autocorrelation of raw `count_long_short_ratio` < 0.5 (i.e. it's not slow-moving, undermining the mechanism's premise) | `count_long_short_ratio` | - |

Belongs to claim **C1 — Retail-crowd fade** (`CLAIMS.md`): an extreme `count_long_short_ratio`
(all-account headcount, BTC) predicts a **reversal** of the perp's return over the next 6-24h,
because the headcount ratio is dominated by many small accounts that are **structurally slow to
reposition** — when the ratio reaches an extreme, those accounts are already maximally tilted with
no incremental buying/selling power left, so the marginal price-setting flow must come from the
other side. C1.3 is the one row that tests this premise directly, on its own terms, before any
effect test (C1.4) or shape test (C1.5) is read as evidence for *why* a reversal (if any) happens.

## Named test and where it comes from

Menu: `skills/14c-eda.md`, floor question **#2 "Assumption"** ("what does the claim's story take for
granted? Test that directly — a mechanism resting on something that isn't true here"). This is
squarely on-menu as a floor question, but the specific **tool** is borrowed, same as `cell_C2.2`
already did on the sibling column: the Step-2 tool table files autocorrelation under **"X has long
memory / momentum"** (ACF/PACF), written for a *return*-type series tested for predictability, not
for a raw positioning-ratio *level* tested for whether it is a slow-moving stock. I am reusing that
row's tool (lag-1-calendar-day autocorrelation) and pointing it at the assumption floor question
instead of the momentum one the table names. `cell_C2.2_rule.md` (written for
`sum_toptrader_long_short_ratio`, the impostor floor question on that column) already references this
exact construction as "the same test design already used in this run's C1.3 row" — this file is that
row, and the two share a method but test opposite things: C2.2 asks "is this column real signal or
noise" (low bar, 0.3); C1.3 asks "is this column a genuinely slow-moving stock, as the mechanism
requires" (higher bar, 0.5 — the threshold the sub-claim itself names).

**Test:** time-based (calendar) 1-day lag Pearson autocorrelation of the raw (non-z-scored) level of
`count_long_short_ratio`, BTC, computed only on **covered bars** — bars where both the bar itself and
the bar exactly 1 calendar day earlier have a non-null raw value. Construction: shift the raw series'
index forward by exactly 1 day (`pd.Timedelta(days=1)`), reindex onto the original 5-minute grid (the
grid is regular enough — 99.94% of bar-to-bar gaps are exactly 5 minutes per `DATA_CARD.md` §1 — that
a 1-day shift lands on the correct same-grid timestamp), then Pearson-correlate the raw level against
this lag-1-day series, dropping any bar where either side is null (pairwise-complete case).

## Universe / window

BTC only — the claim itself is written on BTC (`CLAIMS.md`: "all-account headcount, BTC"); ETH
replication of C1 is a separate row (C1.8), not this one. Explore only, matching the run-wide
boundary fixed once in `SUBCLAIMS.md`: **2020-09-01 → 2022-12-31 inclusive** (`EXPLORE_END` = 2023-01-01,
exclusive upper bound — the corrected convention already used by `cell_C1.4.py` and `cell_C2.1.py`,
so 2022-12-31 is not silently dropped).

`count_long_short_ratio` has **no** analog to the top-trader 2022 blackout — it is 97.85% covered in
BTC discovery overall (`DATA_CARD.md` §1) — so unlike C2.2 this row is not expected to run into a
coverage-driven power problem, but the monthly view is still produced (see Plot below) so a reader
can see that directly rather than take it on faith.

## Point-in-time rule for the swept parameter

C1's own pre-registered PIT sweep (`SUBCLAIMS.md` PIT table) is the **z-score lookback** (1d/3d/7d/14d,
fixed at 7 days), which does not apply to this row — C1.3 tests the raw level's own serial
correlation, not any z-scored or lookback-windowed transform of it. The parameter this cell sweeps is
the **autocorrelation lag itself**, which has no dedicated PIT row because `SUBCLAIMS.md`'s own
falsification text names the lag explicitly ("day-over-day … 1-day autocorrelation"). There is no
discretion to pre-register a grid over for the headline number.

- **Full grid run (context, not headline):** 1 day (headline, fixed by the sub-claim's own wording),
  plus 3 days and 7 days as robustness/context, so a reader can see whether persistence decays quickly
  or slowly past the one lag the rule is written on. Neither 3d nor 7d can move the verdict.
- **Point-in-time pick:** 1 day — not a discretionary choice; it is the value written into
  `SUBCLAIMS.md`'s falsification condition itself.
- **min-pair floor:** the number of valid (non-null, non-null) pairs at the 1-day lag must be **≥500**
  for the correlation to be read at all — same n-floor convention already used at C2.1/C2.2/C2.5,
  applied here for the identical reason (a technically-computable correlation on too few pairs is not
  trustworthy, even though this column is not expected to hit that floor given its coverage).

## Decision rule — pre-committed, each with a number

- **Supported if:** 1-day autocorrelation of raw `count_long_short_ratio` on covered bars is
  **≥ 0.5**, AND the number of valid lag-pairs is **≥ 500** (i.e. the complement of the sub-claim's own
  falsification condition, with the same n-floor convention this run already applies elsewhere).
- **Refuted if:** 1-day autocorrelation is **< 0.5** (`SUBCLAIMS.md`'s falsification condition, copied
  verbatim) with ≥500 valid pairs available to compute it.
- **Inconclusive if:** valid lag-pairs **< 500**, regardless of the computed correlation — not expected
  given 97.85% BTC coverage, but stated as the fallback per `14c-eda.md`'s requirement that every cell
  pre-commit an inconclusive branch too.

## What "covered bars" means precisely

A bar qualifies for the lag-pair sample if: (a) raw `count_long_short_ratio` is non-null at that bar,
and (b) raw `count_long_short_ratio` is non-null at the bar exactly 1 calendar day earlier (same
5-minute grid slot). The formal count of raw non-null bars and of valid lag-1-day pairs inside explore
is reported directly.

## Cost

Not applicable — this is a data-quality/premise gate on one column's serial structure (does the raw
level behave like a slow-moving stock), not an effect or P&L test. No cost comparison required at this
row, same treatment as `cell_C2.2_report.md` and `cell_C4.1_report.md`.

## Plot

One plot, saved to `plots/`: (1) the ACF of raw `count_long_short_ratio` at lags 1/3/7 days (bar
chart) against the 0.5 supported/refuted line, and (2) a monthly-resolution view of the 1-day-lag
correlation computed across explore, so a reader can see whether the pooled number is stable across
the window or concentrated in a few months. Titled with the takeaway and the number.
