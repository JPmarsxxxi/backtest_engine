# cell_C2.2 — pre-registered rule

## Sub-claim (copied verbatim from SUBCLAIMS.md, row C2.2)

> Divergence is not just noise in the sparser top-trader column — check that
> `sum_toptrader_long_short_ratio`'s raw level has genuine day-to-day persistence (autocorrelation)
> on the covered bars, not white noise dressed as signal

- **Claim family:** C2 — Smart-money / retail divergence (`CLAIMS.md`).
- **Floor question:** impostor (`14c-eda.md` decomposition-floor #3: "is this secretly something we
  already have for free ... the #045 artifacts — volatility clustering wearing a positioning label").
  Applied here to a different impostor than the usual one: not "is it secretly price/vol", but "is it
  secretly sparse-column white noise wearing a positioning label" — if `sum_toptrader_long_short_ratio`
  has no day-to-day persistence, C2.1's disagreement rate and C2.3's divergence rule are being built
  on a column that carries no real information between prints, only measurement noise re-randomizing
  every bar.
- **Columns:** `sum_toptrader_long_short_ratio` only (BTC). This is a standalone property of the one
  column — it is not the joint retail/top-trader coverage-matched object C2.1/C2.5 use.
- **Depends on:** none listed in `SUBCLAIMS.md` (parallel to C2.1, not downstream of it).
- **Universe / window:** BTC only, **explore** (2020-09-01 → 2022-12-31 inclusive), matching the
  explore/confirm boundary fixed once for this run (`SUBCLAIMS.md` top) and the corrected
  `EXPLORE_END` convention already used in `cell_C1.4.py` and `cell_C2.1.py` (2023-01-01 exclusive
  upper bound, so 2022-12-31 is not silently dropped — see `cell_C2.1_report.md`'s "December 2022
  correction"). ETH is out of scope for this row — ETH replication of the whole C2 divergence rule is
  C2.6's explicit job, and ETH's top-trader history is ~3 usable months in discovery
  (`DATA_CARD.md` §1), too short to say anything about *day-to-day* persistence on its own.

## Named test and where it comes from

Off-menu relative to `14c-eda.md`'s Step-2 tool table in the strict sense that the table's own
autocorrelation row is filed under **"X has long memory / momentum"** (ACF/PACF), which is written for
a *return*-type series being tested for predictability, not for a raw positioning-ratio *level* being
tested for whether it is a real, slow-moving stock versus i.i.d. noise on the bars where it is present.
I am borrowing that row's tool (lag-1-day autocorrelation, i.e. the ACF at lag = 1 calendar day) and
applying it to the **impostor** floor question instead of the "momentum" one the table was built for.
This is the same test design already used in this run's C1.3 row (autocorrelation of raw
`count_long_short_ratio`, testing C1's "structurally slow to reposition" assumption) — C2.2 reuses the
identical construction on the other column, for the opposite reason (ruling out noise, not confirming
a "slow crowd" story), which is why the falsification threshold (<0.3) is lower here than a
slow-moving-stock claim might set it: 0.3 is "not obviously white noise," not "moves as slowly as
retail's headcount ratio."

**Test:** time-based (calendar) 1-day lag autocorrelation of the raw (non-z-scored) level of
`sum_toptrader_long_short_ratio`, computed only on **covered bars** — bars where both the bar itself
and the bar exactly 1 calendar day earlier have a non-null raw value. Construction: shift the raw
series' index forward by exactly 1 day (`pd.Timedelta(days=1)`), reindex onto the original 5-minute
grid (the grid is regular enough — 99.94% of bar-to-bar gaps are exactly 5 minutes per `DATA_CARD.md`
§1 — that a 1-day shift lands on the correct same-grid timestamp), then Pearson-correlate the raw
level against this lag-1-day series, dropping any bar where either side is null (pairwise complete
case, matching `pandas.Series.autocorr`'s own missing-data handling). This is **not** the coverage-
matched joint object C2.1 built (that required both `count_long_short_ratio` and
`sum_toptrader_long_short_ratio` non-null); here only `sum_toptrader_long_short_ratio` needs to be
present at both ends of the lag.

## Point-in-time rule for the swept parameter

C2's own pre-registered PIT sweep (`SUBCLAIMS.md` PIT table) is the **divergence threshold**
(tercile/quartile split of the sign-disagreement variable), which does not apply to this row at all —
C2.2 tests neither a divergence threshold nor a z-score window; it tests the raw level's own serial
correlation. The one parameter this cell does sweep is the **lag itself**, which has no dedicated PIT
row in `SUBCLAIMS.md` because `SUBCLAIMS.md`'s own falsification text names the lag explicitly
("day-to-day … 1-day autocorrelation"). There is therefore no discretion to pre-register a grid over —
the sub-claim text itself fixes the lag at exactly 1 day.

- **Full grid run (context, not headline):** 1 day (headline, fixed by the sub-claim's own wording),
  plus 3 days and 7 days as robustness/context so a reader can see whether persistence decays quickly
  or slowly past the one lag the rule is written on. Neither 3d nor 7d can move the verdict.
- **Point-in-time pick:** 1 day — not a discretionary choice, it is the value written into
  `SUBCLAIMS.md`'s falsification condition itself.
- **min-pair floor:** the number of valid (non-null, non-null) pairs at the 1-day lag must be **≥500**
  for the correlation to be read at all — the same n-floor already used at this claim's C2.1/C2.5 rows,
  applied here for the identical reason (a technically-computable correlation on a handful of pairs
  inside a blackout month is not trustworthy).

## Decision rule — pre-committed, each with a number

- **Supported if:** 1-day autocorrelation of raw `sum_toptrader_long_short_ratio` on covered bars is
  **≥ 0.3**, AND the number of valid lag-pairs is **≥ 500**.
- **Refuted if:** 1-day autocorrelation is **< 0.3** (this is `SUBCLAIMS.md`'s falsification condition,
  copied verbatim) with ≥500 valid pairs available to compute it.
- **Inconclusive if:** valid lag-pairs **< 500**, regardless of the computed correlation — the same
  floor-not-in-`SUBCLAIMS.md`-text convention used at C2.1, added here per `14c-eda.md`'s requirement
  that every cell pre-commit an inconclusive branch too.

## What "covered bars" means precisely

A bar qualifies for the lag-pair sample if: (a) raw `sum_toptrader_long_short_ratio` is non-null at
that bar, and (b) raw `sum_toptrader_long_short_ratio` is non-null at the bar exactly 1 calendar day
earlier (same 5-minute grid slot). This is looser than C2.1's "z-eligible" definition (no 7-day
trailing-window sufficiency requirement here — this row tests the raw level, not a z-score, so no
rolling mean/std needs to be well-defined first). The formal count of raw non-null bars and of valid
lag-1-day pairs inside explore is reported directly, since a reader needs to see how much of the
scarce top-trader coverage (65.53% BTC per `DATA_CARD.md` §1) actually survives the 1-day pairing
requirement across the 2022 blackout months.

## Cost

Not applicable — this is a data-quality/impostor gate on one column's serial structure, not an effect
or P&L test. No cost comparison is required at this row (same treatment as C4.1's report).

## Plot

One plot, saved to `plots/`: the ACF of raw `sum_toptrader_long_short_ratio` at lags 1/3/7 days
(bar chart) against the 0.3 supported/refuted line, plus a monthly-resolution view of the 1-day-lag
correlation computed on a rolling basis across explore, so a reader can see whether the pooled number
is stable or is being carried by the well-covered months only (the 2022 blackout sits inside explore,
same caveat structure as C2.1). Titled with the takeaway and the number.
