# cell_C2.1 — pre-registered rule

## Sub-claim (copied verbatim from SUBCLAIMS.md, row C2.1)

> `sum_toptrader_long_short_ratio` and `count_long_short_ratio` z-scores actually disagree in sign
> often enough to build a divergence signal (not a rare edge case) on coverage-matched bars

- **Claim family:** C2 — Smart-money / retail divergence (`CLAIMS.md`).
- **Floor question:** existence.
- **Columns:** `sum_toptrader_long_short_ratio`, `count_long_short_ratio`.
- **Depends on:** none (first row of C2).
- **Universe / window:** BTC only, **explore** (2020-09-01 → 2022-12-31). Confirm is not open for
  any C2 row yet — `SUBCLAIMS.md` fixes confirm-eligibility at "after C3.5", and C2's own confirm row
  (C2.7) explicitly lists C2.1 as a prerequisite, so C2.1 itself cannot spend confirm. ETH is excluded
  here — it is C2.6's job (explicit replication-only row), not this one's; ETH top-trader coverage in
  discovery is ~3 months and would silently turn an existence check into a coverage artifact.

## Named test and where it comes from

This is **off-menu** relative to skill `14c-eda.md`'s Step-2 tool table (that table is built for
relationship claims — stationarity, cointegration, IC, monotonicity — not for a raw frequency count).
It instead answers **decomposition-floor question #1, "Existence"** (`14c-eda.md` line ~58): *"does
the input exist, vary, and have enough usable coverage in our window?"* — applied here to the
**joint** object (sign-disagreement between two z-scores), which is the input every downstream C2 row
(C2.3, C2.4, C2.7) is built on. If the disagreement rate is degenerate (too rare or too common), there
is no divergence signal to test in C2.3, so this has to be settled first — exactly the floor's stated
purpose ("before cells are spent on them").

**Test:** for each coverage-matched bar (both raw columns non-null and each has enough trailing
history to form a z, see below), compute `sign(z_count)` and `sign(z_top)`. Disagreement rate =
share of coverage-matched bars where the two signs differ (excluding the negligible edge case of an
exact-zero z, which is counted as agreement since it carries no directional lean to disagree with).

## Point-in-time rule for the z-score construction

C2's own pre-registered sweep (`SUBCLAIMS.md` PIT table) is the **divergence threshold**
(tercile/quartile split), fixed at terciles — that parameter is not used in C2.1, which only needs
the raw sign of each z, not a magnitude bucket. C2.1 does need a **z-score window**, which has no
dedicated PIT row of its own. To avoid inventing a fresh, unregistered parameter for this one cell, I
adopt the **same 7-day trailing causal window already pre-registered for `count_long_short_ratio` in
C1** (`SUBCLAIMS.md` C1 PIT rule, itself inherited from `alpha_log.md:76`): a rolling window ending at
bar t, using only observations at or before t (time-based `7D` window on the 5-minute index, so gaps
in coverage do not silently shrink the window in bar-count terms). The same window is applied to
`sum_toptrader_long_short_ratio` for consistency between the two legs of the same divergence test —
using two different windows for the two sides of one comparison would be an extra, unregistered
degree of freedom.

- **Full grid considered:** 1d / 3d / 7d / 14d (mirroring C1's own swept grid).
- **Point-in-time pick:** 7d, for the reason above (inherits C1's already-pre-registered choice; no
  independent prior exists for C2's own window, so borrowing the neighboring claim's registered value
  is the least discretionary option available, rather than picking new).
- Robustness at 1d and 14d is run and reported, but **does not produce a headline number** — same
  status as C1's own off-window sweep results.
- **min_periods:** at least 288 non-null observations inside the trailing window (=1 day's worth of
  5-minute bars) required before a z is defined, for both legs. This is a data-sufficiency floor, not
  a swept parameter — it exists so that isolated single valid prints inside the 2022 blackout months
  (May 14%, June 79%, Dec 56% coverage) don't produce a spuriously well-defined z from a near-empty
  window.

## Decision rule — pre-committed, each with a number

- **Supported if:** disagreement rate is **≥10% and ≤90%** of coverage-matched bars, AND the number of
  coverage-matched bars is **≥500** (a floor borrowed from C2.5's own confirm-adequacy threshold,
  applied here to explore so a technically-in-range rate computed on a handful of bars is not read as
  supported).
- **Refuted if:** disagreement rate **<10%** (too rare to trade — collapses to "the two series almost
  always agree") **or >90%** (they are just inverses of each other, which would make any divergence
  rule a relabeled C1, not a distinct claim) — this is the falsification condition exactly as written
  in `SUBCLAIMS.md`.
- **Inconclusive if:** coverage-matched n **<500** regardless of the computed rate — too few bars for
  the rate itself to be trustworthy (this criterion is not in `SUBCLAIMS.md`'s one-line falsification
  text; it is added here per skill `14c-eda.md`'s requirement that every cell pre-commit an
  inconclusive branch too, and is the same n-floor C2.5 already uses for confirm, applied here to
  explore for symmetry).

## What "coverage-matched" means precisely

A bar qualifies if: (a) raw `count_long_short_ratio` is non-null at that bar, (b) raw
`sum_toptrader_long_short_ratio` is non-null at that bar, (c) the 7-day trailing window ending at that
bar has ≥288 non-null observations for **both** columns (so a z can be formed for both legs). This is
stricter than "both raw values present" alone — a raw value can exist right after a long blackout gap
while the trailing window behind it is still mostly empty, which would produce an unstable z. The
formal coverage count (raw non-null vs z-eligible) is reported directly, since it is also C2.5's
subject matter and this cell will hand C2.5 its explore-side number for free.

## Plot

One plot, saved to `plots/`, titled with the takeaway and the number: the rolling (monthly) sign
agreement/disagreement rate across explore, so the headline pooled number is shown alongside how
stable it is across the 2022 blackout — a single pooled bar would hide exactly the kind of
coverage-driven artifact this row exists to catch.
