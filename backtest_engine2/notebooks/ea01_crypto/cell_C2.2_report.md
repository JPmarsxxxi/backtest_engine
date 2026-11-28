# cell_C2.2 — report

## Sub-claim tested

**C2.2** (impostor floor, claim C2 — Smart-money/retail divergence, `CLAIMS.md`):
> Divergence is not just noise in the sparser top-trader column — check that
> `sum_toptrader_long_short_ratio`'s raw level has genuine day-to-day persistence (autocorrelation)
> on the covered bars, not white noise dressed as signal.

## Test

Off-menu relative to `14c-eda.md`'s Step-2 tool table in the strict sense noted in
`cell_C2.2_rule.md` (written first, not edited since): the table's own autocorrelation row is filed
under "long memory / momentum" for a *return* series, not a raw positioning-*level* series being
checked for the impostor question ("is this secretly sparse-column white noise wearing a positioning
label"). Reused construction: time-based 1-calendar-day lag Pearson autocorrelation of the raw
(non-z-scored) level of `sum_toptrader_long_short_ratio`, BTC, explore only (2020-09-01 →
2022-12-31 inclusive), computed on covered bars only — bar `t` and bar `t-1 day` both non-null on the
same 5-minute grid slot. 3-day and 7-day lags run as context only, per the rule file; the lag itself
is fixed at 1 day by the sub-claim's own wording, so there is no PIT discretion to exercise on it.
Data loaded only through `guard.panel()`.

## Numbers

| lag | valid lag-pairs (n) | autocorrelation |
|---|---|---|
| **1D (headline)** | **151,054** | **0.837** |
| 3D (context) | 149,319 | 0.711 |
| 7D (context) | 145,861 | 0.571 |

Raw non-null coverage of `sum_toptrader_long_short_ratio` on explore: 152,731 of 244,875 bars
(62.37%), in line with `DATA_CARD.md`'s discovery-window figure (65.53% BTC) and with `cell_C2.1`'s
measured explore-window coverage (62.37%, matching exactly since both cells load the identical
column/window).

## Verdict against the pre-committed rule

**SUPPORTED.** 1-day autocorrelation = **0.837** ≥ 0.3, with n = 151,054 valid pairs ≥ 500. This
clears the supported threshold by a wide margin (0.837 vs. 0.3 — not a borderline read), and the
3-day/7-day context lags decay gradually (0.837 → 0.711 → 0.571) rather than collapsing toward zero,
which is the qualitative signature of a slow-moving stock, not i.i.d. noise re-randomizing every bar.
`sum_toptrader_long_short_ratio`'s raw level is not white noise dressed as a positioning signal on
the bars where it is present — C2.1's disagreement rate and C2.3's divergence rule are not being built
on a column that carries no information between prints.

## The number that worries me

The pooled 0.837 is not uniform across explore. The monthly-resolution view (plot, and table below)
shows three months where the 1-day autocorrelation drops **below the 0.3 supported/refuted line
itself**, not just below the pooled average:

| month | n pairs | 1-day autocorr |
|---|---|---|
| 2021-05 | 8,882 | **0.160** |
| 2021-12 | 8,512 | **0.268** |
| 2022-06 | 6,817 | **0.369** (just above) |

2021-05 in particular would fail this cell's own falsification bar (<0.3) if it were tested in
isolation, on a non-trivial sample (n=8,882, well above the 500-pair floor). This does not change the
pooled verdict — the rule is written on the full-explore pooled statistic, not a per-month gate, and
16 of the ~19 months with ≥50 pairs sit comfortably at 0.4–0.9 — but a reader should know the
persistence property is not stable month-to-month, and at least one calendar month genuinely fails the
same bar the pooled number clears. I flag this rather than smoothing over it: if a later cell (C2.3)
finds its divergence-rule effect concentrated in a low-persistence month like 2021-05, that would be
consistent with this cell's own caveat, not a contradiction of it.

A second, smaller thing worth naming: the monthly plot's line visually connects December 2021 straight
through to May 2022, because months with <50 pairs (the bulk of the 2022 blackout — Jan/Feb/Mar/Apr,
Jul–Nov) are simply dropped from the plotted series rather than shown as a gap. The line is not
claiming continuity across the blackout; it is an artifact of `matplotlib` connecting the remaining
points. The underlying blackout is documented in `DATA_CARD.md` §1 and does not affect the pooled
1-day statistic's pair count (151,054 pairs still comfortably clears the 500 floor even with 9 months
effectively gone).

## Cost

Not applicable — this is a data-quality/impostor gate on one column's serial structure, not an effect
or P&L test, per the rule file (same treatment as `cell_C4.1_report.md`).

## What this means for the claim

C2.1's disagreement rate and C2.3's divergence rule can proceed treating
`sum_toptrader_long_short_ratio`'s raw level as a real, slowly-moving stock on covered bars, not
measurement noise re-randomizing every 5-minute print. The one caveat to carry forward: persistence
is not month-invariant, and at least one month (2021-05) would fail this same test on its own — if a
downstream C2 row's effect turns out to concentrate in low-persistence periods, that is a candidate
explanation worth checking, not a new claim to chase here.

## Interruption note

This cell was resumed after a session-limit interruption. `cell_C2.2_rule.md` had already been written
in a prior session (rule mtime precedes this session's code by design) and was **not** edited in this
session — it was read and implemented exactly as written. No part of the rule was second-guessed or
adjusted after seeing the result.

## Files

- `notebooks/ea01_crypto/cell_C2.2_rule.md` — pre-registered rule (written first, prior session,
  untouched here)
- `notebooks/ea01_crypto/cell_C2.2.py` — code
- `notebooks/ea01_crypto/plots/cell_C2.2_toptrader_raw_level_autocorrelation.png` — ACF-by-lag bar
  chart + monthly stability line
- `notebooks/ea01_crypto/cell_C2.2_monthly_autocorr.csv` — full monthly table (all 19 months with
  n>=1, not just the n>=50 display subset), persisted per reviewer request; the three disclosed
  values above (2021-05: 0.160298, 2021-12: 0.267774, 2022-06: 0.368983) were re-checked against
  this file after re-running the cell and match exactly
- `notebooks/ea01_crypto/cell_C2.2_report.md` — this file
