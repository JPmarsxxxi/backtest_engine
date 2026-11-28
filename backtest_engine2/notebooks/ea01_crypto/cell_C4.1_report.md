# cell_C4.1 — report

## Sub-claim tested

**C4.1** (claim C4, floor question: existence): `sum_open_interest` 24h rate-of-change is
nonzero-variance and not a step function (i.e., it actually moves smoothly enough to bucket, not
dominated by data-pull artifacts). Falsified if >20% of 24h-RoC observations are exactly 0.000.

Full pre-registered rule: `cell_C4.1_rule.md` (written before `cell_C4.1.py`).

## Test

Off-menu (no direct row in `skills/14c-eda.md`'s tool table) — built from the decomposition-floor
question **#1 Existence**, and this exact test/threshold is copied verbatim from `SUBCLAIMS.md`'s
C4.1 row. Causal rate-of-change (`RoC_t = OI_t / OI_{t-n} - 1`, no centering) on `sum_open_interest`,
BTC, explore window (2020-09-01 → 2022-12-31), at lookbacks 1h/4h/24h. **24h is the pre-registered
headline** per `SUBCLAIMS.md`'s PIT table for C4; 1h/4h are explore-only robustness with no headline
number attached.

## Numbers

| lookback | n finite | n exact-zero | frac exact-zero | std | p01 | p50 | p99 |
|---|---|---|---|---|---|---|---|
| 1h (12 bars) | 244,449 | 236 | 0.097% | 0.0259 | -0.0342 | 0.0004 | 0.0312 |
| 4h (48 bars) | 244,413 | 152 | 0.062% | 0.0368 | -0.0696 | 0.0008 | 0.0666 |
| **24h (288 bars, headline)** | **244,173** | **0** | **0.000%** | **0.0620** | -0.1549 | 0.0035 | 0.1315 |

- `sum_open_interest` coverage in the explore window: **100.000%** (244,588/244,588 bars non-missing)
  — no coverage-gate problem, so the inconclusive branch of the rule does not fire.

## Verdict against the pre-committed rule

**Coverage** = 100% ≥ 50% → inconclusive branch does not fire.
**Z (24h headline)** = 0.000% ≤ 20% → refuted branch does not fire.
**std (24h)** = 0.0620 > 0.

**SUPPORTED.** `sum_open_interest`'s 24h rate-of-change has genuine, continuous variance in the
explore window on BTC — not one single bar reads exactly 0.000 at the 24h lookback, and the
distribution (plot below) is a smooth, roughly symmetric, fat-tailed bell around zero, not a spike
at zero consistent with stale/forward-filled reads. This clears the existence gate for C4's later
four-quadrant test (C4.3).

## What this means for claim C4

C4.1 does not test whether OI-direction predicts anything — only whether the input is usable at all.
It is now clear to proceed to C4.2 (impostor) and C4.3 (the effect) without a data-quality veto at
the 24h lookback. This says nothing about whether the OI×price bucketing actually predicts returns.

## The number that worries me (report it either way, per instructions)

The rule as written passes cleanly, but a secondary check surfaced a real data-hygiene issue that
does **not** flip this verdict and should be carried forward as a caveat for any cell building on
`sum_open_interest`:

- **127 bars** (0.05% of the 244,588-bar explore window) have `sum_open_interest` reading **exactly
  0.000 at the raw level** (not the RoC — the level itself), in **3 distinct episodes**:
  - 2021-05-22 04:25 → 05:10 UTC (10 bars)
  - 2022-03-07 15:30 → 2022-03-08 01:05 UTC (**116 contiguous 5-minute bars, ~9.5 hours** — the bulk
    of the 127 zero-level bars)
  - 2022-03-08 07:10 UTC (1 bar)

  A perpetual market's open interest cannot literally go to zero and instantly recover to its
  pre-drop level minutes later (confirmed — OI was ~24,900–25,000 just before, and ~27,100–27,200
  shortly after the 2021-05-22 episode); this reads as an upstream data-pull glitch (a zero/null
  misread), the same kind of artifact `DATA_CARD.md` documents for the top-trader blackout, just on a
  different column and far smaller in scale. **ETH carries the same defect on the same dates for the
  last two episodes (117 bars total); this is now on the data card.**

  **Correction (post-review):** an earlier draft of this report understated episode 2's extent as
  "2022-03-07 15:30–16:20-ish UTC" (~50 minutes) and left episode 3 unnamed. Both were wrong/missing:
  episode 2 actually runs 9.5 hours (116 bars, not a ~10-bar blip), and episode 3 is a single bar at
  2022-03-08 07:10 UTC. This was caught by independent verification and is corrected here because
  C4.3 and C4.5 bucket on OI rate-of-change extremes and were told to exclude "these episodes" — using
  the wrong (much shorter) window for episode 2 would have left most of the 116 bad bars sitting in
  the extreme tail of exactly the measure those cells sort on. No number or verdict in this report
  changed as a result of this correction; only the stated extent of episode 2 and the identity of
  episode 3.
- These zero-level bars propagate into the 24h RoC as **extreme, spurious values**: 130 of 244,173
  finite 24h-RoC observations (0.053%) are below -0.5 (i.e., "OI fell by more than half in a day"),
  and 4 are above +0.5, driven almost entirely by these episodes (visible as the -1.0 spike in the
  right-hand panel of the plot). This is small enough that it does not change the exact-zero count at
  0.000 that the rule tests (the glitch produces a level of exactly 0, not a RoC of exactly 0, so it
  does not trip the falsification condition), and small enough (0.05% of bars) that it does not
  materially affect the std or percentile numbers reported above. But any later cell computing
  quintile/decile buckets on 24h RoC (C4.5) or holding through these dates in a quadrant test (C4.3)
  should either winsorize the RoC tails or exclude these ~3 episodes explicitly — otherwise a handful
  of glitch bars could land in the extreme bucket and be read as "real" high-conviction OI moves.

## Cost

Not applicable — this is an existence/data-quality gate, not an effect test. No P&L, no cost
comparison required at this row.

## Plot

`plots/cell_C4.1_oi_24h_roc.png` — left: histogram of 24h RoC (0.1%/99.9% clipped for display only;
the reported statistics use the unclipped series), titled with the exact-zero percentage and the 20%
threshold. Right: time series of the 24h RoC across the full explore window (thinned to ~4h spacing),
showing continuous variation around zero and the single -1.0 glitch-driven outlier discussed above.

## Files

- `cell_C4.1_rule.md` — pre-registered rule, written first.
- `cell_C4.1.py` — code, run end-to-end, output above.
- `plots/cell_C4.1_oi_24h_roc.png` — plot.
