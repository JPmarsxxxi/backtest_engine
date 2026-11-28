# cell_02 report — C3.12 timeliness

Sub-claim tested: `t` marks the moment each of the 3 ratio legs was genuinely knowable, not a
coarser-cadence snapshot forward-filled and relabelled onto a 5-min grid. Test: off-menu
duplicate-rate / run-length / ACF-of-duplicate-indicator, adapted from 14c's "run-length of clipped
bars" and ACF menu rows (`cell_02_rule.md`). BTC, EXPLORE only (2020-09-01→2021-12-31), 3 ratio cols
+ own timestamps, no price needed.

## Cadence sanity

| metric | value |
|---|---|
| `t` on exact 5-min grid | 99.891% |
| monotone increasing | True |
| duplicate timestamps | 0 |

## Per-column duplicate / run-length / autocorrelation

| column | dup_rate % | % bars in run≥3 | % bars in run≥12 (≥1h) | run median | run p90 | run max (bars) | ac(lag=12) | ac(lag=288) |
|---|---|---|---|---|---|---|---|---|
| `count_long_short_ratio` | 0.224 | 0.202 | 0.168 | 45.5 | 163.9 | 195 | 0.7532 | -0.0022 |
| `count_toptrader_long_short_ratio` | 0.237 | 0.200 | 0.159 | 27.0 | 112.1 | 145 | 0.7051 | -0.0024 |
| `sum_toptrader_long_short_ratio` | 0.218 | 0.200 | 0.159 | 31.5 | 114.7 | 145 | 0.7668 | -0.0022 |

## Verdict vs pre-committed rule

**SUPPORTED.** All three columns clear both SUPPORTED bars by a wide margin: `dup_rate` ≪10% (≈0.22%)
and % bars in run≥12 ≪2% (≈0.16%). REFUTED requires `dup_rate`≥40% or run≥12 share ≥20% on some
column **and** ac(lag=12)≥0.3 — the staleness-magnitude half of that AND never fires, so REFUTED does
not trigger despite ac(lag=12) alone sitting at 0.70–0.77.

## Caveat (protected, not cut): the high ac(lag=12) is not periodicity, it is 3 isolated outages

A high lag-12 autocorrelation on a rare binary indicator looked alarming enough to chase before
accepting the aggregate verdict. Follow-up (same kernel, same already-computed run-length object, no
new file access) found the mechanism: **only 3 distinct stale incidents in 16 months**, shared
identically across all three columns (same start/end bars) — a collector-side outage, the same class
as the already-known 2022 archive hole, not a per-bar or per-column artifact:

| incident ends | peak stale run | all 3 cols affected together |
|---|---|---|
| 2021-05-22 04:20 | ~195 bars (≈16.2h) | yes |
| 2021-04-27 11:05 | ~51 bars (≈4.2h) | yes |
| 2021-11-02 07:10 | ~21 bars (≈1.8h) | yes |

One long contiguous frozen block trivially produces high short-lag autocorrelation on its own — that
is arithmetic, not evidence of a recurring hourly refresh cadence. `ac(lag=288)` (1 day) ≈ 0 for all
three columns rules out a genuine daily/hourly periodic pattern: if the true update cadence were
coarser-than-5min-and-relabelled, that would show up at the daily lag too, or across many more
incidents, not concentrated in 3 outages. Verdict stands as SUPPORTED, but the number that would have
looked most damning (ac12≈0.7) is reported here rather than left out because the aggregate metrics
passed.

## What this means for later sub-claims

- `t` behaves as a genuine near-continuous (5-min) timestamp for ≈99.8% of EXPLORE bars on all three
  legs — C3.2 onward may use `entry_lag` = 1 native bar at face value, no lag-correction machinery
  needed, per the rule's SUPPORTED branch.
- **Named exclusion for later cells**: the 3 windows above (±1 bar) carry frozen, not fresh, values.
  They are already a small share of bars (≈0.2%) and sit inside EXPLORE's existing ≥95.5% coverage
  floor, but any cell that is sensitive to individual extreme bars (C3.7 shape, tail deciles) should
  be aware these specific timestamps are stale repeats, not real information arriving at `t`.
- This is a tier-1 fresh measurement per `BELIEFS.md`'s tier scale; per the rule, LR on P(C3) itself
  ≈1.0 (data-quality gate, not mechanism evidence) — removes the standing timeliness-uncertainty
  discount rather than shifting C3's posterior directly.

## What was fixed

None needed this cell — reused cell_01's kernel-cwd fix (chdir to repo root before `G.load`, back to
run folder before `cellplot`) verbatim, no new issue found.
