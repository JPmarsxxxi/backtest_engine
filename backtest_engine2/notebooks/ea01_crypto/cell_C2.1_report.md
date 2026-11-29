# cell_C2.1 — report

## Sub-claim tested

**C2.1** (existence, claim C2 — Smart-money/retail divergence, `CLAIMS.md`):
> `sum_toptrader_long_short_ratio` and `count_long_short_ratio` z-scores actually disagree in sign
> often enough to build a divergence signal (not a rare edge case) on coverage-matched bars.

## Test

Off-menu relative to skill `14c-eda.md`'s Step-2 tool table (no listed tool answers a raw frequency
question); it answers the skill's **decomposition-floor question #1 — Existence** ("does the input
exist, vary, and have enough usable coverage"), applied to the joint object every later C2 row is
built on. Method, exactly as pre-registered in `cell_C2.1_rule.md` (written before this code ran):
7-day trailing causal z (time-based `7D` window, `min_periods=288` ≈ 1 day) on both
`count_long_short_ratio` and `sum_toptrader_long_short_ratio`, BTC, explore only
(2020-09-01→2022-12-31). Disagreement = `sign(z_count) != sign(z_top)` on bars where both z's are
defined. Data loaded only through `guard.panel()`.

## Correction (2026-09-20) — December 2022 figure was wrong; headline verdict unchanged

A verifier independently rebuilt this cell and reproduced the headline within 0.06pp (49.71% vs the
original 49.77%) — except for December 2022, which the original report gave as **82.5%** and the
verifier measured as **78.30%** (n=4,710), a 4.2pp gap far outside the ~0.1pp agreement seen
everywhere else. Investigating this found a real bug, now fixed:

**Root cause.** `cell_C2.1.py` set `EXPLORE_END = pd.Timestamp("2022-12-31", tz="UTC")` and filtered
`df.index < EXPLORE_END`. That silently **excludes the entirety of 2022-12-31** from explore, even
though the run's own pre-registered boundary (`SUBCLAIMS.md`: "Explore: 2020-09-01 → 2022-12-31.
Confirm: 2023-01-01 → ...") and the convention already used in `cell_C1.4.py`
(`EXPLORE_END = pd.Timestamp("2023-01-01", ...)  # explore is ... 2022-12-31 inclusive`) both treat
December 31 as the *last* day of explore, not the first day excluded from it. This was an off-by-one
day boundary bug specific to this cell, not an alternate defensible convention. The verifier's
suspected "constant 288-row (one day) offset ... a warmup convention difference" is, on inspection,
this exact same bug: the missing day is 288 bars, and it is missing from every window (1D/3D/7D/14D)
identically because it is a hard cut on the outer date filter, applied before any rolling-window
logic runs — not a min_periods/warmup difference at all.

**Fix applied.** `EXPLORE_END` changed to `2023-01-01` (matching `cell_C1.4.py`'s already-registered
convention), and the cell re-run in full. New headline: **49.71%**, n=151,558 — this now matches the
verifier's independent rebuild (49.71%) essentially exactly, confirming the fix. December's corrected
figure is **78.30%, n=4,710** — the verifier's number is the right one; the original 82.5% undercounted
by exactly the missing day.

**Why one day moves December by 4.2pp when it moves the pooled headline by only 0.06pp:** the missing
day (2022-12-31) is a rounding error against 151,558 pooled bars, but is 288 bars out of December's
own tiny eligible sample (n=4,710) — see "min_periods boundary" below for why that sample is so small
and so unstable in the first place. Corrected December 31 alone has a disagreement rate of just 13.5%
(n=288), sharply different from the rest of the month, which is why dropping or keeping it swings the
month-level rate by several points.

**Min_periods boundary, stated precisely.** `sum_toptrader_long_short_ratio` coverage is 0% from
mid-November 2022 through 2022-12-13, jumps to 35% on 2022-12-14, then 100% from 2022-12-15 onward.
The 7-day trailing window needs 288 non-null observations of *both* legs before a z is defined, so
the first z-eligible bar after the blackout is **2022-12-15 15:30 UTC** — 288 bars (~1 day) after
coverage resumes at 2022-12-14 15:35. That means **the entire December-2022 eligible sample, all
4,710 bars of it, sits inside the first 16 days immediately following a multi-week data blackout**,
with no settled pre-blackout bars mixed in. Daily disagreement rates inside that window swing wildly
(100% on Dec 15–18 and 24–25, down to 32% on Dec 26, 35% on Dec 30, 13.5% on Dec 31) — this is a
recovery transient, not a stable monthly estimate, under either the 82.5% or 78.3% reading.

**What this means for the "approaching the wall" framing.** Both the wrong figure (82.5%) and the
corrected one (78.3%) are still below the 90% falsification boundary, so the verdict itself is
unaffected either way. But the "approaching the >90% wall" language in the original report should be
read with that transient-instability caveat attached — a single-day boundary bug moved the number by
4.2pp, and the underlying daily rates range from 13% to 100% within the same eligible window, so this
one data point is far less trustworthy than the other 18 months in the series and should not be
weighted the same as e.g. 2021's multi-thousand-bar, non-transient months when arguing about a trend.

## Numbers (corrected)

| window | coverage-matched n | disagreement rate |
|---|---|---|
| 1D | 131,339 | 54.00% |
| 3D | 151,546 | 53.88% |
| **7D (headline, pre-registered)** | **151,558** | **49.71%** |
| 14D | 151,558 | 44.26% |

Raw non-null coverage on explore: `count_long_short_ratio` 97.65%, `sum_toptrader_long_short_ratio`
62.37% (in line with the card's discovery-window figures). After requiring 288 non-null observations
in the trailing 7-day window for both legs, 151,558 bars qualify as coverage-matched and z-eligible.

## Verdict against the pre-committed rule

**SUPPORTED — unchanged.** Disagreement rate 49.71% is inside the pre-registered [10%, 90%] band, and
coverage-matched n = 151,558 clears the 500-bar floor by three orders of magnitude. This holds at
every window in the 1D/3D/7D/14D grid (44–54%), so the verdict is not an artifact of the one window
picked as headline — none of the robustness windows come close to either falsification boundary
either. The correction above changes the headline by 0.06pp and does not touch this verdict.

Plain-English reading: on about half of coverage-matched 5-minute bars, the top-20%-by-notional
accounts are leaning the opposite way from the all-account headcount ratio. That is neither a rare
edge case (ruling out "<10%") nor a near-mirror-image relationship (ruling out ">90%, i.e. secretly
just C1 relabeled"). There is a genuine, frequently-occurring divergence object here for C2.3 to test
directionally.

## The number that worries me

The pooled 49.71% hides real drift across explore, visible in the monthly series (see plot and raw
monthly table below, corrected for the boundary bug above): disagreement runs **26–47%** through
2020-09→2021-05, climbs to **46–71%** through mid-to-late 2021, and the three 2022 blackout-adjacent
months with usable data (May 81%, June 72%, **Dec 78.3%, corrected**) are all **well above 70%**,
approaching the ">90% = just an inverse" falsification boundary from below. None of these individually
falsify C2.1 (all still <90%), but the trend is monotone-ish upward across explore, and the last
observed points sit closer to the upper wall than the pooled number suggests. December in particular
should be read with the caveat above attached: its 4,710 eligible bars are entirely a 16-day
blackout-recovery transient with daily rates ranging 13.5–100%, not a settled estimate — treat it as
directionally consistent with May/June's elevated readings, not as a precise data point. This is
exactly the kind of thing the decay-first gate (`part-0-daily-workflow.md`) is built to catch — not at
this row (C2.1 is existence, not stability), but it is a flag for C1.6-style stability testing on C2
itself (no such row currently exists in `SUBCLAIMS.md`'s C2 list — C2 has no row analogous to
C1.6/C3.7's quarterly-split stability check). I am not treating this as a finding for C2.1 to
adjudicate (out of this row's scope), but it should not be silently dropped either.

Monthly disagreement rate, 7D window, months with ≥50 z-eligible bars shown (others are blackout
months with too few observations to compute a rate — Feb/Mar/Apr/Jul-Nov 2022 all had 0 z-eligible
bars); **December corrected from the original 82.5%/n=4,422 to 78.3%/n=4,710**, see correction above:

```
2020-09  26.1%   2021-06  60.8%   2021-12  63.3%
2020-10  32.6%   2021-07  62.0%   2022-01  (n=1, dropped)
2020-11  25.7%   2021-08  62.1%   2022-05  81.1%
2020-12  25.6%   2021-09  46.1%   2022-06  71.9%
2021-01  34.4%   2021-10  49.5%   2022-12  78.3%  <- corrected (was 82.5%)
2021-02  46.6%   2021-11  70.6%
2021-03  61.0%
2021-04  45.9%
2021-05  46.6%
```

A secondary, smaller caveat: raw coverage for `sum_toptrader_long_short_ratio` on explore (62.33%) is
close to but below the discovery-window figure quoted on `DATA_CARD.md` (65.53%) — expected, since
explore excludes the tail of discovery (2023 Q1) and is dominated by the 2022 blackout months; not a
data-loading bug, just the explore/discovery windows not being identical.

## Cost / economics

Not applicable to this row — C2.1 is a pure existence/frequency check, no position or return is
computed here. Economics belongs to a later C2 row (none currently scoped separately in
`SUBCLAIMS.md`'s C2 list beyond C2.3's effect test, which will carry its own cost gate).

## What this means for the claim

C2's headline effect test (C2.3) is now cleared to run: the divergence object it needs exists at a
tradeable frequency (~50% of coverage-matched bars, not a rare tail event), and is not a relabeled C1
(nowhere near the 90% "just inverses" wall). The still-untested part: whether the *direction* of
divergence carries information (C2.3), and whether the drift toward higher disagreement rates late in
explore (above) destabilizes that direction differently across sub-periods — a question this row did
not ask and the current C2 sub-claim list does not have a dedicated row for.

## Still untested (what a later pass would have to do to overturn this)

- Whether the upward trend in disagreement rate across explore (26% → 80%+) reflects a real structural
  shift in retail vs. top-trader behavior, or is itself a coverage artifact of the thinning top-trader
  column feeding into fewer, noisier z's as 2022 progresses — not disentangled here.
- The 1D window shows a *higher* disagreement rate (54.0%) than the pre-registered 7D window (49.8%),
  and 14D lower still (44.3%) — window choice moves the number by ~10pp; this cell used the
  pre-registered value only, per the PIT rule in `cell_C2.1_rule.md`, but a reader should not treat
  49.77% as invariant to that choice.

## Files

- `notebooks/ea01_crypto/cell_C2.1_rule.md` — pre-registered rule (written first)
- `notebooks/ea01_crypto/cell_C2.1.py` — code
- `notebooks/ea01_crypto/plots/cell_C2.1_sign_disagreement_rate.png` — monthly disagreement rate plot
- `notebooks/ea01_crypto/cell_C2.1_report.md` — this file
