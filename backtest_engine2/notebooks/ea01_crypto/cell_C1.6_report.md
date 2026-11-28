# cell_C1.6 — report

## Sub-claim tested

`SUBCLAIMS.md` row **C1.6** (floor question: "stability"): *Split explore into
2020-09/2021-06/2022-03/2022-12 quarters; is the sign stable within explore itself, i.e. does the
flip already start before confirm?* Falsified if sign disagrees in ≥2 of 4 explore sub-periods
(pre-registered threshold). Belongs to **C1 — Retail-crowd fade** (`CLAIMS.md`); depends on **C1.4**
(the effect: +44.67bp, t=2.14, SUPPORTED but flagged as a thin margin).

## Test

Menu: `skills/14c-eda.md`, floor question #8 ("Stability — era by era, never pooled first"). Full
construction pre-registered in `cell_C1.6_rule.md` before any code was written: reuses C1.4's exact
effect construction unchanged (BTC, `count_long_short_ratio` 7d trailing causal z, 2016-bar window,
min_periods=288; static explore-wide quintile cut; forward 12h return, `entry_lag=1`; non-overlapping
decision sample, one obs per 144-bar window) and only adds an era split. Eras are the sub-claim's own
four named dates used literally as period starts, next date (or explore end) as the exclusive end:

| era | window | approx. length |
|---|---|---|
| A | 2020-09-01 → 2021-06-01 | ~9 months |
| B | 2021-06-01 → 2022-03-01 | ~9 months |
| C | 2022-03-01 → 2022-12-01 | ~9 months |
| D | 2022-12-01 → 2023-01-01 (explore end) | ~1 month (thin by construction — isolates December 2022, the last data point before confirm) |

Reference sign = C1.4's own whole-explore sign (positive, +44.67bp). Decision statistic per era is
the **sign** of the fade spread (Q1−Q5, bp), per the sub-claim's own falsification wording — t-stats
and a secondary Spearman IC are reported as context, not as the decider.

## Results

The non-overlapping decision sample (n=1,656) reproduced C1.4's own reference number exactly
(+44.67bp, t=2.14, n_Q1=329/n_Q5=329) before any era split, confirming the reused construction is
identical.

| era | window | n(Q1) | n(Q5) | spread (bp) | t | sign | disagrees w/ reference | era Spearman IC (context) |
|---|---|---|---|---|---|---|---|---|
| A | 2020-09→2021-06 | 100 | 99 | **+80.72** | 1.92 | positive | No | −0.1285 |
| B | 2021-06→2022-03 | 105 | 102 | **+53.29** | 1.39 | positive | No | −0.0933 |
| C | 2022-03→2022-12 | 115 | 115 | **+7.31** | 0.23 | positive | No | −0.0312 |
| D | 2022-12→2023-01 | 9 | 13 | **+8.81** | 0.18 | positive | No | +0.0089 |

Eras disagreeing in sign with the overall-explore reference: **0 of 4**. No era has n(Q1)+n(Q5) < 15
(smallest is era D at 22), so the pre-registered inconclusive fallback does not trigger.

## Verdict against the pre-registered rule

**SUPPORTED**: 0 of 4 eras disagree in sign (≤1 needed to support; the falsification bar was ≥2).
The sign never flips within explore itself — every era's fade spread stays positive, matching C1.4's
overall direction and the mechanism's stated direction.

## The number that worries me — flagged prominently, not dropped

**The spread decays monotonically and by an order of magnitude across explore, even though it never
crosses zero: +80.72bp (era A) → +53.29bp (era B) → +7.31bp (era C) → +8.81bp (era D).** This is a
textbook **monotone decay** signature per the skill's own framing ("monotone decay means crowded")
— not the "alternating" (noise) or "flat/strongest-recent" (survives) signatures that would be more
reassuring. By era C (2022-03→2022-12) and era D (Dec 2022 only, the last month before confirm), the
spread has collapsed to single-digit bp with t-stats of 0.23 and 0.18 — statistically
indistinguishable from zero on their own. **None of the four individual eras clears t≥2 in isolation**
(the best is era A at t=1.92, itself under the bar); C1.4's pooled t=2.14 is entirely a product of
combining four eras, three of which (B, C, D) would not individually support the effect at C1.4's own
threshold. The pooled "thin margin" C1.4 already flagged (t=2.14 vs a 2.0 bar) is thin precisely
because most of the explore-window signal is concentrated in era A/early era B, and the effect has
been fading toward zero ever since — well before confirm opens and well before VAL's outright
inversion (`CLAIMS.md`: 12h flips to +0.0893, t=+2.00, on VAL).

**The secondary (non-headline) Spearman IC cross-check makes this sharper still**: −0.1285 → −0.0933
→ −0.0312 → **+0.0089**. The raw rank correlation, unlike the portfolio-spread sign, *does* cross
zero in era D — though era D's n=22 is thin enough (below C1.4's own 200-observation floor by an
order of magnitude) that a coin-flip-sized correlation there should not be over-read on its own. It
is reported because it is the earliest data point in this run pointing the same direction VAL's
inversion eventually confirms.

**Power caveat, disclosed as pre-registered:** era D's n=22 (9 in Q1, 13 in Q5) is far thinner than
the other three eras (~200-230 each) by construction of the sub-claim's own boundary (it isolates a
single month). It clears the pre-registered 15-observation floor, so it counts toward the sign tally
as written, but a sign built from 9-13 observations per leg should not be read as strong evidence on
its own — only as consistent with, not proof of, the fading pattern already visible in the much
better-powered eras B and C.

## What this means for C1

C1.6's own falsification bar is cleared — the sign is technically stable within explore, so this row
does not refute C1 on its own literal terms. But the mechanical "supported" verdict undersells what
the era-by-era read actually shows: **the effect that VAL found sign-inverted did not start from a
stable base and then break abruptly at the confirm boundary — it was already decaying steadily
across the entirety of explore, era by era, before confirm or VAL ever entered the picture.** C1.4's
+44.67bp / t=2.14 pooled number, read alongside this decay, looks much more like the tail end of a
crowding-out effect than a stable, tradable edge: most of its statistical weight sits in 2020-09 to
2022-03 (eras A+B), and the most recent ~10 months of explore (eras C+D, right up to the point
confirm opens) show an effect statistically indistinguishable from zero. Combined with C1.4's own
flagged thin margin and non-monotone quintile shape, and pending C1.10's rolling-IC-drift read (the
other row this claim's own analyst named as decisive), this is a second independent signal pointing
the same way: **C1's TRAIN-window effect looks fragile and already fading before the window even
ends**, not merely "supported, then later inverted for an unexplained reason."

**Cost sanity:** not applicable to this row — this is a stability/sign check, not a fresh P&L claim.
The relevant cost comparison (round-trip estimate ~10-15bp per `cell_C1.4_report.md`) is worth
re-reading next to era C/D's own bp numbers: an +7.31bp or +8.81bp gross spread would not even clear
a conservative cost estimate on its own, even before the sign-instability concern.

## New claim/observation for the planner (not a rescue of C1.6)

The era-by-era decay pattern (monotone, ending near zero) combined with the Spearman-IC sign
crossing in the thinnest, most-recent era is exactly the shape a genuinely time-decaying/crowded
effect would produce. If C1 proceeds to any further row, a rolling-window (not quarter-block) view
of the same statistic — which is what C1.10 is already designed to do — is the natural next look,
not a new row from this analyst.

## Files

- Rule (written first): `cell_C1.6_rule.md`
- Code: `cell_C1.6.py`
- Results table (per era): `cell_C1.6_results.csv`
- Summary: `cell_C1.6_summary.csv`
- Plot: `plots/cell_C1.6_era_by_era_sign.png`
