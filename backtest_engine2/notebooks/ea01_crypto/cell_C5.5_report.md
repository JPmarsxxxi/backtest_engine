# cell_C5.5 — report

## Sub-claim tested

**C5.5** (claim C5 — taker-flow momentum, floor question: the mechanism's side bets): *If "resting
liquidity not yet absorbed" is the mechanism, the effect should be weaker when contemporaneous `v`
(volume) is unusually high (more liquidity present to absorb the imbalance immediately).* **Falsified
if:** effect size does not shrink in the high-volume tercile relative to the low-volume tercile.

Full pre-registered rule: `cell_C5.5_rule.md` (written before `cell_C5.5.py`).

## Read first-hand: what the two completed sibling reports say

- **`cell_C5.1_report.md`**: raw ratio has genuine variance (207,242 distinct values, 0.005%
  stuck-repeat), and a naive forward-fill through the ~15% BTC missingness does not flip sign at any
  of the 4 pre-registered horizons. Flags, unregistered: **all four raw-ratio Spearman ρ values are
  negative** — reversal-shaped, opposite the claim's stated continuation mechanism.
- **`cell_C5.2_report.md`**: same-bar correlation (−0.0501) is 4.03x the properly-lagged next-bar
  correlation (−0.0124); the pipeline structurally cannot build a headline test on unlagged data
  (`entry_lag<1` raises `GuardError`, confirmed live). Also flags, unregistered: both same-bar and
  next-bar correlations are **negative**, opposite the "aggressive buying lifts price" mechanical
  story.
- Both reports carry forward the same open question to whoever tests direction next: the
  whole-distribution relationship in this window looks like **reversal, not momentum**. C5.5 does not
  re-litigate that (C5.3 is the effect/direction row) — it tests whether the **magnitude** of the
  ratio→forward-return relationship is diluted by contemporaneous liquidity (volume), independent of
  which direction it points.

## Test

Off-menu — no row of `skills/14c-eda.md`'s Step-2 tool table covers "does a conditioning variable
attenuate a correlation." Built from decomposition-floor question **#6 The mechanism's side bets**,
the same floor item C1.7/C3.4 use for their claims, adapted to a volume-tercile split. BTC, explore
only (2020-09-01 → 2022-12-31), raw ratio (no smoothing), missingness **excluded** (not forward-filled,
matching C5.2/C5.4's convention).

- **Tercile split on contemporaneous `v`:** expanding-quantile thresholds (1/3, 2/3) computed causally
  on `v`'s own non-missing sequence (`min_periods=7000`, ~29 days — same warm-up C5.4 used for the
  ratio's own deciles). Low-volume tercile = `v ≤ q₁/₃`; high-volume tercile = `v > q₂/₃`; middle
  tercile dropped from the comparison (the sub-claim names only the two extremes).
- **Effect size:** Spearman ρ(ratio, forward return), computed separately inside each tercile, at all
  4 pre-registered horizons (5/15/30/60 min, entry_lag=1) — no single headline horizon is
  pre-registered for C5 (`SUBCLAIMS.md`), so the verdict is built across the whole curve, same
  OR-supported/AND-refuted asymmetric convention `cell_C5.4` used.
- **Significance of the shrink:** Fisher r-to-z difference test between the two tercile-specific
  (signed) correlations, threshold |z| ≥ 1.5 (same bar `SUBCLAIMS.md` sets for the sibling
  interaction-term rows C1.7/C3.4).

## Numbers

| horizon | n low-vol | n high-vol | ρ low-vol | ρ high-vol | \|ρ\| low | \|ρ\| high | z_diff | shrinks? | \|z\|≥1.5? |
|---|---|---|---|---|---|---|---|---|---|
| 5 min | 49,732 | 84,624 | −0.00458 (p=0.31) | −0.01649 (p=1.6e-6) | 0.00458 | 0.01649 | 2.11 | no | yes |
| 15 min | 49,730 | 84,624 | −0.01307 (p=0.0036) | −0.03179 (p=2.2e-20) | 0.01307 | 0.03179 | 3.31 | no | yes |
| 30 min | 49,729 | 84,624 | +0.00351 (p=0.43) | −0.01652 (p=1.5e-6) | 0.00351 | 0.01652 | 3.54 | no | yes |
| 60 min | 49,728 | 84,624 | +0.00393 (p=0.38) | −0.01248 (p=2.8e-4) | 0.00393 | 0.01248 | 2.90 | no | yes |

All 4 horizons trustworthy (n ≥ 1,000 in both terciles, cleared by ~50-85x). At **every** horizon,
|ρ| is **larger** in the high-volume tercile than the low-volume tercile, and the gap clears
|z_diff| ≥ 1.5 at all four (range 2.11–3.54) — the difference between low- and high-volume terciles is
not noise, it runs the opposite direction from the mechanism's prediction.

## Verdict against the pre-committed rule: **REFUTED**

Rule: supported if *any* trustworthy horizon shows |ρ_high| < |ρ_low| with |z_diff| ≥ 1.5 (shrink);
refuted if *every* trustworthy horizon fails that (no shrink, or shrink not significant). Here the
effect does not shrink at **any** of the 4 horizons — it **grows**, significantly, at all 4. This is
the strong form of the AND-refuted branch: not merely "no evidence of shrink" but a significant result
in the opposite direction at every point on the pre-registered curve.

## What this means for claim C5

The "resting liquidity not yet absorbed" mechanism specifically predicts that deep, liquid conditions
(high contemporaneous volume) should dilute the taker-flow imbalance's predictive pull — more
counterparties available to absorb the aggressive order flow immediately, so the imbalance shouldn't
persist as long. That prediction fails cleanly here: the (already reversal-shaped, per C5.1/C5.2)
relationship between the ratio and forward return is 2–4x **larger** in magnitude in high-volume bars
than in low-volume bars, at every one of the four horizons, and the gap is statistically real, not
noise. Combined with C5.1/C5.2's sign finding and C5.4's shape finding (no evidence of a tail-only
effect), this row adds a third independent strike against the *mechanism as stated* — even setting
aside the sign question, the volume-conditioning behavior runs backwards from what the story requires.

## The number that worries me

Two things worth carrying forward, not dropping:

1. **This isn't a null result — it's a result pointing the other way.** A finding of "no shrink" would
   already refute the rule; what's here is |ρ_high| exceeding |ρ_low| by roughly 2–4x at every horizon,
   with z-statistics (2.11–3.54) that would also clear a much stricter significance bar than the
   pre-registered 1.5. That is worth naming precisely rather than softening to "not supported."
2. **New candidate observation for the planner, not a rescue of C5.5:** if the taker-flow/forward-return
   relationship is concentrated in high-volume (and, plausibly, high-volatility) bars rather than
   thin-liquidity ones, the effect may be better described as **volume- or volatility-conditioned mean
   reversion** — e.g., aggressive one-sided flow during busy/volatile bars gets faded — rather than a
   liquidity-thinness story. This would fit the pattern already flagged elsewhere in this run (C3's
   evidence-against citing an `OI/turnover` volatility artifact, `alpha_log.md:524`) where a plausible
   positioning/flow story turns out to be riding a volatility regime instead. This is a **new candidate
   claim** to consider separately (e.g., testing whether the ratio's predictive power is better
   explained by contemporaneous realized volatility than by volume specifically, since the two are
   correlated but not identical) — not something to fold into or rescue C5.5 with.
3. **Tercile-balance caveat:** the expanding-quantile PIT construction on `v` produced **27.0% /
   32.8% / 40.2%** low/mid/high shares over the whole explore window, not an even 33/33/33 split. BTC
   perp volume trended up substantially from 2020 to 2022, so a cumulative (expanding) quantile
   threshold — built to avoid lookahead — lags the current level and labels a growing share of later
   bars "high volume" relative to the full history seen so far. This is an expected consequence of
   using a point-in-time cut on a non-stationary series, not a bug, and every horizon still clears the
   n≥1,000 floor by 50-85x in both terciles, so it does not change the verdict. It does mean the
   high-volume tercile is somewhat more weighted toward later explore dates (2021-2022) than the
   low-volume tercile is — a residual confound with time/regime that this row does not disentangle
   from "volume" itself, and worth flagging for anyone building on this result.

## Cost

Not applicable — this is a mechanism/conditioning check on effect magnitude, not a P&L or economics
test. No spread is measured in this dataset; every cost estimate belongs to C5.8, downstream and
conditional on C5.3.

## Plot

`plots/cell_C5.5_effect_by_volume_tercile.png` — grouped bar chart of |Spearman ρ| (ratio vs forward
return) in the low-volume (blue) vs high-volume (red) tercile, one bar-pair per horizon, with each
pair's Fisher z-difference statistic annotated above it. Title states the takeaway (effect grows with
volume at all 4/4 horizons, opposite of the mechanism) and the z-range.

## Files

- `cell_C5.5_rule.md` — pre-registered rule, written first.
- `cell_C5.5.py` — code, run end-to-end, output above.
- `cell_C5.5_results.csv` — full per-horizon result table.
- `plots/cell_C5.5_effect_by_volume_tercile.png` — plot.
