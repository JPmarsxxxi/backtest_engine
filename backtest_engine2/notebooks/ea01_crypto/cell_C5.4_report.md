# cell_C5.4 — report

## Sub-claim tested

**C5.4** (shape, claim C5 — Taker-flow momentum, `CLAIMS.md`): Is momentum present only at extreme
imbalance or across the full range? Decile-dummy vs linear-in-ratio, same design as C1.5.

**Falsified if:** decile-dummy model does not beat linear-in-ratio by ≥10 percentage points of R² at
every one of C5's 4 pre-registered horizons (5/15/30/60 min) — no single headline horizon is
pre-registered for C5's sweep (`SUBCLAIMS.md`), so the verdict is built from the full curve: supported
if *any* trustworthy horizon clears the bar, refuted only if *none* do. Full rule, PIT construction
(raw ratio, no smoothing; missingness excluded not filled; expanding-quantile decile cuts on the
ratio's own non-missing sequence, `min_periods=7000`; `entry_lag=1`; explore window
2020-09-01→2022-12-31, BTC) pre-registered in `cell_C5.4_rule.md` before `cell_C5.4.py` was written.

## Test

Menu: `skills/14c-eda.md`, floor question **#7 Shape** ("monotone across the range, or carried by one
tail or bucket?"), tool row "X is monotone in Y": linear-in-x OLS (R² = squared Pearson correlation) vs
one-way decile-dummy ANOVA fit (R² = 1 − within-group SS / total SS), compared at each of the 4
pre-registered horizons. Same design as sibling row C1.5, built the same way `cell_C3.6.py` (funding's
shape row) built it, adapted for the raw taker-flow ratio (native 5-minute sampling — no downsampling
to a coarser print series was needed, unlike funding's 8-hourly print).

I read `cell_C5.1_report.md` and `cell_C5.2_report.md` first-hand before designing this cell. Both
already show the raw ratio's whole-distribution relationship with forward return is small and
**negative** (reversal-shaped, opposite the claim's stated continuation direction) at every horizon
they tested, on the missing-bars-excluded construction this row also uses. C5.4 does not re-test sign —
it asks whether a flexible decile model captures materially more shape than a straight line does,
independent of which direction that shape points.

## Numbers

| horizon | n | R²_linear | R²_decile | gain (pp) | buckets present | min bucket n | beats 10pp bar? |
|---|---|---|---|---|---|---|---|
| 5 min | 200,603 | 0.0000000276 | 0.0000636 | **0.0064pp** | 10/10 | 17,147 | No |
| 15 min | 200,601 | 0.0000871 | 0.0001818 | **0.0095pp** | 10/10 | 17,147 | No |
| 30 min | 200,598 | 0.0000025 | 0.0000426 | **0.0040pp** | 10/10 | 17,146 | No |
| 60 min | 200,592 | 0.00000017 | 0.0000151 | **0.0015pp** | 10/10 | 17,146 | No |

All 4 horizons are trustworthy: 10/10 deciles populated at every horizon, and the smallest bucket
(decile 9, always) still has n = 17,146–17,147 — 17x above the 1,000-bar sparsity floor.

Decile-bucket mean forward returns (bp) at each horizon — note the sign flips repeatedly within each
row, with no monotone or tail-concentrated pattern:

| decile | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 5min | +0.22 | +0.13 | −0.22 | −0.24 | −0.02 | +0.39 | +0.05 | +0.25 | −0.19 | +0.01 |
| 15min | +0.57 | +1.06 | +0.24 | +0.41 | +0.55 | +0.23 | −0.03 | −0.33 | −1.09 | −0.48 |
| 30min | +0.48 | +1.01 | −0.19 | −0.04 | +0.67 | +0.31 | +0.28 | +0.14 | −0.40 | +0.12 |
| 60min | +0.73 | +0.91 | +0.67 | +0.19 | +0.80 | +0.04 | +0.37 | +0.35 | −0.02 | +0.84 |

## Verdict against the pre-registered rule: **REFUTED**

At every one of the 4 trustworthy horizons, `R²_decile − R²_linear` is between 0.0015pp and 0.0095pp —
against the 10pp (0.10) bar the rule requires. This is **roughly 1,000x to 6,700x below the bar** at
every horizon, not a close call anywhere in the curve. Because all 4 horizons are trustworthy (10/10
buckets populated, smallest bucket n=17,146 ≫ 1,000 floor), this resolves to a clean refutation, not an
inconclusive default, and — per the pre-registered OR/AND structure — a single trustworthy horizon
clearing the bar would have been enough to flip this to supported; none came remotely close.

## What this means for claim C5

The flexible decile-dummy model, which can in principle capture any nonlinear, tail-only, or
non-monotone shape a straight line would miss entirely, explains essentially no more of forward-return
variance than the linear model at any horizon (all R² values are on the order of 1e-5 to 1e-4 in
absolute terms — both models explain almost nothing). If momentum (or its opposite) were real but
concentrated in the extreme-imbalance deciles, `R²_decile` would be visibly larger than `R²_linear`
because the flexible model can fit large tail-bucket deviations a line cannot. It isn't — nowhere in
the curve.

**Combined with the two sibling reports**, this row adds a third, orthogonal negative result to C5's
build-up: C5.1 showed the raw ratio has genuine variance but its whole-distribution relationship with
forward return is small and reversal-signed at every horizon; C5.2 showed that relationship is not a
same-bar look-ahead artifact structurally, but flagged the same reversal-not-continuation sign puzzle;
C5.4 now shows that whatever tiny relationship exists is **not hiding a bigger tail-only effect that a
whole-distribution linear/rank correlation would miss** — the decile-bucket means bounce around both
signs with no coherent monotone or tail-concentrated pattern (see table above: decile 1 is the largest
positive bucket at 3 of 4 horizons, decile 8 the most negative at 3 of 4 — neither extreme decile (0 or
9) is consistently the largest-magnitude bucket the way a genuine tail effect would produce). This is
not a re-test of "the effect" (C5.3's job, with proper significance testing and Bonferroni correction),
but it does close the door C5.1's own report explicitly left open in spirit: there is no evidence
anywhere in this row's design that a flat-looking whole-distribution number is concealing a real
extreme-bucket effect.

## The number that worries me

- **All R² values, linear and decile alike, are tiny in absolute terms** (max R²_decile = 0.00018 at
  15min) — this row cannot distinguish "no shape effect exists" from "there might be a shape effect,
  but the underlying relationship is so weak overall that no functional-form choice will surface it
  with this much noise." The refutation is clean *given the 10-percentage-point bar*, but a reader
  should not walk away thinking the decile buckets were tightly estimated, meaningful group means — the
  differences between deciles here are single-digit basis points on top of near-zero baseline variance
  explained.
- **The decile-bucket means are not monotone or tail-concentrated in any of the four horizons** — this
  is visible informally in the table above and is itself evidence against the claim's stated "extreme
  imbalance drives it" framing, beyond what the formal R² gain number alone says. It is also evidence
  against the mechanism more broadly: a genuine liquidity-absorption momentum story predicts the
  extreme deciles (0 and 9) should show the largest and most consistently-signed continuation, and
  they do not.
- **This inherits, rather than resolves, the sign puzzle both sibling rows flagged.** C5.1 and C5.2
  both found the raw ratio's relationship with forward return is negative (reversal), not the positive
  continuation the claim's mechanism predicts. This row's decile-bucket table shows the same
  instability in the *positive* direction too (e.g. decile 9's mean is positive at 3 of 4 horizons) —
  the whole picture across three sub-claims now looks like noise scattered around zero rather than a
  clean, sign-consistent effect of any shape. That is a further, cumulative caution for C5.3 (the
  effect test proper) to adjudicate on its own terms with formal significance testing, not something
  this row resolves or should be read as pre-deciding.
- **BTC only, explore only, one decile-cut construction** (expanding quantiles, `min_periods=7000`,
  ~29 days warm-up). A different warm-up length, coin, or window is not tested here and could in
  principle look different, though given the R² gaps are 3–4 orders of magnitude below the bar, no
  plausible re-parameterization of the warm-up window would close that gap.

## Cost

Not applicable — this is a shape/functional-form check on R², not a P&L comparison. Per `04-costs.md`
§4b, economics belongs to C5.8, downstream and conditional on C5.3. No spread is measured in this
dataset regardless; any cost figure elsewhere in this claim's chain is an estimate, noted here for
completeness even though this row makes no cost claim.

## Files

- `cell_C5.4_rule.md` — pre-registered rule (written first).
- `cell_C5.4.py` — code, run end-to-end, output above.
- `cell_C5.4_results.csv` — full per-horizon result table.
- `cell_C5.4_decile_buckets_{5min,15min,30min,60min}.csv` — per-horizon decile bucket tables.
- `plots/cell_C5.4_decile_vs_linear.png` — plot, titled "C5.4 refuted: decile-dummy vs linear-in-ratio,
  max gain across curve only 0.01pp vs 10pp bar (BTC, explore, raw ratio)" — 4-panel grid, one panel per
  horizon, mean forward return by decile bucket with the extreme deciles (0, 9) highlighted in red.
