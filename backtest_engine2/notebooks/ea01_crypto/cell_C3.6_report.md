# cell_C3.6 — report

## Sub-claim tested

**C3.6** (shape, claim C3 — Funding-extremity reversal, `CLAIMS.md`): Linear-in-funding vs
extreme-decile-only reversal (same design as C1.5) — does a flexible 10-decile-dummy model of forward
BTC return on funding beat a plain linear-in-funding-z model by ≥10 percentage points of R², i.e. is
the (putative) reversal effect concentrated in the tails rather than a smooth linear relationship?

**Falsified if:** `R²_decile − R²_linear < 0.10` at the pre-registered headline 8h horizon. Full rule,
PIT construction (causal expanding z-score for funding, expanding-quantile decile cuts on the print
series, ffill onto the 5-minute panel, `entry_lag=1`, explore window 2020-09-01→2022-12-31) and
supported/refuted/inconclusive criteria pre-registered in `cell_C3.6_rule.md` before `cell_C3.6.py`
was written (`TIMESTAMPS.tsv` records `PRE_COMMIT_OK = YES` for C3.6).

## Test

Menu: `skills/14c-eda.md`, floor question **#7 Shape** ("monotone across the range, or carried by one
tail or bucket?"), same design as sibling row C1.5: linear-in-z OLS (R² = squared Pearson correlation)
vs. one-way decile-dummy ANOVA fit (R² = 1 − within-group SS / total SS), compared at the headline 8h
horizon, with 24h/48h run as unweighted robustness only.

**Note on provenance of this report:** the measurement itself (`cell_C3.6.py`, `cell_C3.6_results.csv`,
`cell_C3.6_decile_buckets_8h.csv`, and `plots/cell_C3.6_decile_vs_linear.png`) was produced in an
earlier session that was interrupted before the report was written. I re-read the pre-existing rule
and code unchanged (did not rewrite either), confirmed all four output files already exist with
consistent timestamps, and re-derived the verdict directly from the numbers already on disk. The plot
was already present and did not need to be regenerated. No code was re-run.

## Result

| horizon | bars | n | R²_linear | R²_decile | gain (pp) | buckets present | min bucket n | beats 10pp bar? |
|---|---|---|---|---|---|---|---|---|
| **8h (headline)** | 96 | 244,778 | 0.000107 | 0.001856 | **0.175pp** | 10/10 | 12,656 | **No** |
| 24h (robustness) | 288 | 244,586 | 0.000118 | 0.004182 | 0.406pp | 10/10 | 12,464 | No |
| 48h (robustness) | 576 | 244,298 | 0.0000072 | 0.005083 | 0.508pp | 10/10 | 12,272 | No |

All 10 deciles are populated at every horizon and every bucket clears the n≥1,000 sparsity floor by a
wide margin (min bucket n = 12,656 at 8h) — the "buckets trustworthy" precondition holds, so the row
resolves to a decision rather than inconclusive.

Decile-bucket mean forward returns at the headline 8h horizon (bp):

| decile | 0 (most −) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 (most +) |
|---|---|---|---|---|---|---|---|---|---|---|
| n | 25,535 | 43,486 | 34,408 | 36,262 | 25,711 | 24,365 | 12,656 | 13,987 | 12,833 | 15,535 |
| mean fwd (bp) | **+20.83** | +1.00 | +1.05 | +3.60 | −8.38 | −12.63 | +5.96 | +6.74 | −13.58 | **+7.57** |

## Verdict against the pre-registered rule

**REFUTED.** At the headline 8h horizon, `R²_decile − R²_linear = 0.00175` — 0.175 percentage points,
against the 0.10 (10pp) bar the rule requires. This is roughly **57x below the bar**, not a close call.
The buckets-trustworthy precondition is satisfied (10/10 populated, min n = 12,656 ≫ 1,000 floor), so
this is a clean refutation, not an inconclusive default. The gain at 24h and 48h (0.41pp, 0.51pp) is
larger but still nowhere near 10pp, so no horizon in the pre-registered 8–48h band would flip this
verdict even taken out of headline position.

## What this means for claim C3

C3.1 (independently verified) already refuted the whole-distribution existence test: raw Spearman IC
between BTC funding-z and forward BTC return was flat at all three horizons (max |IC| = 0.0087,
~3.5x under its 0.03 bar). That result's own report explicitly left open the possibility that a flat
whole-distribution correlation could be masking a real effect concentrated only in the extreme tails —
naming this row (C3.6) as the place that gets tested.

**This row closes that door.** The decile-dummy model — which can capture any nonlinear, tail-only, or
non-monotone shape a linear correlation would miss entirely — explains essentially no more variance
than the linear model (0.186% vs 0.011% of forward-return variance at 8h; both trivially small in
absolute terms). If the reversal effect were real but confined to the extreme deciles, R²_decile would
be materially larger than R²_linear because the flexible model can fit large tail deviations that a
straight line cannot. It isn't — the gain is 0.175pp against a 10pp bar.

**Taken together, C3.1 + C3.6 are a stronger, two-sided nail for C3's existence problem than either
alone:** there is no detectable BTC funding→reversal relationship on average across the whole
distribution (C3.1), and there is also no detectable relationship concentrated in the tails once you
give the model enough flexibility to find one (C3.6). The "maybe it's just a tail effect" escape hatch
that C3.1's own report flagged as unresolved is now closed. Per the EDA skill's guidance
(`14c-eda.md` Step 3.2) on atomic claims a hypothesis cannot survive without: this is not a downstream
nuance (shape refinement, mechanism, cost) surviving on top of a working existence result — it is a
second, independent existence-adjacent test on the same underlying relationship, and it also comes
back empty.

## What worries me about my own result (report even though it argues for the same verdict)

- **Decile 0 (most-negative funding) has by far the largest and most decile-specific mean move:
  +20.83bp, roughly 3x the magnitude of any other bucket.** This is directionally *consistent* with
  the claimed reversal mechanism for the negative tail (deeply negative funding → shorts paying
  longs, an over-crowded short → price reverts upward). If this single bucket were the whole story I
  would want to flag it as a genuine tail effect the R² comparison might be underselling — R²_decile
  is a global fit statistic and a single outlier bucket among ten can get diluted in the aggregate
  even when it is real bucket-level structure. But the gain over linear is still only 0.175pp even
  with this bucket included in the decile model (it is literally one of the ten group means the
  decile R² is built from), which means it is not enough on its own to move the needle against the
  pre-registered 10pp bar. I flag this so a reader does not later mistake "there's an interesting bar
  in the plot" for "the row was supported" — by the row's own rule, one large bucket amid otherwise
  flat/small-and-mixed-sign buckets does not clear a global-fit threshold, and the threshold is what
  was pre-registered, not eyeballing the biggest bar.
- **Decile 9 (most-positive funding) does not go the direction the reversal mechanism predicts.** The
  claim's mechanism (deeply positive funding → longs over-paying/over-crowded → price should fall) 
  would predict decile 9's mean forward return to be the most negative bucket. Instead it is +7.57bp,
  positive and the second-largest positive bucket. The two largest-magnitude negative buckets (4 and
  8, at −8.38bp and −13.58bp) sit in the *middle* of the distribution, not at the extreme. This
  scrambled, non-monotone pattern (positive, positive, positive, positive, negative, negative,
  positive, positive, negative, positive) is itself evidence against a clean tail-reversal shape —
  it looks like noise across deciles rather than a mechanism-consistent tail effect, which is
  additional (informal, not part of the pre-registered decision rule) support for the REFUTED verdict
  beyond the R² gain number alone.
- **This is BTC only, explore only, one funding-z construction (expanding, min_periods=90) and one
  decile-cut construction (expanding quantiles on the print series).** As with every other C3 row,
  a different coin, a different z-window, or the confirm window could in principle look different —
  this row does not test those alternatives and does not claim to.

## Cost

Not applicable — this is a shape/functional-form check on R², not a P&L comparison. Per
`04-costs.md` §4b, economics belongs to C3.9, downstream and conditional on C3.5. No spread is
measured in this dataset regardless; any cost figure elsewhere in this claim's chain is an estimate,
per that same section — noted here for completeness even though this row makes no cost claim.

## Files

- `cell_C3.6_rule.md` — pre-registered rule (written first; unchanged in this session)
- `cell_C3.6.py` — code (unchanged in this session; not re-run)
- `cell_C3.6_results.csv` — result table (from the original run)
- `cell_C3.6_decile_buckets_8h.csv` — headline-horizon decile bucket table (from the original run)
- `plots/cell_C3.6_decile_vs_linear.png` — plot (already produced by the original run; titled
  "C3.6 refuted: decile-dummy R2 beats linear-in-funding by 0.17pp vs 10pp bar (8h, explore)")
