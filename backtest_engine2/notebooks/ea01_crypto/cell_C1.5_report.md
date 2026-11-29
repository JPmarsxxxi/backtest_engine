# cell_C1.5 — report

## Sub-claim tested

`SUBCLAIMS.md` row **C1.5** (floor question: "shape"): *Is the reversal linear across deciles or
extreme-decile-only (a tail effect)? Regress forward return on raw z (linear) vs decile dummies
(nonparametric), compare fit.* Falsified if decile-dummy model does not beat linear-in-z by ≥10%
variance explained. Belongs to **C1 — Retail-crowd fade** (`CLAIMS.md`).

## Test

Menu: `skills/14c-eda.md`, floor question **#7 "Shape"**, tool row **"X is monotone in Y"**
(quantile-sort / custom-basis least-squares comparison). Same design as sibling row `C3.6`
(`funding`'s own shape row for C3): linear-in-z OLS (R² = squared Pearson correlation) vs. one-way
decile-dummy ANOVA fit (R² = 1 − within-group SS / total SS). Full construction pre-registered in
`cell_C1.5_rule.md` before any code was written:

- `count_long_short_ratio` (BTC), 7-day **trailing causal** z-score (2016 bars, min_periods=288) —
  identical construction to `cell_C1.1`/`cell_C1.4`, the pre-registered lookback from `SUBCLAIMS.md`'s
  C1 PIT-rule table.
- Decile cut: **static**, computed once from the full explore-window distribution of that z-score
  (`pd.qcut`, 10 equal-count buckets) — the same static, full-window quantile-cut convention
  `cell_C1.4_rule.md` already established for this z-score, extended from 5 buckets to 10.
- Forward return: **headline 144 bars = 12h**, `entry_lag=1` — matching `cell_C1.4`'s own stated
  horizon, since this row characterizes the shape of the effect C1.4 already measured there. 6h and
  24h (C1.1's other two horizons) run as robustness only, no headline number attached.
- Window: explore only, 2020-09-01 → 2022-12-31.

## Results

| horizon | bars | n | R²_linear | R²_decile | gain (pp) | buckets present | min bucket n | beats 10pp bar? |
|---|---|---|---|---|---|---|---|---|
| 6h (robustness) | 72 | 238,469 | 0.7108% | 0.7045% | **−0.006pp** | 10/10 | 23,781 | No |
| **12h (headline)** | 144 | 238,397 | 0.9889% | 1.0268% | **0.038pp** | 10/10 | 23,741 | **No** |
| 24h (robustness) | 288 | 238,253 | 1.1016% | 1.2296% | 0.128pp | 10/10 | 23,693 | No |

All 10 deciles are populated at every horizon and every bucket clears the n≥1,000 sparsity floor by
a wide margin (min bucket n = 23,741 at 12h, ~24x the floor) — the "buckets trustworthy"
precondition holds, so the row resolves to a decision rather than inconclusive.

Decile-bucket mean forward returns at the headline 12h horizon (full explore sample, bp):

| decile | 0 (most net-short) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 (most net-long) |
|---|---|---|---|---|---|---|---|---|---|---|
| n | 23,855 | 23,854 | 23,854 | 23,854 | 23,854 | 23,854 | 23,741 | 23,822 | 23,854 | 23,855 |
| mean fwd (bp) | **+52.99** | +14.90 | +32.12 | +17.76 | −0.38 | −5.39 | −13.83 | −14.06 | −6.89 | **−50.29** |

## Verdict against the pre-registered rule

**REFUTED.** At the headline 12h horizon, `R²_decile − R²_linear = 0.00038` — 0.038 percentage
points, against the 0.10 (10pp) bar the rule requires. This is roughly **260x below the bar**, not
a close call. The buckets-trustworthy precondition is satisfied (10/10 populated, min n = 23,741 ≫
1,000 floor), so this is a clean refutation, not an inconclusive default. The gain is negative at 6h
and only 0.128pp at 24h — no horizon in the pre-registered 6–24h band comes remotely close to
flipping this verdict.

Per the sub-claim's own parenthetical framing ("i.e. no evidence of tail-only behavior worth
separately flagging"), **REFUTED here means the opposite of a tail-only effect**: the flexible
decile-dummy model, which could in principle fit any nonlinear or extreme-bucket-only pattern the
linear model would miss, explains essentially no more of the variance than the straight line does.
Whatever effect exists in this z-range is **not** concentrated in one or two extreme buckets.

## What this means for C1

This closes the specific worry `cell_C1.4_report.md` flagged: at quintile resolution, C1.4 found
Q2 (+32.77bp) larger than Q1 (+23.65bp) in its non-overlapping decision sample, a wrinkle that
defeats *strict* monotonicity and was named explicitly as "exactly the kind of shape question C1.5
exists to test formally." At decile resolution, on the full explore sample, the bucket-mean pattern
is close to monotonically declining from decile 0 (+52.99bp) to decile 9 (−50.29bp) — decile 2
(+32.12bp) sitting above decile 1 (+14.90bp) is a small, single-bucket wobble similar in character
to C1.4's Q2 bump, and decile 8 (−6.89bp) sitting slightly above decile 7 (−14.06bp) is another
small wobble on the other end — but neither is large enough, nor is any bucket extreme enough
relative to its neighbours, to give the nonparametric model a material edge over the straight line.
**The formal test says the effect (small as it is — R² ~1%, consistent with the ~0.08 Spearman IC
already measured in `cell_C1.1`) is broadly linear across the crowd-ratio range, not a tail effect
and not meaningfully non-monotone once averaged over the full sample rather than five non-overlapping
buckets.** This is a reassuring shape finding for C1's "the effect" row, not a new problem, though it
does not change C1.4's own already-thin significance margin, which this row does not re-test.

## What worries me about my own result — flagged, not dropped

1. **Sample-construction mismatch with C1.4, disclosed rather than smoothed over.** This row's decile
   bucket means are computed on the **full, overlapping explore sample** (every 5-minute bar), the
   same convention `cell_C3.6` used for its own shape row. `cell_C1.4`'s headline quintile means
   (Q1 +23.65bp, Q2 +32.77bp) came from a **non-overlapping** decision sample (n=1,656, one
   observation per 12h window) specifically to avoid inflated significance. The two are not
   apples-to-apples: recombining this row's deciles into quintiles (0+1 → Q1 ≈ +33.9bp, 2+3 → Q2 ≈
   +24.9bp, full-sample) actually reverses which of the two buckets is larger relative to what C1.4
   reported on its non-overlapping sample. This is a genuine, unreconciled discrepancy between the
   two cells' quintile orderings — driven by the different sampling method (full-overlap vs.
   non-overlapping), not by an error in either cell as far as I can tell. It does not change this
   row's own R²-gain verdict (which is a full-sample descriptive comparison, not a significance test
   on a non-overlapping subsample, and the 260x margin below the bar leaves no realistic room for a
   sampling-method change to flip it), but a reader stacking C1.4's and C1.5's bucket tables side by
   side should not expect them to agree bucket-for-bucket.
2. **The R² magnitudes are small in absolute terms (0.7%–1.2%) at every horizon.** This is consistent
   with, not contradictory to, `cell_C1.1`'s existence finding (|IC| 0.063–0.083, i.e. a real but
   modest rank correlation) — a ~1% R² is what a correlation of that magnitude implies (Pearson R²
   here, Spearman IC there, so not a direct algebraic match, but the same order of magnitude). The
   shape question this row answers is *relative* (does a flexible model beat a linear one), not
   whether the effect is large — C1.4's economic-magnitude question and C1.9's cost question are the
   rows that address size, not this one.
3. **No significance/t-stat is attached to the R²-gain number itself**, by design (the pre-registered
   rule is a variance-explained comparison, not a hypothesis test on the gap) — same convention as
   `cell_C3.6`. This means a small residual gain (0.038pp at 12h) is being compared to a hard 10pp
   threshold with no standard error reported around either R², which is appropriate for this row's
   specific falsification wording but should not be read as "the gain is statistically indistinguishable
   from zero with p-value X" — no such test was run or promised.
4. **Cost sanity:** not applicable. This is a shape/functional-form check on R², not a P&L
   comparison, per `04-costs.md` §4b. Economics belongs to C1.9, downstream and conditional on C1.4.
   No spread is measured in this dataset regardless; noted for completeness even though this row
   makes no cost claim.

## Files

- Rule (written first): `cell_C1.5_rule.md`
- Code: `cell_C1.5.py`
- Results tables: `cell_C1.5_results.csv`, `cell_C1.5_decile_buckets_12h.csv`
- Plot: `plots/cell_C1.5_decile_vs_linear.png` (titled "C1.5 refuted: decile-dummy R2 beats
  linear-in-z by 0.04pp vs 10pp bar (12h, explore)")
