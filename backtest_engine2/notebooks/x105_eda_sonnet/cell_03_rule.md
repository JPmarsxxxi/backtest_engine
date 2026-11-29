# cell_03 rule — C3.2 assumption (legs not redundant)

**Sub-claim (verbatim, decomposition table):** "Retail lean and top-trader lean are **not
redundant** — the mechanism needs them to carry different information." Falsified by:
corr(z(retail), z(top-trader)) > +0.5, or sign disagrees with #045's −0.120 on fresh measurement.

**Why it matters:** C3's spread = top-trader lean minus retail lean. If the two legs move together,
differencing cancels shared signal along with shared noise, leaving little — the opposite of the
claimed cancel-noise/isolate-signal mechanism.

**14c menu row:** off-menu. Floor Q2 "assumption" has no Step-2 tool row of its own (nearest listed
row, "X predicts forward Y" IC, is for a lagged relationship; this is contemporaneous). Adapted:
Pearson + Spearman correlation between the two legs, run on both raw levels and a rolling z-score.

**Note on z-scoring:** Pearson/Spearman correlation is invariant to a *single, whole-series* affine
transform of each variable — a static full-EXPLORE z-score would give the identical number as the
raw-level correlation, so it is not run as a separate test. A **rolling** z-score (different
mean/std subtracted at each t) is not a whole-series affine transform and can differ from the raw
number — that is the actual test the decomposition's "corr(z(retail), z(top-trader))" wording calls
for, since it matches how the spread itself will be built at C3.5+.

**Data:** BTC EXPLORE (2020-09-01→2021-12-31), `count_long_short_ratio` (retail),
`sum_toptrader_long_short_ratio` (top-trader), via fresh `G.load` (same pattern as cell_01/02).

**Parameter statement:** rolling window = 2016 bars (~7 calendar days), `min_periods`=2016, fixed
ex ante from calendar units, not tuned on the result. **Provisional** — one point of the grid C3.11
will sweep formally; this cell does not select it as a final spec, only uses it to run this one test.

## Decision thresholds (pre-committed, not revised after seeing output)

Verdict is decided on **corr(z(retail), z(top-trader))**, the rolling-window Pearson number, per the
decomposition's exact wording. Raw-level Pearson/Spearman and rolling Spearman are reported as
context/robustness, not as the decision variable.

- **REFUTED**: corr(z-rolling) **> +0.5** — legs share a strong common mode; matches the
  decomposition's own falsifier exactly, unrevised.
- **SUPPORTED**: corr(z-rolling) **≤ −0.05** — materially negative, same sign as #045's tier-3
  −0.120, replicated fresh at tier-1.
- **INCONCLUSIVE**: **−0.05 < corr(z-rolling) ≤ +0.5** — no clear common mode either way; does not
  hit the redundancy failure, but does not clearly replicate #045's sign either.

## Pre-committed likelihood ratios on P(C3)

- **SUPPORTED**: LR ≈ 1.4 (matches BELIEFS.md's own tier-1 calibration for a fresh replication of
  #045's sign — same order as the #045 citations already logged there).
- **REFUTED**: LR ≈ 0.15 — an assumption-floor failure is close to fatal for this construct
  (differencing would be canceling signal, not isolating it); not zero, since attribution (C3.4)
  could in principle still show one leg alone carries an effect the spread damages.
- **INCONCLUSIVE**: LR ≈ 0.9 — mild negative update (a clean prior tier-3 replication did not
  clearly repeat), proceed to C3.3 with the caveat carried forward explicitly.
