# cell_C7.4 — pre-registered rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C7.4`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C7.4 | C7 | shape | Monotonic across deciles or top-decile-only | Spearman rank correlation between RoC decile and forward vol <0.6 | `sum_open_interest`, `o/h/l/c` | - |

Belongs to claim **C7 — Open-interest buildup → volatility spike (fragility)** (`CLAIMS.md`): a rapid
rise in `sum_open_interest` (rate of change, BTC) predicts a spike in forward realized volatility,
because a fast leverage buildup means more forced-liquidation fuel once a move starts.

## Context: what this row does and does not depend on

`SUBCLAIMS.md`'s dependency column lists `-` for C7.4 — it does not formally depend on C7.3 (the
top-vs-bottom-decile effect test), and C7.3 has not been run yet in this folder (`RUN_STATE.json`:
C7.3 state = `pending`). This row is measured independently: it builds its own decile sort of the
same pre-registered construction, rather than reusing a C7.3 output file that does not exist yet.
It **does** build directly on `cell_C7.1`'s audited constructions (read first-hand, `cell_C7.1_report.md`
and `cell_C7.1.py`), reusing its exact RoC and forward-vol formulas rather than re-deriving them, since
C7.1 already independently verified both are causal and non-degenerate.

## Named test and menu row

Menu: `skills/14c-eda.md`, floor question **#7 Shape** ("monotone across the range, or carried by one
tail or bucket?"), tool row **"X is monotone in Y"**: *"quantile sorts of Y, plot mean(X) by quantile
bin ... judged by MSE ... the parametric twin of the quantile sort."* This row implements the quantile-
sort side of that menu entry directly (mean forward vol per decile bucket, then rank-correlate the
bucket index against the bucket mean) because the sub-claim's own falsification text names the exact
statistic to use — **Spearman rank correlation between RoC decile and forward vol** — rather than the
R²-gain design used by sibling shape rows C1.5/C3.6/C5.4 (those rows' own falsification text asks for
an R² gain instead; C7.4's asks for a rank correlation; each row is measured by the statistic its own
falsification clause names, not by copying a sibling's design wholesale).

## Construction (point-in-time)

- **Coin: BTC**, same coin as C7.1 and C7's own headline effect test C7.3 (`SUBCLAIMS.md`: "explore,
  BTC").
- **Window: explore only**, 2020-09-01 → 2022-12-31 (fixed boundary, unchanged across this run).
- **OI zero-artifact handling (decided here, stated explicitly):** `DATA_CARD.md` documents
  `sum_open_interest` reading exactly `0.0` on 127 BTC bars in explore across 3 dated episodes
  (2021-05-22 04:25→05:10, 2022-03-07 15:30→2022-03-08 01:05, 2022-03-08 07:10), confirmed
  independently by `cell_C4.1` and again by `cell_C7.1` (which found 133 finite 12h-RoC observations
  with |RoC|>0.5, max +9.58, driven by division through/near zero — the same artifact, not real OI
  moves). **My approach:** set `sum_open_interest` to `NaN` on exactly those 127 timestamped bars
  *before* computing any RoC. Because the RoC formula (`OI_t / OI_{t-144} - 1`) reads both the current
  bar and the bar 144 steps back, nulling the source bars automatically NaNs every RoC observation
  whose numerator or denominator would have touched a contaminated bar (roughly a 144-bar penumbra
  around each episode, not just the 127 source bars) — no zero and no near-zero-denominator ratio
  enters the decile sort. This is stricter than a post-hoc `|RoC|>0.5` filter (which cell_C7.1's own
  report flagged as the minimum needed) because it removes the contamination at the source rather than
  by an arbitrary magnitude cutoff chosen after seeing the RoC distribution.
- **RoC (12h, pre-registered `SUBCLAIMS.md` PIT value for C7):** `RoC_t = OI_t / OI_{t-144} - 1`,
  144 bars = 12h at 5-min bars, causal (uses only `t` and `t-144`, no centering) — identical formula to
  `cell_C7.1`.
- **Forward realized vol (4h, pre-registered PIT value for C7):** identical construction to
  `cell_C7.1`, independently causality-audited there (0/500 sampled-row mismatches, earliest bar used
  always `t+entry_lag+1`): 5-min log returns `r_i = log(bar_close_i) - log(bar_close_{i-1})`,
  `fwd_rv_t = sqrt(sum_{k=1}^{48} r_{t+entry_lag+k}^2)`, `entry_lag=1`. Not re-audited here — reused as
  a verified building block, per C7.1's own report naming this exactly as C7.3's (and by extension any
  other C7 effect/shape row's) job to consume, not re-derive.
- **Decile assignment (point-in-time, no lookahead):** deciles cut directly on the 12h-RoC series
  itself (already at native 5-min resolution — unlike `funding`, there is no lower-frequency print to
  cut on separately, so no C3.6-style print-vs-panel distinction applies here) using **expanding
  quantile thresholds**, inclusive of the current bar, `min_periods=8640` (~30 days of 5-min bars,
  matching the ~30-day warm-up used for C3.6's expanding-quantile funding deciles, translated from
  8-hourly prints to 5-minute bars) — `roc.expanding(min_periods=8640).quantile(q)` for
  q ∈ {0.1, ..., 0.9}, each bar's decile label = count of its own expanding thresholds it exceeds
  (0–9). This is the same PIT principle `SUBCLAIMS.md` already uses for C2's terciles and C3.6's
  funding deciles: no bar's decile label uses information from bars after it.

## Statistic and decision rule

For each of the 10 decile buckets (0 = most negative/smallest RoC .. 9 = most positive/largest RoC),
compute:
- `n` = count of (decile, forward-vol) pairs with both finite,
- `mean_fwd_vol` = mean of `fwd_rv` within that bucket.

**Headline statistic:** Spearman rank correlation between the ordered decile index (0..9, an already-
monotone integer sequence) and the corresponding `mean_fwd_vol` (10 points), via
`scipy.stats.spearmanr`. This directly answers "is forward vol increasing monotonically across the
RoC deciles, or is the pattern driven by one bucket (most likely decile 9) with the rest flat/scrambled?"
— a genuinely monotone buildup→vol-spike relationship produces a high rank correlation across all 10
points; a top-decile-only (tail) effect produces a low one, because 9 of the 10 points would not be
ordered consistently with their rank even though the true tail effect might still be large in absolute
terms.

**Robustness reported, not decision-driving:** (a) the same Spearman statistic computed at the
**quintile** resolution (5 buckets) as a coarser check that a low decile-level correlation is not
merely small-n noise across 10 thinly-populated deciles; (b) a full bar-level Spearman IC between raw
(non-bucketed) RoC and `fwd_rv` across the whole explore sample, for context against C7.2/C7.3's own
whole-distribution numbers — this is **not** the pre-registered statistic and does not by itself
decide this row, since the sub-claim's own text specifically names "RoC decile" (the bucketed
construction), not the raw series.

## Supported / refuted / inconclusive

- **Supported if:** all 10 deciles are populated with **n ≥ 1,000** each (bucket-mean trustworthiness
  floor, same convention as C3.6/C5.4) **and** the headline 10-point Spearman rank correlation between
  decile index and `mean_fwd_vol` is **≥ 0.6**.
- **Refuted if:** the bucket-trustworthiness floor is cleared (10/10 populated, n≥1,000 each) **and**
  the headline Spearman rank correlation is **< 0.6** — verbatim sub-claim language.
- **Inconclusive if:** fewer than 10 distinct decile labels are populated, or any populated decile has
  **n < 1,000** at the 12h/4h headline construction (bucket means too noisy to trust the correlation
  built from them) — reported as inconclusive rather than forced into supported/refuted.

No other threshold, number, or escape hatch is available after the code runs.

## Cost

Not applicable — this is a shape/functional-form check on a volatility-magnitude construction, not a
P&L comparison. Per `04-costs.md` §4b and `SUBCLAIMS.md`'s own C7.7 (dropped in writing: a pure vol-
magnitude claim has no direct P&L without a strategy wrapper), no cost claim is made by this row.
