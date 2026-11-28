# cell_C3.6 — rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C3.6`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C3.6 | C3 | shape | Linear-in-funding vs extreme-decile-only reversal (same design as C1.5) | decile-dummy model does not beat linear-in-funding by ≥10% variance explained | `funding`, `o/h/l/c` | - |

Belongs to claim **C3 — Funding-extremity reversal** (`CLAIMS.md`): a deeply positive/negative
`funding` (8-hourly, BTC) predicts reversal of the BTC perp's return over the next 8–48h.

## Context from the sibling cell that ordered this one

`cell_C3.1_report.md` (independently verified) measured the raw whole-distribution Spearman IC
between causal-expanding-z `funding` and forward BTC return at 8h/24h/48h on explore and found
**REFUTED** — max |IC| = 0.0087 against a 0.03 bar, at every horizon, not close. That cell's own
report explicitly notes: "A raw linear/rank correlation across the whole distribution being flat is
compatible with a real effect concentrated only in the extreme tail (the shape question, C3.6)."
This cell is exactly that follow-up. **A SUPPORTED verdict here would not contradict C3.1** — it
would mean the reversal effect, if real, is tail-only and invisible to a whole-distribution rank
correlation. A REFUTED verdict here, on top of C3.1's own refutation, would mean there is no evidence
of the claimed reversal anywhere in the distribution — neither on average nor in the tails — which is
a stronger, additional nail for C3's existence problem, not a restatement of C3.1.

## Named test and menu row

Menu: `skills/14c-eda.md`, floor question **#7 Shape** ("monotone across the range, or carried by
one tail or bucket?"), tool row **"X is monotone in Y"**: *"quantile sorts of Y, plot mean(X) by
quantile bin; least-squares fit on a custom basis matrix you have a reason to expect
(`np.linalg.lstsq`), judged by MSE ... the parametric twin of the quantile sort."* Same design as
sibling row `C1.5` (linear-in-z vs decile-dummy comparison for `count_long_short_ratio`) — no
`cell_C1.5.py` exists yet in this folder to copy from, so the design is built here directly from the
menu row and the sub-claim table's own wording, not off-menu.

## Construction (point-in-time)

- **Funding representation:** the same causal **expanding z-score** used by `cell_C3.1` and every
  other C3 row — `funding` (BTC, 8-hourly) z-scored with expanding mean/std computed print-by-print,
  inclusive of the current print, `min_periods=90` (~30 days). This is the pre-registered PIT
  construction for "funding" throughout C3 (`SUBCLAIMS.md`'s C3 PIT-rule row: "on an expanding
  z-score"); the sub-claim's word "funding" is read as this z, not the raw 8-hourly rate, for
  consistency with every other C3 row rather than introducing a second, uncompared representation.
- **Alignment to the 5-minute BTC panel:** last **published** value only (`ffill`), identical to
  `cell_C3.1`.
- **Decile assignment (point-in-time, no lookahead):** deciles are cut on the **8-hourly print series
  itself** (not the ffilled 5-minute panel, to avoid one funding print manufacturing thousands of
  artificially-independent-looking 5-minute "observations" inside the cut construction) using
  **expanding quantile thresholds** computed print-by-print, inclusive of the current print
  (`z.expanding(min_periods=90).quantile(q)` for q in {0.1, ..., 0.9}) — same expanding-window PIT
  principle `SUBCLAIMS.md` already uses for C2's terciles ("computed on an expanding window up to bar
  t, no lookahead into the split itself"). Each print gets a decile label 0–9 by counting how many of
  its own expanding thresholds it exceeds. The decile label is then ffilled onto the 5-minute grid
  exactly like the z-score itself.
- **Forward return:** `G.forward_return(..., entry_lag=1)`. **Horizon:** the grid is the same three
  used throughout C3 — 8h (96 bars) / 24h (288 bars) / 48h (576 bars). **PIT rule for which one is
  the headline:** primary/headline = **8h**, because 8h is the specific hold period `SUBCLAIMS.md`'s
  C3 PIT-rule row pre-registers for "the effect" itself (C3.5: "hold to next funding print (8h) then
  re-evaluate") — this shape row exists to characterize the functional form of *that* effect, not a
  new, unregistered horizon choice. 24h/48h are run and reported as robustness only, with no headline
  number attached, matching how C3.1 itself flagged sign instability across horizons.
- **Window:** explore only, 2020-09-01 → 2022-12-31 (fixed boundary, unchanged).

## Models compared (at the headline 8h horizon, and as robustness at 24h/48h)

1. **Linear-in-funding:** OLS of forward return on the continuous z (`fwd = a + b*z`). R² reported
   is the squared Pearson correlation between z and forward return (equivalent to simple-OLS R²).
2. **Decile-dummy (nonparametric):** one-way ANOVA-style fit — forward return regressed on 10 decile
   indicator dummies (no continuous term), i.e. fitted value = that decile's own group mean. R²
   computed directly as `1 - (within-group SS / total SS)`.

No swept parameter is unique to this row beyond the horizon choice above (fixed grid, PIT rule
stated). The z-construction, alignment and window are inherited fixed choices from C3.1/C3.5, not
swept here.

## Supported / refuted / inconclusive

- **Supported if:** at the headline 8h horizon, `R²_decile − R²_linear ≥ 0.10` (10 percentage points
  of additional variance explained by the flexible decile-dummy model over the linear term) **and**
  every one of the 10 decile buckets has **n ≥ 1,000** 5-minute bars at that horizon (a floor so a
  higher R² isn't just a few sparsely-populated, noisy bucket means overfitting the comparison).
- **Refuted if:** at the headline 8h horizon, `R²_decile − R²_linear < 0.10` (verbatim sub-claim
  language: "decile-dummy model does not beat linear-in-funding by ≥10% variance explained").
- **Inconclusive if:** any of the 10 decile buckets at the 8h horizon has **n < 1,000** bars (bucket
  too sparse to trust its mean as a stable input to R²_decile), or fewer than 10 distinct decile
  labels are actually populated (quantile ties collapsing buckets, e.g. from a heavily-repeated
  funding value) — in either case the decile-dummy side of the comparison is not trustworthy enough
  to decide the row, reported as inconclusive rather than forced into supported/refuted.

## Cost

Not applicable — this is a shape/functional-form check, not a P&L comparison. Per `04-costs.md` §4b,
economics belongs to C3.9, downstream and conditional on C3.5.
