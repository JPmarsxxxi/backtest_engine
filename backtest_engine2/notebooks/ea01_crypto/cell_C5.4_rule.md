# cell_C5.4 — rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C5.4`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C5.4 | C5 | shape | Is momentum present only at extreme imbalance or across the full range? | decile-dummy vs linear-in-ratio, same design as C1.5 | `sum_taker_long_short_vol_ratio`, `o/h/l/c` | - |

Belongs to claim **C5 — Taker-flow momentum** (`CLAIMS.md`): a change in
`sum_taker_long_short_vol_ratio` (perp, 5-min taker buy÷sell volume, a **flow**) predicts continuation
of perp returns over the next 5–60 minutes.

## Context from the two completed sibling reports (read first-hand, not taken on faith)

- **`cell_C5.1_report.md`** (existence): the raw ratio has genuine bar-to-bar variance (207,242
  distinct non-missing values, 0.005% stuck-repeat share) and a naive forward-fill through the ~15%
  BTC missingness does not flip the sign of ratio-vs-forward-return at any of the 4 pre-registered
  horizons. It also flags, as "the number that worries me": **all four raw-ratio Spearman ρ values
  are negative** (reversal-shaped, not the continuation direction C5's mechanism predicts), on the
  missing-bars-**excluded** treatment. This row inherits that same excluded-bars convention (see
  Construction, below) rather than the naive-fill treatment, since C5.1 already showed both agree in
  sign and excluded is the cleaner construction with no fill artifacts introduced.
- **`cell_C5.2_report.md`** (impostor): same-bar correlation (-0.0501) is 4.03x the next-bar
  correlation (-0.0124) — a real same-bar artifact, but structurally neutralized for any headline test
  in this pipeline because `G.forward_return` refuses `entry_lag<1` (confirmed live). Also flags,
  unregistered: **both same-bar and next-bar correlations are negative**, opposite the mechanical
  "aggressive buying lifts price" and the claim's stated continuation direction.
- **What this means for C5.4's design:** both siblings already show the *whole-distribution* raw
  correlation is small and negative (reversal-shaped), not the claimed positive continuation. C5.4 is
  not a re-test of that — it asks a different, orthogonal question: whether a flexible model (decile
  dummies) captures more shape than a straight line does, regardless of which direction that shape
  points. A negative linear correlation and a "no extra shape beyond linear" verdict are fully
  compatible; C5.4 does not re-litigate sign, direction, or "the effect" (that is C5.3's job).

## Named test and menu row

Menu: `skills/14c-eda.md`, floor question **#7 Shape** ("monotone across the range, or carried by one
tail or bucket?"), tool row **"X is monotone in Y"**: *"quantile sorts of Y, plot mean(X) by quantile
bin; least-squares fit on a custom basis matrix... judged by MSE... the parametric twin of the
quantile sort."* Same design as sibling row `C1.5` (linear-in-z vs decile-dummy comparison for
`count_long_short_ratio`) and directly reusing the already-executed sibling implementation of this
exact design, `cell_C3.6.py` (funding's shape row, which itself cites C1.5 as its template — no
`cell_C1.5.py` exists yet in this folder to copy from directly, so both C3.6 and this row build the
design straight from the menu row and the sub-claim table's wording).

## Construction (point-in-time)

- **Ratio representation:** the **raw ratio, no smoothing** — `sum_taker_long_short_vol_ratio` as-is.
  The sub-claim's own wording says "linear-in-**ratio**" (not linear-in-z), and C5.3's own
  pre-registered construction (per `SUBCLAIMS.md`'s C5 PIT-rule row: "PIT rule for the feature itself
  is trivial — raw bar value, no smoothing to select") is the raw ratio. This row uses the same
  untransformed feature so the shape question is asked about the same object C5.3 tests, not a
  different, unregistered representation (a z-score).
- **Missingness:** **excluded**, not forward-filled. C5.1 already established that filled vs excluded
  do not flip sign at any horizon, but excluded is the cleaner construction (no repeated/stale values
  manufacturing spurious "observations" inside the decile-cut construction) and matches C5.2's own
  primary construction.
- **Decile assignment (point-in-time, no lookahead):** deciles are cut on the ratio's own **non-missing
  observation sequence** (native 5-minute frequency — unlike C3.6's funding row, this ratio is already
  sampled every bar, so there is no equivalent risk of one stale print manufacturing thousands of
  artificially-independent 5-minute "observations"; no downsampling to a coarser print series is
  needed here). Cut points are **expanding quantile thresholds**, computed causally over the
  non-missing sequence only, inclusive of the current observation
  (`ratio.dropna().expanding(min_periods=7000).quantile(q)` for q in {0.1, ..., 0.9} — same
  expanding-window PIT principle `SUBCLAIMS.md` uses for C2's terciles and C3.6's deciles: "computed on
  an expanding window up to bar t, no lookahead into the split itself"). `min_periods=7000` is roughly
  29 days of non-missing 5-minute bars at ~85% coverage (244/day), matching C3.6's ~30-day warm-up in
  spirit. Each observation gets a decile label 0–9 by counting how many of its own expanding thresholds
  it exceeds (vectorised, not a per-row Python loop, for speed — same logic as C3.6, different
  implementation). Bars before the warm-up period, and bars where the ratio itself is missing, get no
  decile label and are dropped by the final `.dropna()` before either model is fit — this is the same
  "excluded" convention as the ratio itself, not a second, different missingness rule.
- **Forward return:** `G.forward_return(..., entry_lag=1)`. **Horizons:** all **four pre-registered C5
  horizons** — 5/15/30/60 min (1/3/6/12 bars @ 5-min) — per `SUBCLAIMS.md`'s own C5 PIT-rule row: *"No
  single horizon is pre-registered... this sweep is reported as a full curve across all four horizons,
  with no single headline number."* This row inherits that same no-headline stance rather than picking
  one horizon the way C3.6 picked 8h for funding (C3 does have a pre-registered headline hold; C5 does
  not). The shape comparison is therefore run **at each of the four horizons separately**, and the
  verdict below is built from the whole curve, not one picked cell.
- **Window:** explore only, 2020-09-01 → 2022-12-31 (fixed boundary, unchanged). BTC only (this row is
  not a replication check; ETH replication is C5.7).

## Models compared (at every one of the 4 horizons)

1. **Linear-in-ratio:** OLS of forward return on the continuous raw ratio (`fwd = a + b*ratio`). R² =
   squared Pearson correlation between ratio and forward return.
2. **Decile-dummy (nonparametric):** one-way ANOVA-style fit — forward return regressed on 10 decile
   indicator dummies (no continuous term); fitted value = that decile's own group mean. R² computed
   directly as `1 - (within-group SS / total SS)`.

No swept parameter beyond the fixed 4-horizon grid (no PIT-selected headline exists for it, per
`SUBCLAIMS.md`'s C5 PIT-rule row, quoted above). The ratio representation, missingness handling, decile
warm-up and window are fixed choices stated above, not swept.

## Supported / refuted / inconclusive — each with a number

A horizon's comparison is **trustworthy** only if all 10 deciles are populated **and** every decile
bucket has **n ≥ 1,000** 5-minute bars at that horizon (same sparsity floor as C3.6, so a higher
R²_decile cannot be a few noisy bucket means overfitting the comparison).

- **Supported if:** at **any** of the 4 horizons that is trustworthy, `R²_decile − R²_linear ≥ 0.10`
  (10 percentage points of additional variance explained by the flexible decile-dummy model over the
  linear term) — i.e. there is evidence, at that horizon, of shape the linear model misses (a
  tail/extreme-bucket-concentrated effect worth flagging), even if it does not hold at every horizon.
  Full curve is still reported regardless, and which horizon(s) support are named explicitly, never
  collapsed into "supported" without saying where.
- **Refuted if:** `R²_decile − R²_linear < 0.10` at **every** trustworthy horizon (verbatim sub-claim
  language, applied across the whole pre-registered horizon set rather than one cherry-picked horizon)
  — i.e. no evidence anywhere in the pre-registered horizon curve that the effect (whatever its sign or
  size) is concentrated in the tails rather than smoothly spread across the full range.
- **Inconclusive if:** **no** horizon is trustworthy (fewer than 10 populated deciles, or any decile
  bucket with n < 1,000, at all four horizons) — the decile side of the comparison cannot be trusted
  enough at any horizon to decide the row.

This is an OR-across-the-curve rule for "supported" and an AND-across-the-curve rule for "refuted" —
asymmetric on purpose: it matches the literal falsification text ("decile-dummy model does not beat
linear... " must hold everywhere to refute) without requiring a single pre-selected headline horizon,
which `SUBCLAIMS.md` explicitly says does not exist for C5's horizon sweep. This is a shape/R²-threshold
comparison, not a significance test with p-values, so the Bonferroni-over-4 correction `SUBCLAIMS.md`
prescribes for C5.3's IC/t-stat test does not mechanically apply here; it is noted, not silently
imported, and not needed for a fixed 10-percentage-point threshold rule.

## Cost

Not applicable — this is a shape/functional-form check on R², not a P&L comparison. Per `04-costs.md`
§4b, economics belongs to C5.8, downstream. No spread is measured in this dataset regardless; any cost
figure elsewhere in this claim's chain is an estimate, noted here for completeness even though this row
makes no cost claim.
