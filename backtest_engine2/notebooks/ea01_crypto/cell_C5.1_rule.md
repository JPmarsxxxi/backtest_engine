# cell_C5.1 — rule (written before any code)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row C5.1)

| field | value |
|---|---|
| id | C5.1 |
| claim | C5 |
| floor question | existence |
| sub-claim | `sum_taker_long_short_vol_ratio` has genuine bar-to-bar variance and is not dominated by the ~14-28% missingness (BTC 86.06%/ETH 72.71%) in a way that would bias a naive forward-fill |
| falsified if | forward-filled bars, if included, change the headline sign relative to missing-bars-excluded |
| columns | `sum_taker_long_short_vol_ratio` |
| depends on | - |

Serves claim **C5** (`CLAIMS.md`): taker-flow momentum. If the column is degenerate (near-constant,
stuck-repeat dominated) or if a naive forward-fill through the ~14% BTC gap flips the sign of the
ratio's relationship with forward return, then C5.3 ("the effect") is either bucketing noise or
bucketing a missingness artifact, not a genuine flow signal. This is a gate, not the effect test.

## Where this comes from

- **Named test:** no single row of `skills/14c-eda.md`'s Step-2 tool menu covers "does this column's
  missingness bias a naive fill." This is **off-menu**, built from decomposition-floor question **#1
  Existence** ("does the input exist, vary, and have enough usable coverage in our window? — catches
  degenerate columns... coverage holes"), the same floor item C4.1 used for `sum_open_interest`. The
  second half (forward-fill sign-bias) is this row's own addition to that floor item, specific to a
  ~14-28% missingness column, and the exact falsification text is copied verbatim from
  `SUBCLAIMS.md`. Where a headline-style comparison is needed (part B below), the closest menu row is
  "X predicts forward Y" → IC (Spearman) at a horizon — reused here as the yardstick for "does the
  sign change," not as C5.3's own effect test.

## Design, decided before running anything

**Part A — genuine bar-to-bar variance** (does the raw ratio actually move, or is it a near-constant
/ step function that would look like a signal only because whole stretches repeat one stale reading):

- Coin: **BTC**, window: **explore only** (2020-09-01 → 2022-12-31, `SUBCLAIMS.md`'s fixed boundary).
- On the **non-missing** raw `sum_taker_long_short_vol_ratio` values only:
  - number of distinct values,
  - standard deviation,
  - **stuck-repeat share**: fraction of non-missing bars whose value is exactly equal (via
    `np.isclose`, `rtol=0, atol=1e-12`) to the immediately preceding non-missing bar's value — a
    column that is secretly a rarely-updated snapshot would show a high share here even with
    "enough" distinct values overall.

**Part B — does a naive forward-fill through the missing bars flip the sign of the ratio's
relationship with forward return, relative to excluding those bars** (the falsification text,
literally):

- Same coin/window as Part A.
- Forward return: `G.forward_return(df, "bar_close", "bar_close", horizon, RUN, CELL, entry_lag=1)`
  at all **four pre-registered C5 horizons** (5/15/30/60 min = 1/3/6/12 bars @ 5-min), per
  `SUBCLAIMS.md`'s C5 PIT-rule row: *"No single horizon is pre-registered... reported as a full curve
  across all four horizons, with no single headline number."* This row inherits that same
  no-single-horizon stance — the sign comparison is run **at each of the four horizons separately**,
  not collapsed to one pick, so that a flip hiding at one horizon cannot be averaged away.
- **Treatment EXCLUDED:** pair the raw ratio (NaN where missing, never filled) with forward return;
  Spearman correlation drops NaN rows pairwise — this *is* "missing-bars-excluded."
- **Treatment FILLED:** `ratio.ffill()` with **no limit** (the naive, worst-case forward-fill the
  falsification text describes — carry the last known reading forward through the entire gap, however
  long), then pair with the same forward return series, dropping only rows where the forward return
  itself is undefined (end-of-sample).
  - Forward-filling the predictor with only past values is causal by construction (no future
    information enters); this test is about **bias from staleness**, not about lookahead.
- Metric per horizon per treatment: Spearman ρ, its t-stat (`t = ρ√((n-2)/(1-ρ²))`), and n.
- **Noise floor:** |ρ| < 0.005 is treated as indistinguishable from zero — a "sign" on a
  near-zero correlation is not a meaningful sign to compare.
- **Minimum n:** each treatment/horizon cell needs ≥2,000 paired observations to be read at all.

## Supported / refuted / inconclusive — each with a number

- **Supported if:** Part A clears (distinct non-missing values ≥ 50, stuck-repeat share < 50%, std >
  0) **and**, in Part B, at every one of the 4 horizons where **both** treatments clear the noise
  floor (|ρ| ≥ 0.005) **and** the n-floor (≥2,000), `sign(ρ_filled) == sign(ρ_excluded)`. Horizons
  where either treatment is below the noise/n floor are reported but do not count against this rule
  (nothing to flip).
- **Refuted if:** Part A fails outright (distinct values < 50, OR stuck-repeat share ≥ 50%, OR std =
  0 — i.e. the column is a step function, not a genuinely moving flow ratio) **OR**, in Part B,
  `sign(ρ_filled) != sign(ρ_excluded)` at **any** of the 4 horizons where both treatments clear the
  noise and n floors — copied directly from the sub-claim's own falsification text ("forward-filled
  bars, if included, change the headline sign relative to missing-bars-excluded"), applied per-horizon
  rather than to one cherry-picked horizon.
- **Inconclusive if:** Part A clears, but in Part B **every** horizon has at least one treatment below
  the noise floor or the n floor (i.e. there is no horizon at which the sign comparison is meaningful
  either way) — reported as inconclusive on the missingness-bias half specifically, with Part A's
  result still reported and standing on its own.

No other threshold, number, or escape hatch is available after the code runs.
