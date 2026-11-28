# cell_C4.1 — pre-registered rule

## Sub-claim (copied exactly from `SUBCLAIMS.md`, row C4.1)

| field | value |
|---|---|
| id | C4.1 |
| claim | C4 |
| floor question | existence |
| sub-claim | `sum_open_interest` 24h rate-of-change is nonzero-variance and not a step function (i.e., it actually moves smoothly enough to bucket, not dominated by data-pull artifacts) |
| falsified if | >20% of 24h-RoC observations are exactly 0.000 (suggesting stale/forward-filled reads, not real updates) |
| columns | `sum_open_interest` |
| depends on | - |

## Where this comes from

- **Named test:** none of `skills/14c-eda.md`'s Step-2 tool menu rows fit directly (there is no
  "is this ratio-of-change series a step function" row). This is an **off-menu** test built directly
  from the decomposition-floor question **#1 Existence** ("does the input exist, vary, and have enough
  usable coverage in our window? — catches degenerate columns, duplicate columns, coverage holes —
  before cells are spent on them"). `SUBCLAIMS.md` itself assigns C4.1 to the "existence" floor
  question and gives the exact falsification threshold (>20% exact zeros), so the decision rule below
  is copied verbatim from the sub-claims table, not invented here.
- This row also folds in C4's dropped "assumption" row per `SUBCLAIMS.md` §"Rows dropped in writing":
  *"the assumption that OI actually updates at meaningful granularity and the existence check of its
  variance are the same measurement here."* So this cell also stands in for that assumption check.
- Serves claim **C4** (`CLAIMS.md`): OI direction vs price direction predicts continuation/reversal.
  If the 24h RoC of `sum_open_interest` is dominated by stale/repeated reads, any later four-quadrant
  bucketing (C4.3) is bucketing noise, not real OI moves — this is a gate, not a side check.

## Swept parameter

`SUBCLAIMS.md`'s PIT table, row **C4**: *"OI rate-of-change lookback (1h/4h/24h) — Pre-registered at
**24h** (matches conventional OI-divergence framing). Causal rate-of-change, no centering. Other
lookbacks are explore-only robustness."*

- **Full grid:** 1h (12 bars @ 5-min), 4h (48 bars), 24h (288 bars).
- **Point-in-time rule:** the sub-claim's own text names "24h rate-of-change" explicitly — this cell's
  headline number is the 24h lookback. 1h and 4h are computed and reported alongside as **robustness
  only**, with no headline number attached to them, per the PIT table's own instruction.
- RoC construction: `RoC_t = OI_t / OI_{t-n} - 1`, causal (uses only `t` and `t-n`, no centering,
  no smoothing).

## Data / window

- Coin: **BTC** (`sum_open_interest` is on the metrics card for BTC and ETH; C4.1 does not name a
  coin, and C4's headline effect test (C4.3) is BTC — this existence gate is measured on the same
  coin as the effect it gates).
- Window: **explore only**, 2020-09-01 → 2022-12-31, per `SUBCLAIMS.md`'s explore/confirm boundary.
  This sub-claim has no dependency and is not the confirm-opening row (C3.5 opens confirm), so no
  confirm data is touched here.

## Decision rule — pre-committed before any code is run

Let `Z` = the fraction of finite (non-NaN) 24h-RoC observations that equal exactly 0.000 (using
`np.isclose(roc, 0.0, atol=1e-12)` — a genuinely-unchanged OI read, not a rounding artifact), computed
on BTC, explore window only, using `sum_open_interest`.

Let `coverage` = the fraction of explore-window bars for which `sum_open_interest` itself is
non-missing (needed to compute the RoC at all).

- **Supported if:** `Z <= 20%` AND the standard deviation of the finite 24h-RoC series is `> 0`
  (i.e., it is not literally a constant — a second, cheaper degeneracy check on top of the exact-zero
  count, since a column could clear the 20% zero-bar and still be near-constant elsewhere).
- **Refuted if:** `Z > 20%` — copied verbatim from `SUBCLAIMS.md`'s stated falsification threshold.
- **Inconclusive if:** `coverage < 50%` in the explore window — i.e., `sum_open_interest` itself is so
  sparse that a 24h RoC cannot be computed on enough of the window to answer the step-function
  question meaningfully, regardless of what `Z` comes out to. This is a distinct failure mode from the
  step-function question (coverage gap vs. genuine non-movement) and is reported separately if it
  binds.

No other threshold, number, or escape hatch is available after the code runs.
