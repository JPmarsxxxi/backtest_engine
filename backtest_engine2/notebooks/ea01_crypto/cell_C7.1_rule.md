# cell_C7.1 — pre-registered rule

## Sub-claim (copied exactly from `SUBCLAIMS.md`, row C7.1)

| field | value |
|---|---|
| id | C7.1 |
| claim | C7 |
| floor question | existence |
| sub-claim | 12h `sum_open_interest` RoC has genuine variance (same check as C4.1, reused parameter) and forward 4h realized volatility (from `o/h/l/c`) is computed causally (using only information up to the forecast point, no centered vol) |
| falsified if | RoC dominated by exact-zero reads (>20%), OR realized-vol construction found to use any bar beyond the causal window |
| columns | `sum_open_interest`, `o/h/l/c` |
| depends on | - |

This sub-claim has **two independent parts**, both must be checked, both can independently trigger
refutation per the falsification clause above (it is an "OR").

## Where this comes from

- **Part A (OI RoC existence):** same test as `cell_C4.1` (already run, in this same folder), reused
  verbatim, with the lookback changed from 24h (C4's parameter) to **12h** (C7's own pre-registered
  buildup lookback, `SUBCLAIMS.md`'s PIT table: *"Pre-registered at 12h buildup → 4h forward realized
  vol"*). No menu row in `skills/14c-eda.md` fits directly (there is no "is this RoC a step function"
  test); this is the same **off-menu, decomposition-floor-question-#1 ("Existence")** test as C4.1,
  built from descriptive coverage/degeneracy stats, not a named statistical test.
- **Part B (forward-vol causality audit):** this is a **code-correctness audit**, not a statistical
  test — nothing in the Step-2 menu tests "was this feature engineered without lookahead," because
  that is a construction question, not a distributional one. It serves the decomposition-floor
  question **#1 Existence** again (the "computed causally" clause is part of the *existence of the
  input* — a mis-built forward-vol series does not exist as a valid target, it exists as a leakage
  artifact) and is the direct analogue of `DATA_CARD.md`'s own stated trap: *"`t` is the bar's OPEN...
  pairing a ratio stamped at `t` with `c` from the same row... uses five minutes of the future."*
  C7's headline effect test (C7.3, not this row) depends on this target being genuinely forward-only;
  if it is not, C7.3 is unusable before it is even run — this is a gate, not a side check.
- Serves claim **C7** (`CLAIMS.md`): OI buildup predicts a forward realized-vol spike. If the buildup
  measure is dominated by stale reads, or the "forward" vol target secretly contains information from
  at-or-before the signal bar, C7.3's headline decile test would be measuring an artifact, not the
  claim.

## Swept parameter

`SUBCLAIMS.md`'s PIT table, row **C7**: *"OI rate-of-change lookback (4h/12h/24h) and vol-spike
horizon (1h/4h/12h) — Pre-registered at 12h buildup → 4h forward realized vol. Grid over the other 8
combinations is explore-only, reported as a heatmap, no cherry-picked cell promoted."*

- **Full grid:** RoC lookback ∈ {4h=48 bars, 12h=144 bars, 24h=288 bars} × vol horizon ∈ {1h=12 bars,
  4h=48 bars, 12h=144 bars} — 9 combinations total.
- **Point-in-time rule:** the sub-claim's own text names the pair explicitly — **12h RoC lookback,
  4h forward realized-vol horizon** — this is the only combination C7.1 measures. The other 8 cells of
  the grid are C7.3/C7.4's business (the effect / shape), not existence — this row does not sweep.
- RoC construction: `RoC_t = OI_t / OI_{t-144} - 1`, causal (uses only `t` and `t-144`, no centering).
- Forward realized-vol construction: 5-min log returns `r_i = log(bar_close_i) - log(bar_close_{i-1})`;
  `fwd_rv_t = sqrt(sum_{k=1}^{48} r_{t+entry_lag+k}^2)` with `entry_lag=1` — i.e. the vol window starts
  the bar *after* the lagged entry point and runs 48 bars (4h) forward, never touching bar `t` itself
  or anything before it.

## Data / window

- Coin: **BTC** (C7's headline effect test, C7.3, is BTC; this existence gate is measured on the same
  coin as the effect it gates. Same convention as C4.1).
- Window: **explore only**, 2020-09-01 → 2022-12-31, per `SUBCLAIMS.md`'s explore/confirm boundary.
  No confirm data touched (C3.5 opens confirm; C7 is not eligible yet).

## Decision rule — pre-committed before any code is run

**Part A — OI 12h-RoC existence.**
Let `Z_12h` = the fraction of finite 12h-RoC observations that equal exactly 0.000
(`np.isclose(roc, 0.0, atol=1e-12)`), computed on BTC, explore window, using `sum_open_interest`.
Let `coverage` = the fraction of explore-window bars where `sum_open_interest` itself is non-missing.

**Part B — forward-vol causality audit.**
Build `fwd_rv` with the vectorized rolling-sum formula above. Independently recompute a random sample
of 500 rows with an explicit Python loop that only ever indexes positions strictly greater than
`row_position + entry_lag`, and compare to the vectorized value (tolerance `1e-10`). Separately,
directly assert (not sample) that for every finite `fwd_rv_t`, the earliest bar-position contributing
to it is `t_pos + entry_lag + 1` (never `<= t_pos + entry_lag`) — this is checked by construction of
the shift arithmetic, and reported as a pass/fail of the derivation itself, not a probabilistic
finding. Also report the bar-to-bar time-gap distribution (should be constant 5 min) as an
informational check on whether the fixed 144/48-bar windows correspond to true 12h/4h wall-clock
windows — this does not by itself falsify Part B (the falsification clause is about *causality*, not
wall-clock label accuracy) but is reported as a caveat if it is non-trivial.

- **Supported if:** `Z_12h <= 20%` AND `std(12h-RoC) > 0` (Part A) **AND** the audit finds **0**
  mismatches between vectorized and manual-loop values (tolerance `1e-10`) **AND** the construction
  assertion (earliest contributing bar position `> t_pos + entry_lag`) holds for **100%** of finite
  `fwd_rv` rows (Part B).
- **Refuted if:** `Z_12h > 20%` (Part A fails), **OR** the audit finds **any** mismatch beyond
  tolerance, **OR** the construction assertion fails for **any** row (Part B fails) — either failure
  alone refutes the whole row, per the sub-claim's own "OR" phrasing.
- **Inconclusive if:** `coverage < 50%` in the explore window (as in C4.1) — `sum_open_interest` too
  sparse to compute a meaningful 12h RoC over enough of the window, independent of what `Z_12h` comes
  out to.

No other threshold, number, or escape hatch is available after the code runs.
