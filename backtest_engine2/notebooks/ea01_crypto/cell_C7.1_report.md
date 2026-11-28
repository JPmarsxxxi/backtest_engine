# cell_C7.1 — report

## Sub-claim

**C7.1** (existence, claim C7 — OI buildup → volatility spike): *"12h `sum_open_interest` RoC has
genuine variance (same check as C4.1, reused parameter) and forward 4h realized volatility (from
`o/h/l/c`) is computed causally (using only information up to the forecast point, no centered vol)."*
Falsified if: RoC dominated by exact-zero reads (>20%), OR realized-vol construction found to use any
bar beyond the causal window.

## Test

Two parts, both required to pass (see `cell_C7.1_rule.md`, written before any code):

- **Part A** — same off-menu existence check as `cell_C4.1` (decomposition-floor question #1,
  "Existence"), reused with C7's own pre-registered lookback (12h = 144 bars @ 5-min) instead of C4's
  24h. Fraction of finite 12h-RoC observations exactly equal to 0.000, plus a nonzero-variance check.
- **Part B** — a construction/causality audit (not a statistical test) of the forward 4h realized-vol
  target: `fwd_rv_t = sqrt(Σ_{k=1}^{48} r_{t+entry_lag+k}²)`, `entry_lag=1`, `r_i` = 5-min log return of
  `bar_close`. Verified two ways: (1) an algebraic identity on the rolling-sum shift arithmetic showing
  the earliest bar position used is always `t+entry_lag+1`, never `≤ t+entry_lag`; (2) an independent
  manual-loop recomputation on a random sample of 500 valid rows, compared to the vectorized value at
  tolerance `1e-10`. Coin: BTC. Window: explore only, 2020-09-01 → 2022-12-31.

## Numbers

| check | value | threshold | result |
|---|---|---|---|
| `sum_open_interest` coverage, explore | 100.000% | ≥50% (else inconclusive) | pass |
| Part A: 12h-RoC exact-zero share (Z) | **0.021%** (52 / 244,317 finite obs) | refuted if >20% | pass |
| Part A: std(12h RoC) | 0.0539 | >0 | pass |
| Part B: sampled-row mismatches (manual vs vectorized, tol 1e-10) | **0 / 500** | 0 required | pass |
| Part B: max abs diff observed | 1.79e-16 | — | float-precision noise only |
| Part B: earliest bar-position used, relative to signal bar | always `t+entry_lag+1` (offset 2, entry_lag=1) | must be `> t+entry_lag` | pass |
| informational: bar-to-bar gap == 5 min | 99.938% (152 anomalous gaps / 244,587 transitions) | not a falsification criterion for this row | caveat, see below |

## Verdict against the pre-registered rule

**SUPPORTED.** Both Part A and Part B pass cleanly, by a wide margin (Z is two orders of magnitude
below the 20% threshold; the causality audit found zero leakage in 500 independently-recomputed
sampled rows, and the construction is provably causal by the shift-arithmetic identity, not just
"true so far in the sample"). Coverage is 100%, so the inconclusive branch does not bind.

## What this means for the claim

C7's headline effect test (C7.3: top-decile vs bottom-decile 12h OI RoC → forward 4h realized vol) is
now cleared on the one thing that would have made it unusable before it even ran: the OI RoC input is
not a stale/step-function artifact, and the forward-vol target is genuinely forward-only, with no bar
at or before the signal (plus its 1-bar lag) leaking into the "forward" window. This does not say
anything yet about whether OI buildup *predicts* the vol spike — that is C7.3's job, still open and,
per `CLAIMS.md`, going in with the weight of `alpha_log.md:524`'s prior finding that a related
OI/turnover construction was itself mostly a volatility artifact (calm periods, not fragility).

## What worries me / argues against a clean read

- **Same zero-level-OI episodes `cell_C4.1_report.md` already flagged are present here too.** I
  checked directly: raw `sum_open_interest` is exactly `0.0` on **127 bars** in explore (the same
  upstream data glitch, 3 episodes, that C4.1 found at the 24h lookback). At the 12h lookback these
  produce **133 finite 12h-RoC observations with |RoC| > 0.5** (max observed: 9.58, i.e. a nonsensical
  "858% increase" driven by a division near/through zero, not a real OI move). This does **not**
  change the Part A verdict — these are not *exact-zero* RoC readings (a zero numerator over a nonzero
  denominator gives RoC = −1, not 0.000, so `Z_12h` is unaffected), and std stays clearly nonzero
  either way — but it is the same artifact and the same instruction applies: **winsorize or exclude
  these 133 bars before C7.3's decile-sort test**, or a handful of BTC's actual highest-RoC "buildup"
  decile bars will really be this data glitch, not genuine leverage buildup.
- **0.021% exact-zero is otherwise clean** — OI genuinely updates at 5-minute granularity in this
  window outside of the 127-bar glitch; good news for the claim's premise, not a weakness.
- **Bar-grid gaps (152 anomalous 5-min transitions out of 244,587, 0.062%)** mean the fixed 144/48-bar
  windows do not correspond to *exactly* 12h/4h wall-clock time on every single bar — a handful of
  windows will span slightly more or less than 12h/4h if a gap falls inside them. This is genuinely
  small (0.06% of transitions) and does not change the causality verdict (the windows are still
  strictly forward-only regardless of gap timing), but it is the kind of thing that could matter if
  C7.3 later reports a precise "4h" horizon as if it were wall-clock-exact everywhere — it is
  approximately, not exactly, 4h on a small minority of bars. Flagging it now so it isn't rediscovered
  as a surprise at C7.3.
- **No cost/economics claim is made here** — this is a pure existence/construction gate, not an effect
  test, so no round-trip cost comparison applies (per `skills/14c-eda.md`, cost is C7's own dropped
  C7.7 row: a pure vol-magnitude claim has no direct P&L without a strategy wrapper).

## Files

- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C7.1_rule.md`
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C7.1.py`
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\plots\cell_C7.1_oi_roc_and_vol_audit.png`
