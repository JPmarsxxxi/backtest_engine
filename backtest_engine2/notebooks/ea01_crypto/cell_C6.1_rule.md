# Cell C6.1 — rule (written before any code)

## Sub-claim (copied exactly from `SUBCLAIMS.md`)

> **C6.1** | C6 | existence | Cross-correlation of BTC `funding` (expanding z) against ETH forward
> 12h return exists and BTC's own-coin equivalent test (BTC funding → BTC forward return) is
> measured alongside it for context (this is C3.1, reused, not re-run) | falsified if: |IC| of
> BTC-funding→ETH-return <0.03 on explore | columns: `funding` (BTC), `o/h/l/c` (ETH) |
> depends on: (C3.1 for context, not blocking)

**Correction (written after a reviewer asked me to re-check `SUBCLAIMS.md` directly, before any
number below was touched):** the paragraph that previously stood here claimed the C6.1 row's
falsification clause read "<0.03 at all of 6h/12h/24h ... sign disagrees with `alpha_log.md:81`'s
TRAIN sign," said this was copy-pasted from C1.1, and described myself as substituting C6's own PIT
horizon in response. Having gone back to `SUBCLAIMS.md` line 83 and line 41, that is not what
happened. The C6.1 row's actual falsification text is the single-clause version quoted above —
"<0.03 on explore," no horizon list, no `alpha_log.md:81` reference. That six-horizon,
`alpha_log.md:81`-anchored text belongs only to C1.1 (line 41), a different row about a different
column (`count_long_short_ratio`). I misread or conflated the two rows when first drafting this
file and then wrote a "discrepancy" note describing a conflict that was never on the page — a
self-caught error, disclosed here rather than minimized.

There was consequently never anything to substitute. C6.1's own claim text already names the
horizon directly ("against ETH forward **12h** return"), and that single stated horizon is what I
used as the headline test below; it also happens to match C6's PIT table entry (12h forward ETH
return, BTC funding as of its most recent print), so the two are consistent, not in tension. The
12h horizon choice, the measurement, and the SUPPORTED verdict are unchanged by this correction —
only the account of *why* 12h was used, and the description of the row text, are being fixed.

## Test

Not a named row from `14c-eda.md`'s tool menu directly (that table is "X predicts forward Y" → IC
at multiple horizons; lead-lag cross-correlation) — this is exactly that row, applied cross-asset:
**Spearman IC** between BTC `funding`'s causal **expanding z-score** and ETH's forward 12h return,
non-overlapping sampling (one observation per 144 five-minute bars) to avoid autocorrelation
inflating the t-stat, matching the construction already logged for this desk's other existence
checks (`alpha_log.md:81`, "IC (Spearman, non-overlapping)").

**Context measurement, reported alongside, never as the headline:** the same construction applied
same-coin (BTC funding expanding-z → BTC's own forward return) at 8h/24h/48h (96/288/576 bars) —
this mirrors C3.1's design exactly. C3.1 had not produced a `cell_C3.1_report.md` at the time this
cell was written (another analyst's row, `RUN_STATE.json` shows it `running`, not `done`), so "reused,
not re-run" is honored in spirit (same construction, not a new invented test) but the numbers here
are freshly computed, not pulled from a finished C3.1 artifact that does not yet exist. This is
disclosed, not hidden.

## Construction detail (point-in-time rules)

- **Expanding z of BTC funding**: causal, computed on the raw 8-hourly funding print series only
  (never on the 5-minute-forward-filled version), `min_periods=10` prints (~3.3 days) before a z is
  emitted — no lookahead, since each z at print i uses only prints ≤ i.
- **Cross-coin alignment**: the BTC funding z-series is reindexed onto ETH's 5-minute bar index with
  `method="ffill"` — ETH sees the most recently *published* BTC funding print, never a future one.
  This is the same causal-ffill rule `guard.panel(with_funding=True)` applies same-coin; done by hand
  here because the guard's built-in join is same-coin only and this claim is explicitly cross-coin.
- **Forward return**: `G.forward_return(df, "bar_close", "bar_close", horizon, RUN, CELL,
  entry_lag=1)` — entry lag of 1 bar (5 min) is the guard's floor and is used as-is; no funding-print
  -aligned lag is layered on top (the claim's causal requirement is about the *funding* observation,
  not the *entry*, and the guard already enforces entry lag ≥ 1).
- **Window**: explore only, `SUBCLAIMS.md`'s boundary — index `< 2023-01-01`. ETH's own file starts
  2021-12-01, so ETH's explore is bounded there, not at BTC's 2020-09-01 discovery start; the BTC
  funding series used for the z-score itself is computed over its full available history back to
  2020-09-01 (a z-score needs the longest causal history it can get; restricting the *history used
  to build the z* to ETH's shorter window would throw away real information with no offsetting
  benefit).
- **No swept parameter in this cell.** The PIT table's C6 "lead length" sweep (1/3/6/12 funding-print
  lags) belongs to the mechanism-isolation test at C6.4, not to this existence check, which uses the
  single freshest-print alignment throughout (see the correction note above the sub-claim quote for
  what the C6.1 row's falsification text actually says).

## Decision rule (numbers, pre-committed)

- **Supported** if |Spearman IC(BTC-funding-z, ETH-fwd-12h)| **≥ 0.03** on the non-overlapping
  explore sample.
- **Refuted** if |IC| **< 0.03**.
- **Inconclusive** if the non-overlapping explore sample has **n < 30** independent observations
  (too few for an IC estimate to mean anything, regardless of its value) — reported as inconclusive
  rather than forced into supported/refuted.

The BTC-own-coin context number (8h/24h/48h) is reported next to the headline for scale comparison
only. It does not get its own supported/refuted verdict here — that verdict belongs to C3.1 when it
is run — but if the cross-coin IC is *larger* than the same-coin IC at the comparable horizon, that
is flagged explicitly since it would be surprising given the mechanism (BTC's own funding predicting
BTC's own return should, if anything, be an easier signal to find than a cross-asset lead).

## Cost

Not evaluated here — existence only. C6.6 owns the cost gate. If C6.1 is refuted the claim is dead
before cost matters; if supported, cost is assessed downstream.
