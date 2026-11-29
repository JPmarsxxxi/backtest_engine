# HANDOFF — ea01 candidates, for whoever takes these downstream

Written mid-run. **22 sub-claims resolved, 21 not yet run.** Everything below is measured on the
discovery window only: **BTC/ETH perpetual, 2020-09-01 → 2022-12-31**. Nothing here has seen
out-of-sample data. The seal is 2023-03-20 and it was never touched.

Read this before taking anything further, because **"SUPPORTED" here does not mean "tradeable"** —
it means one narrow sub-claim passed its own pre-registered threshold. Two claims have supported
sub-claims and are nonetheless dying.

---

## THE ONE WORTH YOUR TIME

### C4 — open-interest change predicts continuation, conditioned on price direction

**Status: strongest live candidate. Its main effect test has NOT run.**

`cell_C4.5` sorted 24h open-interest rate-of-change into quintiles, holding trailing price direction
fixed, and measured forward 12h return. In the price-up bucket:

| quintile (OI change, low → high) | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| mean forward 12h return (bp) | −9.73 | −7.53 | −4.71 | +3.12 | +8.91 |

**Perfectly monotonic. Rank correlation 1.0000 against a 0.6 bar. Minimum 25,098 bars per bucket.**
Gross spread quintile 5 − quintile 1 ≈ **18.6 bp** at a 12h hold.

Supporting rows, all closed: `cell_C4.1` (OI changes are real, not a step function),
`cell_C4.4` (the contract-denominated column genuinely differs from the USD one, correlation 0.86 —
so this is not price contamination wearing an OI label).

**What has NOT been done:** `C4.3`, the actual effect test across all four price/OI quadrants.
`C4.6`, `C4.7`, `C4.8` (stability, replication, economics) also unrun. **No cost comparison has been
made.** Every cost figure in this run is an estimate — there is no measured spread anywhere in this
dataset.

**Caveats its own analyst raised:** the per-quintile t-stats use overlapping 12h windows sampled
every 5 minutes, so their standard errors are inflated and should not be read as a powered
significance test. The price-down bucket is *not* null — it has large point estimates that simply do
not line up monotonically, so this row does not establish "no relationship on down days."

---

## DO NOT TAKE THIS FURTHER YET

### C1 — retail-crowd fade

Four sub-claims SUPPORTED, and the claim is still probably dead. This is the most important thing in
this document.

- `cell_C1.1` — signal exists, IC −0.063 / −0.083 / −0.078 at 6/12/24h, correct sign
- `cell_C1.3` — premise holds, 0.84 day-over-day persistence
- `cell_C1.4` — the effect: **+44.67 bp, t = 2.14** against a pre-registered bar of 2.0
- `cell_C1.5` — shape is near-linear, +52.99bp to −50.29bp across deciles, no tail artifact

**Then stability and mechanism came back:**

`cell_C1.6` — era by era, the spread decays by an order of magnitude and is statistically zero for
the last ten months of the window:

| era | spread | t |
|---|---|---|
| 2020-09 → 2021-06 | +80.72 bp | 1.92 |
| 2021-06 → 2022-03 | +53.29 bp | 1.39 |
| 2022-03 → 2022-12 | +7.31 bp | 0.23 |
| 2022-12 → 2023-01 | +8.81 bp | 0.18 |

**No individual era clears t ≥ 2.** The headline t = 2.14 exists only by pooling four eras, three of
which would not support the effect alone. The last two eras would not clear a 10–15 bp round trip.

`cell_C1.7` — the mechanism is inverted. The story was "crowd maxed out, leverage maxed out, nobody
left to push back." Measured: the fade is **+49.48 bp when OI is flat or falling** and **+16.33 bp
when OI is high**. Interaction t = −1.29, and a robustness cut reaches t = −1.65 in the *wrong*
direction.

**Read together: this is the tail of a crowded effect that was already mostly gone before the window
ended.** That is consistent with the tracker's record of it inverting on VAL — it did not break
suddenly, it had been decaying throughout. `C1.10` (rolling IC drift) is still unrun and would
sharpen this.

---

## SUPPORTED BUT NOT A TRADE

These passed their sub-claims. None is a directional signal on its own.

- **C2 — smart-money vs retail divergence.** `cell_C2.1`: the two legs disagree in sign 49.71% of
  bars, so the divergence object exists. `cell_C2.2`: top-trader positioning is persistent (0.837
  autocorrelation). `cell_C2.5`: the confirm window has 22,463 usable bars. **The directional test
  (C2.3, C2.4, C2.7) has not run.** Nothing here says the divergence predicts anything.
- **C6 — BTC funding leads ETH returns.** `cell_C6.1`: IC −0.0908, n=792. **But its own analyst
  found BTC's own-coin effect over the same window is comparable or larger, while being ~zero over
  BTC's full window — so this looks like a 2022 deleveraging regime, not a structural lead.** ETH's
  history does not reach back far enough to separate them. Logged as N2 in `NEW_CLAIMS.md`.
- **C7 — OI buildup and volatility.** `cell_C7.1` verified the plumbing and the causality of the
  forward-vol target. `cell_C7.4` refuted the directional claim but found something real: **forward
  volatility tracks the magnitude of OI change in either direction** — a clean symmetric U-shape,
  rank correlation **0.94** on absolute distance from the middle decile. That is a volatility
  forecast, not a directional alpha. Different use: sizing, risk, regime detection.

---

## DEAD, AND WHY

- **C3 — funding-extremity reversal.** Refuted twice, independently. `cell_C3.1`: max |IC| 0.0087
  against a 0.03 bar across 8/24/48h. `cell_C3.6`: a flexible decile model beats linear by 0.175
  percentage points against a 10-point bar — **57× under threshold**, so there is no tail-only
  effect hiding behind the flat average either.
- **C5 — taker-flow momentum.** Refuted four ways. Sign runs backwards (negative at every horizon,
  where the claim predicted continuation); a same-bar read inflates it 4.03×; no tail shape; and the
  mechanism's own side bet inverted — the effect is **2–4× stronger** in high-volume bars where
  "resting liquidity waiting to be absorbed" predicts weaker. Redirect logged as N1 in
  `NEW_CLAIMS.md`.

---

## Data defects found and verified during this run

Both are now on `eda_auto/DATA_CARD.md` and matter to anything built on this data:

1. **`sum_open_interest` reads exactly 0.0** on 127 BTC bars and 117 ETH bars, in three dated
   episodes (2021-05-22, and 2022-03-07 15:30 → 2022-03-08 01:05, plus a single bar 2022-03-08
   07:10). Impossible on a live perp — smallest genuine value is 2,772 contracts. The big episode is
   identical on both coins to the minute, so it is upstream at Binance. **Price is fully populated on
   those bars**, so nothing looks wrong unless you check OI. A rate-of-change across the zero
   produces a −100% spike then a huge positive one, landing top of the tail of any OI-change measure.
2. **The 5-minute grid has holes** — 152 of 244,874 gaps are not 5 minutes, running up to 5h20m. A
   fixed bar count is not a fixed wall-clock horizon.

Also confirmed: the **perp tick size changed 0.01 → 0.1 across February 2022** (15.6% of 2021 closes
on a 0.1 grid → 100% from March 2022). Anything precision-sensitive across that date measures a venue
rule change.

---

## Where everything lives

```
notebooks/ea01_crypto/
  CLAIMS.md          the 7 claims with priors and mechanisms
  SUBCLAIMS.md       all 56 sub-claims, falsifiers, dependencies
  cell_<id>_rule.md  decision rule, written BEFORE the code (timestamps in TIMESTAMPS.tsv)
  cell_<id>.py       the measurement
  cell_<id>_report.md  the finding
  cell_<id>_*.csv    saved tables behind every quoted number
  plots/             one per cell
  ATTEMPTS.md        every look, re-run and re-aim
  NEW_CLAIMS.md      where the data pointed when things died
  CONFIRM_POLICY.md  who may touch the held-out slice
  RUN_STATE.json     status of all 56 sub-claims
eda_auto/
  DATA_CARD.md       what every column IS and where it lies to you
  guard.py           the seal, loaders, posterior(), forward_return()
```

**Every number in every report has a saved CSV behind it**, and every cell's decision rule was
written before its code with a filesystem timestamp to prove it (`TIMESTAMPS.tsv`,
`PRE_COMMIT_OK`).

## If you are taking this to the backtest engine

The honest ranking: **C4 first, and only after `C4.3` runs.** Everything else is either not a
directional signal, not tested for direction, or visibly decaying. Nothing here has been costed
against a real spread, because this dataset has none.
