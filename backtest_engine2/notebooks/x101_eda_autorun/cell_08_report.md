### Step 1b — cell 08: sub-claim D2 (is R knowable at its stamp?)

**What this step will do:**
- Take the next row of H2's running order in PLAN.md: D2, which gates every forward return.
- Write `cell_08_rule.md` before any code: the named test with its skill-14c menu row, the three branches, the PIT rule for the lag, and what the verdict hands downstream.
- Log the three data loads in `ACCESS_LOG.md` before they happen.
- Run a 5-min lead-lag Spearman of Δlog R against perp returns (k = −6..+6) on EXPLORE, quarters first; a 1-min profile; a taker-ratio identity match; and a hygiene check on the metrics file's own `c`.
- Apply the rule, plot, append to the notebook, and update `ATTEMPTS.md`, `BELIEFS.md` and `PLAN.md`.

**Inputs it needs:** `PLAN.md`, `BELIEFS.md`, `x101_SPLITS.md`, skill 14c; `data/btcusdt_metrics_5m.parquet`; `data/binance_btcusdtperp_5m.parquet` and `_1m.parquet` (perp trade prints, TRAIN).

**What it will produce:** a D2 verdict against the pre-committed rule, the execution lag every later forward test must use, one plot, and the ledger updates.

---

## Why D2

It is first in the running order, and D12/D13/D17 cannot be aligned without it.

## Pre-committed rule (`cell_08_rule.md`)

**Test.** Lead-lag Spearman, from the skill-14c menu row *"X predicts forward Y → IC at horizons; lead-lag cross-correlation"*: ρ5_k = Sp(Δlog R(t), r5(t+k·5m)). The 1-min profile is the same tool on a finer grid. The taker identity match is off-menu; it tests which window the stamp closes, which is D2 itself.

**Statistics.**
- c = the in-window peak.
- A5 = the largest same-signed ρ after the stamp ÷ |c|.
- A1 = the 1-min version of A5.
- A quarter is "leak-like" if its global peak is at k ≥ 1 with the same sign as its c.

**Branches.**

| verdict | condition |
|---|---|
| SUPPORTED | \|c\| ≥ 0.02 **and** A5 ≤ 0.20 **and** at most 1 of 6 quarters leak-like **and** A1 ≤ 0.20 |
| REFUTED | \|c\| ≥ 0.02 **and** (A5 ≥ 0.50 **or** A1 ≥ 0.50 **or** ≥ 2 quarters leak-like) |
| INCONCLUSIVE | anything else |

**Execution lag handed downstream** = ℓ_final + 1 bar, where ℓ_final = max(pooled ℓ, every quarter's ℓ_q) and the extra bar is an untestable allowance for publication latency.

## Numbers (EXPLORE, 129,153 stamps; quarters first)

| quarter | k0 | c_q | k* | leak-like | ℓ_q |
|---|---|---|---|---|---|
| 2020Q3 | −1 | +0.090 | −1 | no | 1 |
| 2021Q1 | 0 | +0.235 | 0 | no | 0 |
| 2021Q3 | 0 | +0.290 | 0 | no | 0 |
| 2022Q1 | 0 | +0.384 | 0 | no | 0 |
| 2022Q3 | 0 | +0.397 | 0 | no | 0 |
| 2023Q1 | 0 | +0.433 | 0 | no | 0 |

**Pooled 5-min profile, full sweep:**

| k | −6 | −5 | −4 | −3 | −2 | −1 | **0** | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ρ5 | −.055 | −.062 | −.060 | −.063 | −.117 | +.031 | **+.301** | −.034 | −.024 | −.009 | −.010 | −.005 | +.001 |

**1-min profile.** Window minutes −4..−1 are +0.125 to +0.175. The minute ending at t is +0.027. Minutes +1..+3 are negative. So A1 = 0.

**Taker match.** Only m = 0 matches: 80.7% at 1e-6 and 91.4% at 1e-3 overall. Per quarter it is 98–100% through 2022Q1 and 48–62% from 2022Q2. Every other offset is ≤ 0.15%.

**Hygiene.** The metrics file's `c` equals P(t+5m) on **100.0000%** of 267,339 rows.

**PIT lag.**
- Chosen series L_q = 1, 1, 1, 1, 1, 1.
- **Result of following it: 0 of 6 quarters leaked past the lag.**
- Pooled ℓ = 0 (context). ℓ_final = 1, set by 2020Q3.

## Verdict: **D2 SUPPORTED**

| criterion | value | threshold |
|---|---|---|
| (a) \|c\| | 0.301 | ≥ 0.02 |
| (b) A5 | 0.002 | ≤ 0.20 |
| (c) leak-like quarters | 0 of 6 | at most 1 |
| (d) A1 | 0.000 | ≤ 0.20 |

R's stamp closes its window. At 1 minute, the content actually ends about 1 minute *before* the stamp. The one odd quarter, 2020Q3 (the archive's first month), is one bar **late**, not early. That is safe in direction but still sets ℓ_q = 1.

**Rule gap, stated rather than resolved quietly.** The rule file says both "SUPPORTED → ℓ_final = 0" and "ℓ_final = max(pooled, every quarter)". These disagree because 2020Q3 gives ℓ_q = 1. The cell applied the worst-case formula, the conservative reading, so the **execution lag for D12/D13/D17 is 2 five-minute bars** (entry at P(t+10m)). The alternative reading gives 1 bar. D13 reports lags {0, 1, 3, 6, 12} either way, so nothing is hidden.

## What it means for later sub-claims

- **D12/D13/D17:** entry at t + 2 bars. The stamp-artifact route to a false effect is closed. H2's P is unchanged at 0.44 (e8, LR 1.0): this is a method gate.
- **D3 (next):** the k = +1 dip (−0.034) is partly bid-ask bounce multiplied by the +0.30 same-window co-movement. D3's bounce size bears on how much.
- **D6/D7:** within the same 5 minutes, R rises *with* price (+0.30), and R rises *after* price fell 10–30 minutes earlier (−0.06 to −0.12). Both are at 5-min scale, recorded as EXPLORE observations in BELIEFS, and are **not** D6's or D7's verdicts.
- **New trap:** the metrics file's `o,h,l,c,v,n,tbv` carry a **5-min look-ahead**. No earlier verdict used them for a return (cells 02–04 used spot; cell 06 compared levels only). The correction is written to `DATA_ADDED.md` §5 and flagged in PLAN.

**Fixed this invocation:** nothing re-run. The cell ran first time. The DATA_ADDED correction is a new finding and changes no earlier verdict.

**Not chased:** the negative 1-min spikes at offsets ≡ 1 mod 5, and the taker exact-match drop from 2022Q2. Both are recorded in BELIEFS.

**Look count:** +1 EXPLORE forward-return cell, with 16 forward offsets at 1–30 min, used for alignment only. No off-limits path was opened, listed or grepped.

## Files
- Rule: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_08_rule.md`
- Cell: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_08.py`
- Plot: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\plots\cell_08_d2_stamp_alignment.png`
- Logs updated: `ACCESS_LOG.md` (3 rows), `ATTEMPTS.md` (#18), `BELIEFS.md` (H2-e8, 7 observations, counters), `PLAN.md` (D2 status, next = D3, trap), `DATA_ADDED.md` (§5)

**HALT after cell 08.** D3 not started.
