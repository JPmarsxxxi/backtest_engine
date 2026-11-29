### Step 1b — cell 09: sub-claim D3 (are perp trade prints a usable proxy for mid returns?)

**What this step will do:**
- Take the next row of H2's running order in PLAN.md: D3, the second gate before any forward return.
- Write `cell_09_rule.md` before any code: the named test (Roll 1984 via the engine primitive `data_hygiene.roll_effective_spread`), the three branches, the PIT rule for the bounce allowance, and what each verdict hands downstream.
- Log the data load in `ACCESS_LOG.md` before it happens.
- Measure the Roll bounce per EXPLORE quarter at 1m/5m/1h sampling, turn it into a share of the variance of h-hour returns (h = 1–24h, decision at 4h), then pool. Context: ACF of 5-min returns, and the mechanical part of cell_08's k=+1 dip.
- Apply the rule, plot, append to the notebook, and update `ATTEMPTS.md`, `BELIEFS.md` and `PLAN.md`.

**Inputs it needs:** `PLAN.md`, `BELIEFS.md`, `x101_SPLITS.md`, skill 14c, `data-hygiene.md` (rule 5), skill 04-costs §4b (to check whether its fork applies); `data/binance_btcusdtperp_1m.parquet` (perp trade prints, TRAIN).

**What it will produce:** a D3 verdict against the pre-committed rule, which decides whether D12–D19 may run on trade prints; one plot; the ledger updates.

---

## Why D3

It is next in the running order. D12–D19 measure returns on trade prints because TRAIN has no BTC quote. D3 decides whether that is allowed.

## Pre-committed rule (`cell_09_rule.md`)

**Test.** Roll (1984) half-spread c = √(−cov(Δp_t, Δp_{t−1})), computed by the engine primitive, not re-implemented. Bounce share S = 2c²/Var(r_h): under Roll's model a return of any length carries a bounce term with variance 2c². Skill 14c has no menu row for "is this price a clean proxy", so this is off-menu; it tests D3 directly (data-hygiene rule 5). The context ACF uses the menu row "long memory / momentum → ACF".

**Sample.** The 6 EXPLORE quarters where R exists (2020Q3 from 2020-09-01, through 2023Q1), with the 24h embargo. Quarters are never concatenated into one series; pooled values are n-weighted aggregates of the per-quarter results. No predictor is read.

**Branches.** Decision horizon 4h, threshold 1%. Worst case = max over samplings; most favourable = min, with NaN counted as 0.

| verdict | condition |
|---|---|
| SUPPORTED | (a) pooled worst-case S_4h ≤ 1% **and** (b) ≤ 1% in ≥ 5 of 6 quarters |
| REFUTED | (c) pooled most-favourable S_4h > 1% **or** (d) > 1% in ≥ 2 quarters |
| INCONCLUSIVE | otherwise: the samplings straddle 1%, or the bounce is undetectable everywhere |

**04-costs §4b.** The mandatory measured-versus-estimated fork applies whenever a spread is **priced as a cost**. D3 prices no cost; it sizes bounce as noise in the return proxy. So the fork is not taken here, and the Roll number must not become D22's spread cost (cell_02b showed the estimators degenerate on liquid crypto). The fork is re-surfaced at the C1b re-run.

## Numbers (quarters first)

| quarter | c 1m | c 5m | c 1h | S^wc 4h | S^min 4h | 4h sd (bp) |
|---|---|---|---|---|---|---|
| 2020Q3 | 1.32 | 4.06 | 13.46 | **3.40%** | 0.03% | 103 |
| 2021Q1 | 1.45 | 5.59 | 17.35 | **1.14%** | 0.01% | 230 |
| 2021Q3 | NaN | 6.44 | 3.69 | 0.38% | 0 | 147 |
| 2022Q1 | NaN | NaN | 6.90 | 0.48% | 0 | 140 |
| 2022Q3 | 1.07 | 3.90 | NaN | 0.17% | 0 | 132 |
| 2023Q1 | NaN | 3.10 | NaN | 0.15% | 0 | 114 |
| **pooled** | 0.86 | 4.43 | 8.98 | **0.67%** | 0.006% | 156 |

c is in bp. NaN means the serial covariance is ≥ 0, so no bounce is detectable. The full h-sweep (1–24h) is in the cell output; S falls with h in every quarter.

**PIT allowance** (A_q = the worst c so far): —, 13.46, 17.35, 17.35, 17.35, 17.35 bp. **Following it: share > 1% at 4h in 4 of 5 scored quarters.** The allowance was too small in 1 of 5 (2021Q1). The mechanism carries 2021Q1's 1h reading forward, so it is dominated by the sampling that is least like bounce.

## Verdict: **D3 INCONCLUSIVE**

| criterion | value | threshold | result |
|---|---|---|---|
| (a) pooled S^wc_4h | 0.666% | ≤ 1% | pass |
| (b) quarters with S^wc_4h ≤ 1% | 4 of 6 | ≥ 5 | **fail** |
| (c) pooled S^min_4h | 0.006% | > 1% refutes | no |
| (d) quarters with S^min_4h > 1% | 0 of 6 | ≥ 2 refutes | no |

**Where the data points.** Only the 1h sampling crosses 1%, and only in 2020Q3 and 2021Q1. At 1m and 5m, every quarter is ≤ 0.13% at 4h. Under Roll's model c should not depend on the sampling interval. Here it grows from 1m to 1h (pooled 0.86 → 4.43 → 8.98 bp). So the coarse-sampling "bounce" is price reversal, not bid-ask bounce. That is an interpretation (context), and it does not change the verdict.

## What it means for later sub-claims

- **D12–D19 are not blocked.** Per the rule, D12 runs on perp trade prints with this straddle recorded as a caveat. D13's lag sweep is the tighter test, because bounce acts at lag 1 only.
- **D7 (impostor: trailing price).** 5-min returns reverse at lag 2 (pooled −0.038, negative in 6/6 quarters). Bounce cannot produce that, and the 2-bar execution lag does not escape it. Hourly returns also reverse in 2020Q3 and 2021Q1. D7 must show that x's content is not this unconditional reversal.
- **cell_08's k=+1 dip:** about 49% of it is mechanical (0.301 × −0.0555 = −0.017 of −0.034; a product-of-correlations approximation).
- **Tick change:** it does not widen the measured bounce (2022Q1 c_5m 1.09 bp before, NaN after). This matters for the C1b re-run.
- **H2's P is unchanged at 0.44** (BELIEFS e9, LR 1.0). D3 is a method gate.

**Fixed this invocation:** nothing. The cell ran first time.
**Look count:** +1 EXPLORE cell, 0 predictor-conditional looks. No off-limits path was opened, listed or grepped. No data after 2023-03-19 was loaded (sliced at read and asserted).

## Files
- Rule: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_09_rule.md`
- Cell: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_09.py`
- Plot: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\plots\cell_09_d3_roll_bounce_trade_prints.png`
- Logs updated: `ACCESS_LOG.md` (1 row), `ATTEMPTS.md` (#19), `BELIEFS.md` (H2-e9, 4 observations, counter), `PLAN.md` (D3 status; next = D6)

**HALT after cell 09.** D6 not started.
