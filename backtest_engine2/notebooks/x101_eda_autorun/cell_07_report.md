### Step 1b — cell 07: sub-claim C9 (are retail and the top traders opposite sides of the book?)

**What this step will do:**
- Choose the next action from PLAN.md and say why: C9, not the pending C1b re-run.
- Log the running-order revision in `ATTEMPTS.md` (C1b re-run moved to just before C7).
- Write `cell_07_rule.md` before any code: the sub-claim, the named test with its skill-14c menu row, the three branches, and the parameter statement.
- Log both metrics-file loads in `ACCESS_LOG.md` before they happen.
- Compute Spearman(Δlog R, Δlog T) for BTC and ETH. Print the calendar-quarter table first, then the pooled sweep over k ∈ {5m, 1h, 4h, 24h}. Print level correlations as context only.
- Apply the pre-committed rule to BTC, end the cell with a `cellplot` figure, append it to the notebook, update `PLAN.md`.

**Inputs it needs:** `PLAN.md`; `cell_07_rule.md` (written first); `data/btcusdt_metrics_5m.parquet` and `data/ethusdt_metrics_5m.parquet` (TRAIN slice, three columns); skill 14c; cell_01's definitions of G, the hourly sampling and the usable hour.

**What it will produce:** a C9 verdict against the pre-committed rule, the quarter-by-quarter and frequency-by-frequency tables, an explanation of the known level-correlation conflict, one plot, and what the verdict means for later sub-claims.

---

## What I chose and why

The run had two candidates for the next action.
- **Re-run C1b.** Cell 06 flagged C1b as CHANGES because the perp's tick size changed.
- **C9.** Next in the running order.

I chose **C9**. C1b's CHANGES flag affects only the cost side, and **C7 is the only sub-claim that uses cost**. Re-running C1b just before C7 therefore loses nothing, while re-running it now would spend a cell on cost before any part of the mechanism had been tested. The order change is logged as ATTEMPTS #12 and adds zero looks. C1b's REFUTED verdict stands until it is re-run. C19 needs no re-run.

## Pre-committed rule (`cell_07_rule.md`)

**Test.** Spearman correlation of contemporaneous **changes**, ρ_k = Spearman(Δ_k log R, Δ_k log T):
- R = `count_long_short_ratio` (all accounts' long/short ratio, counted in accounts).
- T = `sum_toptrader_long_short_ratio` (top traders' long/short ratio, weighted by position size).
- Pairs are non-overlapping and the coefficient is re-estimated on a fixed calendar-quarter grid.

**Where the test comes from.**
- Skill-14c menu row: *"The RELATIONSHIP between X and Y is stable / drifts over time → rolling-window regression of the coefficient itself."* Here the coefficient is re-estimated on non-overlapping calendar quarters instead of a rolling window.
- Off-menu element, and the claim it tests: testing changes rather than levels. It follows 14c's caution *"run them on returns, not levels"*, and C9 is a claim about who moves against whom, which is a claim about changes.

**Decision setup.** BTC decides at k = 1h, a frequency inherited from cell_01 rather than picked by looking at results. ETH has zero weight.

**Branches.**

| | condition |
|---|---|
| SUPPORTED | ρ_1h ≤ −0.10 **and** negative in ≥ 75% of populated quarters **and** negative at every non-stale k |
| REFUTED | ρ_1h ≥ −0.03 **or** negative in < 50% of populated quarters |
| INCONCLUSIVE | anything else; the verdict is withheld if fewer than 3 quarters are populated |

## Numbers, era by era first (BTC, 1h changes)

| quarter | n | ρ change | ρ level (context) |
|---|---|---|---|
| 2020Q3 | 719 | −0.055 | +0.783 |
| 2020Q4 | 2,208 | **−0.007** | +0.707 |
| 2021Q1 | 2,153 | −0.211 | +0.158 |
| 2021Q2 | 2,173 | −0.367 | +0.631 |
| 2021Q3 | 2,208 | −0.372 | +0.163 |
| 2021Q4 | 2,175 | −0.170 | −0.055 |
| 2022Q1 | 23 | thin | — |
| 2022Q2 | 672 | −0.225 | −0.292 |
| 2022Q3 | 1 | thin | — |
| 2022Q4 | 416 | −0.315 | −0.345 |
| 2023Q1 | 1,872 | −0.227 | −0.292 |

**Decay-first reading.** Every populated quarter is negative. The effect is near zero in 2020, especially 2020Q4 at −0.007, and switches on from 2021Q1, reaching −0.17 to −0.37. It does not decay steadily and does not alternate on and off; the most recent quarters sit in the middle of the range. By the gate's rule that is "flat or strongest-recent", so it survives.

**Pooled, full sweep (every k reported, none selected):**

| k | n | Spearman | Pearson |
|---|---|---|---|
| 5m | 175,033 | −0.213 | −0.095 |
| **1h** | **14,620** | **−0.222** (naive 95% CI −0.237 to −0.207) | −0.135 |
| 4h | 3,651 | −0.207 | −0.134 |
| 24h | 604 | −0.129 | −0.063 |

- Level correlation, context only: BTC +0.269, ETH −0.745 (identical at 5m and 1h).
- Staleness: exactly-zero changes are ≤ 0.18% on every leg at every k, so no frequency is stale.
- The rule used cell_01's 14,633 usable hours, and the cell checks that it reproduced exactly that set.
- ETH (context only): ρ_1h −0.151, negative in 4/4 populated quarters and at every k.

**Parameters.** k was swept over four values as a census of a structural relationship. It never feeds a signal, a position or a forward return, so there is nothing a point-in-time selection rule could optimise. I claim no such rule, show no chosen-value series, and take no headline from the best k.

## Verdict: **C9 SUPPORTED** (a) −0.222 ≤ −0.10 · (b) 9/9 = 100% ≥ 75% · (c) negative at all four k

**This was against my stated prior.** I expected REFUTED. The level correlation that made me expect it turns out to be slow co-drift:
- BTC levels move together in 2020 (+0.78, +0.71) and against each other from 2021Q4 onwards.
- Hour to hour, the two ratios move in opposite directions in every quarter.

The earlier conflict between BTC (+0.269), ETH (−0.745) and the tracker's prior art (−0.120) was a conflict between levels, not between changes.

## What this means for later sub-claims

- **C2 and C3 now decide the mechanism.** A negative change correlation is also what you would see if retail and top traders simply **react oppositely to price**, with retail buying dips and top traders following the trend, and neither being the other's counterparty. C9 cannot tell those two stories apart. C2 (retail's long lean is structural, not price-chasing) and C3 (the gap is not disguised price or volatility) can.
- **The overlap between the two populations biases this test against the verdict.** R counts all accounts, including the top traders themselves, which mechanically pushes R and T together. The opposition was found despite that push.
- **Spearman is stronger than Pearson (−0.22 vs −0.14).** Most moves oppose each other, but the largest moves oppose each other less. C5 and C15 (the shape of the effect across G's range) should look at the tails.
- **T moves far less per hour than R** (see the scatter panel): the top-trader leg is the slow one. This bears on C11 (change or level) and C18 (half-life).
- **The 2020 near-zero quarters** are a stability note for C6, recorded here and not chased.

## Fixed this invocation

Nothing. The cell ran first time and was not re-run. The only change of plan was the running-order revision (ATTEMPTS #12).

## Files

- Rule (written first, never edited): `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_07_rule.md`
- Cell: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_07.py`
- Plot: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\plots\cell_07_c9_legs_opposite_sides.png`
- Logs: `ACCESS_LOG.md` (2 rows), `ATTEMPTS.md` (#12 order revision, #13 cell), `PLAN.md` (C9 status, revised order, next = C10)

**HALT after cell 07.** C10 not started.
