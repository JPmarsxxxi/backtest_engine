### Step 1b — cell 10: sub-claim D6 (when R rises, does price rise over the same window?)

**What this step will do:**
- Take the next row of H2's running order in PLAN.md: D6, the same-window concession side bet.
- Write `cell_10_rule.md` before any code: the named test with its skill-14c menu row, the three branches, the four parameter items, and the planning LRs for the ledger.
- Log both data loads in `ACCESS_LOG.md` before they happen.
- Compute Spearman(Δlog R, same-window perp return) on non-overlapping pairs at k ∈ {1h, 4h, 24h}, calendar quarters first, then pooled. Descriptive slice (all TRAIN in the R era); no forward return.
- Apply the rule, plot, append to the notebook, and update `ATTEMPTS.md`, `BELIEFS.md` and `PLAN.md`.

**Inputs it needs:** `PLAN.md`, `BELIEFS.md`, `x101_SPLITS.md` (rule 5), skill 14c; `data/btcusdt_metrics_5m.parquet` (R only); `data/binance_btcusdtperp_5m.parquet` (perp trade prints).

**What it will produce:** a D6 verdict against the pre-committed rule, which decides which reading D7 must defeat; one plot; the ledger updates.

---

## Why D6

It is next in the running order (D2 → D3 → **D6**). It is cheap and descriptive, and it decides whether H2's "concession then reversal" has a concession at all.

## Pre-committed rule (`cell_10_rule.md`)

**Test.** Spearman of contemporaneous changes, ρ_k = Sp(Δ_k log R, Δ_k log P), re-estimated per calendar quarter. It comes from the skill-14c menu row *"The RELATIONSHIP between X and Y is stable / drifts → coefficient re-estimated over windows"*, applied as in cell_07. Pairs are non-overlapping, anchored at 00:00 UTC, and never bridged across a gap. The return is **trailing**, so this is a predictor-vs-predictor relation run on all of TRAIN (`x101_SPLITS.md` rule 5).

| verdict | condition |
|---|---|
| SUPPORTED | at **both** 1h and 24h: pooled ρ ≥ +0.05, 95% CI excludes 0, and positive in ≥ 75% of populated quarters |
| REFUTED | at **either** 1h or 24h: (pooled ρ ≤ −0.05 with the CI excluding 0) or positive in ≤ 25% of quarters |
| INCONCLUSIVE | otherwise; also withheld if fewer than 3 quarters are populated |

A split (one k SUPPORTED-level, the other tripping REFUTED) was pre-declared as REFUTED. 4h is a census with no weight. **No PIT rule:** k is a census and never enters a signal; there is no best-k headline. Planning LRs: 1.15 / 0.80 / 1.0.

## Numbers (quarters first)

| quarter | slice | ρ 1h | ρ 4h | ρ 24h (n) |
|---|---|---|---|---|
| 2020Q3 | EXP | +0.052 | −0.017 | −0.341* (29) |
| 2020Q4 | CONF | +0.065 | −0.073 | +0.031 (92) |
| 2021Q1 | EXP | +0.086 | −0.017 | −0.016 (88) |
| 2021Q2 | CONF | +0.192 | +0.106 | −0.157 (91) |
| 2021Q3 | EXP | +0.060 | −0.275 | −0.488 (92) |
| 2021Q4 | CONF | −0.037 | −0.342 | −0.713 (91) |
| 2022Q1 | EXP | +0.014 | −0.330 | −0.608 (70) |
| 2022Q2 | CONF | +0.177 | −0.168 | −0.501 (91) |
| 2022Q3 | EXP | +0.018 | −0.389 | −0.711 (92) |
| 2022Q4 | CONF | +0.070 | −0.381 | −0.785 (92) |
| 2023Q1 | EXP | +0.232 | −0.117 | −0.475 (78) |
| **pooled** | | **+0.079** [+0.066, +0.092], 10/11 > 0 | −0.186, 1/11 > 0 | **−0.442** [−0.494, −0.388], 1/10 > 0 |

\* = not populated (fewer than 30 pairs). Pairs usable: 21,784 at 1h, 5,446 at 4h, 906 at 24h (536 / 134 / 24 dropped for a missing endpoint, never bridged). EXP-only vs CONF-only at 24h: −0.451 vs −0.437.

**Decay-first (24h):** signs `+---------`, one flip. The effect gets **stronger** over time (quarter order vs ρ: −0.661): near zero in 2020Q4–2021Q1, then −0.47 to −0.78 from 2021Q3. Neither monotone decay nor alternation.

**Context (no weight):** same-day 24h return by x_24h quintile is +164 / +76 / +10 / −8 / −189 bp. Top minus bottom is −353 bp (mean), −411 bp (median). Time-scale profile: 5m +0.301 (cell_08) → 1h +0.079 → 4h −0.186 → 24h −0.442.

## Verdict: **D6 REFUTED** (a split)

| k | pooled ρ | CI | share of quarters > 0 | SUP-level | REF trigger |
|---|---|---|---|---|---|
| 1h | +0.079 | [+0.066, +0.092] | 0.91 | yes | no |
| 24h | −0.442 | [−0.494, −0.388] | 0.10 | no | **yes** |

Over the claim's own window, R's rise comes with price **falling** over the same day, not rising. The concession the mechanism needs exists only inside an hour, and its sign flips between 1h and 4h.

**Where the data points.** The effect is present at 4h and 24h, but with the **opposite** sign, and in every era from 2021Q3. The reading this supports is "R rises because price fell": dip-buying, or short accounts closing into a fall. Long liquidations would push R the other way, so they do not explain it. A "≤1h concession" variant of H2 falls outside the claim's 4–24h; it is recorded as a future-hunt candidate and not chased.

## What it means for later sub-claims

- **D7 is now the row most likely to decide H2.** x_24h carries about −0.44 rank correlation with the trailing 24h return, so any D12 IC must be read next to its residualised version, never alone.
- **D4:** read it against this result. If 24h taker flow is net selling while R rises, the aggressive flow does not show the R accounts demanding liquidity.
- **D17:** there is no same-window concession at 4–24h for a reversal to recover; one exists only at ≤1h.
- **Ledger:** H2 0.44 → **0.39** (BELIEFS e10, tier 1, LR 0.80 as pre-committed). Two observations added, marked FULL-TRAIN descriptive. The running order is unchanged; next is D4 (cell_11).

**Fixed this invocation:** the plot's 24h legend swatch was grey, because it inherited the colour of the unpopulated 2020Q3 bar. I set the legend handles explicitly, re-ran the cell (every number identical) and replaced the notebook cell's source in place. ATTEMPTS #20b, zero looks.
**Look count:** +1 descriptive cell; 0 forward-return looks; 0 CONFIRM looks. No off-limits path was opened, listed or grepped. No data after 2023-03-19 was loaded (sliced at read and asserted).

## Files
- Rule: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_10_rule.md`
- Cell: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_10.py`
- Plot: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\plots\cell_10_d6_same_window_concession.png`
- Logs updated: `ACCESS_LOG.md` (2 rows), `ATTEMPTS.md` (#20, #20b), `BELIEFS.md` (H2-e10, posterior 0.39, 2 observations, counter), `PLAN.md` (D6 status; next = D4)

**HALT after cell 10.** D4 not started.
