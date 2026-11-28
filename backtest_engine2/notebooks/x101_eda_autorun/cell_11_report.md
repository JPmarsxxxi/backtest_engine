### Step 1b — cell 11: sub-claim D4 (does a rise in R come with net taker buying in the same window?)

**What this step will do:**
- Take the next row of H2's running order in PLAN.md: D4, the liquidity-demand assumption.
- Write `cell_11_rule.md` before any code: the named test with its skill-14c menu row, the three branches, the four parameter items, the engine-primitive gap, and the planning LRs for the ledger.
- Log both data loads in `ACCESS_LOG.md` before they happen.
- Compute Spearman(Δlog R, same-window taker imbalance) on non-overlapping pairs at k ∈ {1h, 4h, 24h}, calendar quarters first, then pooled. Descriptive slice (all TRAIN in the R era); no forward return.
- Apply the rule, plot, append to the notebook, and update `ATTEMPTS.md`, `BELIEFS.md` and `PLAN.md`.

**Inputs it needs:** `PLAN.md`, `BELIEFS.md`, `x101_SPLITS.md` (rule 5), skill 14c; `data/btcusdt_metrics_5m.parquet` (R only); `data/binance_btcusdtperp_5m.parquet` (`taker_buy_base`, `volume`, `close`).

**What it will produce:** a D4 verdict against the pre-committed rule, which decides whether any later effect may be credited to the liquidity-demand mechanism; one plot; the ledger updates.

---

## Why D4

It is next in the running order (D2 → D3 → D6 → **D4**). D6 refuted the concession leg of H2's mechanism; D4 is the independent **flow-side** read of the same window, and it decides whether the R accounts are the liquidity demanders the claim names.

## Pre-committed rule (`cell_11_rule.md`)

**Test.** Spearman of contemporaneous changes, ρ_k = Sp(Δ_k log R, imb_k), re-estimated per calendar quarter — skill-14c menu row *"The RELATIONSHIP between X and Y is stable / drifts → the coefficient re-estimated over windows"*, as in cells 07 and 10. imb_k = 2·Σ`taker_buy_base`/Σ`volume` − 1 over the same trailing window; positive = net aggressive **buying**. `taker_buy_base` is **Binance's own aggressor label**, so no Lee-Ready or tick-rule inference is used. Both quantities are trailing, so this is a predictor-vs-predictor relation run on all of TRAIN (`x101_SPLITS.md` rule 5).

| verdict | condition |
|---|---|
| SUPPORTED | at **both** 1h and 24h: pooled ρ ≥ +0.05, 95% CI excludes 0, positive in ≥ 75% of populated quarters |
| REFUTED | at **either** 1h or 24h: (pooled ρ ≤ −0.05 with the CI excluding 0) or positive in ≤ 25% of quarters |
| INCONCLUSIVE | otherwise; withheld if fewer than 3 quarters are populated |

A split (one k SUPPORTED-level, the other tripping REFUTED) was pre-declared as REFUTED. 4h is a census with no weight. **No PIT rule:** k is a census, never enters a signal, no best-k headline. Planning LRs: 1.20 / 0.70 / 1.0.

**Attenuation caveat, pre-committed:** aggregate taker imbalance nets every account, and the R accounts are a subset, so a true effect is diluted toward zero — a near-zero ρ is genuinely inconclusive. Only a clearly negative ρ refutes, because dilution shrinks a correlation and cannot flip its sign.

**Engine-primitive gap, declared before running:** the engine ships no taker-imbalance primitive and no rank-correlation/IC primitive (`backtest/` and `data_hygiene.py` both checked). Three options stated; **option (1) taken** — `scipy.stats.spearmanr`, as cells 07/09/10 used.

## Numbers (quarters first)

| quarter | slice | ρ 1h | ρ 4h | ρ 24h (n) |
|---|---|---|---|---|
| 2020Q3 | EXP | +0.122 | +0.054 | −0.159* (29) |
| 2020Q4 | CONF | +0.052 | −0.097 | −0.155 (92) |
| 2021Q1 | EXP | +0.224 | +0.070 | −0.129 (88) |
| 2021Q2 | CONF | +0.217 | +0.040 | −0.300 (91) |
| 2021Q3 | EXP | +0.149 | −0.170 | −0.532 (92) |
| 2021Q4 | CONF | +0.145 | −0.149 | −0.542 (91) |
| 2022Q1 | EXP | +0.105 | −0.264 | −0.596 (70) |
| 2022Q2 | CONF | +0.201 | −0.208 | −0.616 (91) |
| 2022Q3 | EXP | +0.046 | −0.455 | −0.714 (92) |
| 2022Q4 | CONF | +0.090 | −0.343 | −0.729 (92) |
| 2023Q1 | EXP | +0.235 | −0.138 | −0.498 (78) |
| **pooled** | | **+0.136** [+0.123, +0.149], 11/11 > 0 | −0.165, 3/11 > 0 | **−0.465** [−0.515, −0.411], 0/10 > 0 |

\* = not populated (fewer than 30 pairs). Pairs usable: 21,784 at 1h, 5,446 at 4h, 906 at 24h (536 / 134 / 24 dropped for a missing endpoint, never bridged). EXP-only vs CONF-only at 24h: −0.486 vs −0.444.

**Decay-first (24h):** signs `----------`, **0 sign flips** over 10 quarters, and the relation *strengthens* monotonically (quarter order vs ρ: −0.733), from −0.13/−0.16 in 2020Q4–2021Q1 to −0.50…−0.73 from 2021Q3. Neither monotone decay nor alternation — but the sign is the **opposite** of the claim's.

**Context (no weight):** Spearman(imb, r) = +0.701 / +0.687 / +0.650 at 1h/4h/24h, so the flow column behaves as its name says — the sanity gate passes. Rank-partial Sp(x, imb | r) = +0.111 / −0.059 / −0.273: controlling for the same-window price move **halves** the 24h figure but does not flip it. Unconditional imbalance is mildly net sell (mean −0.0026…−0.0035; only 42% of 24h windows > 0) against a volume-weighted taker-buy share of 0.4991. Imbalance by x_24h quintile: +0.0117 / +0.0034 / −0.0055 / −0.0091 / −0.0188, top minus bottom −0.0305.

## Verdict: **D4 REFUTED** (a split, of exactly D6's shape)

| k | pooled ρ | CI | share of quarters > 0 | SUP-level | REF trigger |
|---|---|---|---|---|---|
| 1h | +0.136 | [+0.123, +0.149] | 1.00 | yes | no |
| 24h | −0.465 | [−0.515, −0.411] | 0.00 | no | **yes** |

Over the claim's own window, a rise in R comes with aggressive **selling**, not buying. The buying the mechanism needs exists only inside an hour.

**Where the data points.** The effect is present at 4h and 24h with the **opposite** sign, in every populated quarter, and getting stronger. Combined with D6 (price falls over the same day), the reading is that over a day the R accounts are **passive/absorbing** — the opposite of the liquidity demanders H2 names. The pre-committed attenuation caveat does not rescue it: dilution shrinks a correlation toward zero, it cannot flip its sign, and the rank-partial shows the result is not merely the price channel. A "≤ 1h" variant of H2 (where both D6 and D4 point the claim's way) sits outside the claim's 4–24h window; it is recorded as a future-hunt candidate and **not chased**. A redirect would be a new sub-claim with its own rule file.

## What it means for later sub-claims

- **Both legs of H2's stated mechanism are now refuted on their own pre-committed rules** — the concession (D6) and the liquidity demand (D4). **D12 still runs** (explorer rule), but a D12 effect could no longer be credited to Kang-Rouwenhorst-Tang; it would need a new stated reason.
- The 1h/24h sign flip is now confirmed in **two independent quantities** (returns, cell_10; aggressive flow, cell_11). D7's residualisation and D13's lag profile must both be read against it.
- **D18** inherits a refuted premise ("position changes are liquidity demand"); it stays in the order with a weaker framing.
- **D5 is unaffected** and runs next as specified: it asks *whose* accounts move R, not what they do.
- **Ledger:** H2 0.39 → **0.31** (BELIEFS e11, tier 1, LR 0.70 as pre-committed). Four observations added, marked FULL-TRAIN descriptive. No cross-move applied to H1: no D4→H1 LR was pre-committed, and H1's own concession rows (C2, C17) will meet this evidence when they run.

**Fixed this invocation:** nothing — the cell ran correctly on its first execution, no re-run, no defect found.
**Look count:** +1 descriptive cell; 0 forward-return looks; 0 CONFIRM looks. No off-limits path was opened, listed or grepped. No data after 2023-03-19 was loaded (sliced at read and asserted in-cell).

## Files
- Rule: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_11_rule.md`
- Cell: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_11.py`
- Plot: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\plots\cell_11_d4_taker_imbalance_same_window.png`
- Logs updated: `ACCESS_LOG.md` (2 rows), `ATTEMPTS.md` (#21), `BELIEFS.md` (H2-e11, posterior 0.31, 4 observations, counter), `PLAN.md` (D4 status; next = D5)

**HALT after cell 11.** D5 not started.
