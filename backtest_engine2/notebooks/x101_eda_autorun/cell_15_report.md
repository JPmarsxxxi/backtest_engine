### Step 1b — sub-claim D14 (significance is not manufactured by overlap), cell 15

**What this step will do:**
- Write `cell_15_rule.md` — the pre-committed decision rule for **D14** — BEFORE any code is written or run, and write the cell-15 `ACCESS_LOG.md` rows before any data is touched.
- Write and run `cell_15.py`: re-run D12's operating point (ℓ = 2, h ∈ {4,8,12,24}h, EXPLORE only) and subject its IC to four inference tests that account for the 24h-lookback × up-to-24h-horizon overlap — **effective n** (Bartlett/Bayley-Hammersley on ranks), **Newey-West HAC t-stat** at maxlags ≥ L+h bars, **non-overlapping subsample** ICs with Fisher CIs, and a **block bootstrap** using the engine's `BlockBootstrapGenerator`.
- Read per-quarter HAC t-stats BEFORE any pooled number (decay-first), and aggregate the two nuisance parameters (HAC truncation, bootstrap block length) **worst-case**, with no best value selected.
- Apply the pre-committed rule, append the cell to the notebook, and update `PLAN.md`, `BELIEFS.md` and `ATTEMPTS.md`.

**Inputs it needs:** `PLAN.md`, `BELIEFS.md`, `x101_SPLITS.md`; cell_13/cell_14's ℓ=2 pooled ICs (−0.0447 / −0.0784 / −0.0941 / −0.1138) as the target to reproduce; `data/btcusdt_metrics_5m.parquet` (`count_long_short_ratio` only); `data/binance_btcusdtperp_5m.parquet` (t, t_close, close); `backtest.simulation.generators.BlockBootstrapGenerator`; statsmodels 0.14.5 for HAC.

**What it will produce:** per-quarter HAC t-stats before pooling, a naive-vs-honest inference table at each band horizon (naive SE, n_eff, HAC t at three truncations, non-overlapping Fisher CI, block-bootstrap CI over a block-length grid), the worst-case aggregation, a verdict on D14 against the pre-committed rule, and one plot.

---

## Verdict

**D14 — SUPPORTED.** All four SUPPORTED criteria hold; neither refutation branch fires. **D12's effect is not manufactured by overlap** — but the overlap is enormous, and pricing it cuts the evidence down to ordinary size.

| criterion (pre-committed) | value | passes |
|---|---|---|
| (a) **worst-case HAC t ≤ −2.0 at ≥ 3 of 4** — the headline | 4 of 4: **−2.35 · −2.97 · −3.03 · −2.91** | yes |
| (b) widest bootstrap CI entirely below 0 at ≥ 3 of 4 | 4 of 4: upper bounds −0.0040 · −0.0236 · −0.0326 · −0.0436 | yes |
| (c) n_eff ≥ 30 at ≥ 3 of 4 (conservative K) | 4 of 4: **3,324 · 1,655 · 1,178 · 768** | yes |
| (d) decay-first gate on per-quarter HAC t at 24h | signs `------`, 0 flips, trend −0.43 | yes |
| (e) REFUTE: worst-case t > −2.0 at ≥ 2 of 4 | 0 horizons | no |
| (f) REFUTE: widest CI contains 0 at ≥ 2 of 4 | 0 horizons | no |

Landed inside the pre-stated odds (SUPPORTED 45%), but **my per-horizon prediction was wrong**: the rule file expected 4h to fail, and it cleared at −2.35.

## The numbers

**Self-consistency:** reproduces cell_13's pooled IC at ℓ=2 to within **0.00004** at all four horizons (asserted in-cell), so this inference provably applies to cell_13's number rather than to a lookalike sample.

**The overlap, finally quantified.** 126,771 nominal pairs at 24h are worth **768 independent observations** — a **165x** collapse, about **one independent observation per 13.8 hours**:

| h | pooled IC | n | **n_eff** | naive t | **worst-case HAC t** | shrink |
|---|---|---|---|---|---|---|
| 4h | −0.0447 | 128,211 | 3,324 | −16.0 | **−2.35** | 7x |
| 8h | −0.0784 | 127,923 | 1,655 | −28.1 | **−2.97** | 9x |
| 12h | −0.0941 | 127,635 | 1,178 | −33.8 | **−3.03** | 11x |
| 24h | −0.1138 | 126,771 | **768** | −40.8 | **−2.91** | 14x |

**Three structurally different treatments agree.** Effective-n Fisher t (−3.16 at 24h), Newey-West HAC (−2.91), and the non-parametric block bootstrap all clear zero at all four horizons. The non-overlapping sample corroborates (24h IC −0.1118 on 439 pairs, CI [−0.2032, −0.0184]); 12h is marginal there (upper bound +0.0000) but with no sign conflict, so the INCONCLUSIVE trigger did not fire.

**Both swept nuisance parameters were worst-case aggregated, never selected.** Full sweeps printed: HAC at {1, 1.5, 2}×(L+h) bars and bootstrap blocks at {≈0.9, 1, 2}×(L+h) hours including `fit()`'s heuristic, which is reported and never preferred. No PIT rule is constructible for either — neither enters a signal, position, horizon or return — and the rule file said so before running.

## What this does and does not mean

**It closes the inference question, and that is all.** Like D2, D3 and D13, this is a **method gate**. The pre-committed LR was **1.0** precisely so a pass could not be inflated into fresh confirmation of cell_13 — that would double-count the same measurement. **H2 stays at P 0.42, still a predictor with no surviving reason.** D7 (price), D8 (vol) and D9 (funding/OI) remain the rows that decide it.

**Three things I am deliberately not burying:**
- **The effect is significant but ordinary-sized.** An honest t of 2.3–3.0 is a normal finding, not the 40-sigma the naive arithmetic implied. The margin is thin enough that the impostor controls could plausibly remove it. Nothing downstream should ever quote the naive t.
- **Only 2 of 6 quarters clear t ≤ −2.0 on their own** at 24h (2021Q3 −2.39, 2023Q1 −2.22). The pooled significance rests on **sign consistency across eras** — which is exactly what the decay-first gate tests, and it passes with 0 flips — but no single era would have established this alone. **D19 inherits this directly**, along with 2022Q3 (t −0.32 at 24h, +0.12 at 4h), still the exception cells 13 and 14 flagged.
- **Statistical strength peaks at 12h, not 24h** (−3.03 vs −2.91), because n_eff falls faster with horizon than the IC grows. This **cuts against cell_13's observation that the natural horizon might lie beyond 24h**, which was read off the IC alone. Future-hunt candidate born on EXPLORE; not chased.

**Every later stage must count n_eff, not n** — DSR deflation included, or it will be wrong by roughly 13x at 24h. That is the most transportable number here.

## Decisions I made alone

**Engine primitives (PROTOCOL §7), with the gap partly closed rather than re-declared wholesale.** The engine **does** ship the block bootstrap — `backtest.simulation.generators.BlockBootstrapGenerator`, a Politis-Romano stationary bootstrap with a `fit()` block-length heuristic — so I **used it instead of hand-rolling one**, after verifying its `sample()` indexes `self.real[idx]`, i.e. resamples whole rows, so a `T×2` `[x, fwd]` matrix keeps every pair intact. The one adaptation is stated, not hidden: the class is written for return matrices but nothing in it is return-specific. For HAC there is **no engine primitive at all** (`selection/dsr.py` is multiple-testing deflation on a PnL series; `metrics.core.sharpe_var_term` is the PSR variance of a Sharpe — neither corrects a correlation for overlap), so option (1) was unavailable, option (2) is outside an EDA cell's scope and my write scope, and the tool is statsmodels, which 14c names as a licensed EDA library.

**All four tests are off-menu**, since 14c's menu has no inference row; the rule file states which claim each one tests, as required. I also declared T2's two distortions in advance and quantified them: quarter-boundary splices are **0.0039%** of lagged cross-products, and the 5-min grid is **2.34%** incomplete.

**Bootstrap thinning.** The generator carries a per-step Python loop, so 127k rows × 1,000 paths is out of budget; T4 runs on the hourly-thinned sample (~10,600 rows), resampled **within** each quarter so no path splices eras. The thinned point estimates match the full-sample ICs closely (24h −0.1141 vs −0.1138), printed so any divergence would be visible.

**Nothing was fixed this invocation** — no earlier cell's verdict is affected, and cell 15 ran correctly on its first execution with no re-run.

## Ledger

Pre-committed: **SUPPORTED → LR 1.0** (method gate). H2 odds 0.726 unchanged → **P stays 0.42**. Recorded in `BELIEFS.md` as e15.

**Look count: +1 EXPLORE cell, 0 new predictor-conditional specifications** (no new horizon, lag, lookback or threshold — the cell re-prices existing uncertainty). **0 CONFIRM looks.** Running total: 4 EXPLORE forward-return cells.

**Next action:** **D7 — the price impostor**, the first of the three rows that now decide H2: write `cell_16_rule.md` (IC of x raw and after residualising on trailing perp returns at {6,24,72,168,720}h, a control set rather than a sweep, with the trailing 24h return's own IC as comparison), then run it as cell 16. Running order unchanged.
