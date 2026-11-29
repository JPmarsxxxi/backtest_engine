### Step 1b — H2 decomposition (with the contamination recorded and the first-claim choice re-checked; no cell run)

**What this step will do:**
- Re-read the runner definition, `PLAN.md`, `BELIEFS.md`, `step_1_report.md`, skill 14c, and the run's logs.
- Record that H2-e1 came from an off-limits file. Keep the entry, mark its provenance, and strike its weight.
- Map every other x099 citation inside this folder. The search stays inside this folder; no off-limits path is opened.
- Re-check the first-claim choice under the two changed rules (e1 inadmissible; claims outside the Step-0 area eligible), and say whether H2 stands.
- Decompose the chosen claim against the 14c ten-question floor plus claim-specific rows, and say which of H1's measurements carry over.
- Log ATTEMPTS #16, update `PLAN.md` and `BELIEFS.md`, and save this report. Run no cell and open no data.

**Inputs it needs:** `PLAN.md`, `BELIEFS.md`, `step_1_report.md`, `ATTEMPTS.md`, `x101_SPLITS.md`, `cell_07_report.md`, `DATA_ADDED.md`, `skills/14c-eda.md`, `finding-alphas/lenses/flow.md` (KRT abstract, L103).

**What it will produce:** a contamination record in `PLAN.md` and `BELIEFS.md`; a re-scored ledger with a stated verdict on the first claim; the H2 decomposition table D1–D22 with its floor-coverage check and running order; and ATTEMPTS row #16.

---

## 1. Contamination record

**H2-e1 came from `notebooks/x099_prob_ev_btc/SPLITS.md`. That file is now off-limits in full, and I read it because I was wrongly directed to.** So the choice of H2 as the first claim was not made independently of the withheld study.

What I did about it:
- **Kept e1 in the ledger**, marked *STRUCK — OFF-LIMITS SOURCE*.
- Set its applied LR to 1.0, which moves H2 from **P 0.49 to 0.44**.
- Added a provenance flag to H2's "Born from" line.

Other x099 footprints in this folder, recorded in `PLAN.md` and not edited:
- **`x101_SPLITS.md`:** L9 cites x099 rule 1 for the TRAIN bound, and L99 **quotes the leaked feature name**. The file is never-revise, so it is recorded, not edited. The bound is now sourced from the runner definition, which gives the same dates.
- **Cells 01–06, `ACCESS_LOG.md`, `DATA_ADDED.md`, `RUN.md`:** cite "rule 1" for the TRAIN bound only.
- **`cell_04` rule, report and code:** borrowed a kline-loading idiom from x099's cells 01/02/03. So a pre-restart invocation read x099 **code**. What was borrowed is a load pattern, not a result.

This invocation opened nothing off-limits. The only grep for "x099" was confined to `notebooks/x101_eda_autorun/`.

## 2. Re-check of the first claim — **H2 stands, on narrower grounds**

Re-scored ledger:

| H6 | H1 | H2 | H5 | H3 | H4 |
|---|---|---|---|---|---|
| 0.55 | 0.49 | **0.44** | 0.36 | 0.33 | 0.32 |

H6 is now eligible, because location no longer excludes a claim.

**Criterion (unchanged):** the largest expected update, E|ΔP| = P·(P_s−P) + (1−P)·(P−P_r).
- The LR pairs are **planning estimates**, set before any test.
- Log-LR is scaled by usable EXPLORE sample.

| claim | LR pair | own E\|ΔP\| | + cross-move | total |
|---|---|---|---|---|
| **H2** (11,328 h, no blackout) | 3 / 0.33 | **0.246** | H1: 0.076 | **0.32** |
| H5 (OI coins, same hours) | 3 / 0.33 | 0.225 | ≈0 | 0.23 |
| H4 (perp klines) | 3 / 0.33 | 0.21 | ≈0 | 0.21 |
| H1 (6,976 h, C19-biased) | 1.97 / 0.51 | 0.163 | small | 0.17 |
| H6 (≈24 non-overlapping 4-week obs) | ≈1.3 / 0.77 | 0.065 | — | 0.07 |

**Why H2 stands:**
- **Struck:** reason 3 of the original choice ("puts the x099 selection under an independent check"). That reason was the contamination itself.
- **Surviving:** reasons 1 (one test moves two claims) and 2 (the most power).
- With e1 at zero weight, H2 still has the largest expected update. H6 loses on power, not on location.

**What the re-check cannot cure:**
- I know an earlier study selected a transform of R at 12h, and that cannot be un-read.
- H2 inherits an **unknown look count** from x099's search, and the engine must be told.
- An H2 result is **not an independent replication** of the withheld study.

**Safeguards:**
- Every grid is inherited from a pre-restart file: horizons {1,2,4,8,12,24}h (H1 C4), lookbacks {6,24,72,168,720}h (cell_04), and lags {0,1,3,6,12} bars (H1 C13).
- The x099 point (12h, 7-day window, +1 shift) is reported like any other value and is never privileged.
- Stamp alignment is **measured** (D2), not assumed from the leak.
- Caveat: the pre-restart invocations cite `SPLITS.md`, so I cannot prove that those grids were set blind to its other sections.

**Decision I took alone.** What I would have asked: *"The leak points at R. Keep H2 first, since it has the largest expected update with e1 struck, or give up some power and test H5 first, which is uncontaminated and the runner-up by 0.02 on its own update?"* I kept H2. H2's lead rests on its cross-move to H1 and on planning numbers. A judge who weighs independence above that 0.09 total margin would have picked H5.

## 3. Decomposition of H2

**Claim:** a rise in R (`count_long_short_ratio`, Binance BTCUSDT perp) over the trailing day predicts a negative forward perp return at 4–24h. **Reason:** R's movers are small uninformed accounts whose position changes are liquidity demand, and suppliers are paid by a partial reversal (KRT).

**Notation and slices:**
- x = 24h change of log R.
- Returns are perp klines `close`, a **trade print**. There is no BTC quote inside TRAIN (cell_03), so there is no mid (see D3).
- "desc" = all TRAIN, predictor-vs-predictor or contemporaneous only (`x101_SPLITS` rule 5).
- EXP = EXPLORE. CONF = CONFIRM, opened once.

| # | sub-claim | falsifiable by | floor | slice |
|---|---|---|---|---|
| D1 | R exists, varies, covers TRAIN; x not stale | coverage; zero-change share | 1 | desc — **SUPPORTED by reuse** (99.81% of stamps, cells 01/05; ≤0.18% zero changes, cell_07) |
| D2 | R at `create_time` t is knowable at t | lead-lag Spearman of 5m Δlog R vs 5m return, lags −6…+6; a positive-lag peak sets the execution lag | 1 + claim-specific | EXP |
| D3 | trade-print closes proxy the mid at 1–24h | Roll bounce on perp 5m/1h; bounce share of 4h variance > 1% → refuted | 1 (hygiene) | EXP |
| D4 | a rise in R is liquidity demand (net taker buying in the same window) | Spearman(x_k, taker imbalance), k = 1h/24h, era by era | 2 | desc |
| D5 | R's movers are not the top traders | R² of Δlog R on Δlog `count_toptrader_long_short_ratio` | 2 | desc |
| D6 | concession on entry: R up ⇒ price up in the same window | Spearman(x, same-window return); negative → refuted (necessary, not sufficient) | 6 | desc |
| D7 | **impostor: not "R rises because price fell"** | IC of x raw vs residualised on trailing returns {6..720}h; trailing return's own IC | 3 | EXP |
| D8 | not leverage→vol (#045) | corr(x, trailing vol); IC within matched vol bins | 3 | EXP |
| D9 | not funding or OI in disguise | partial IC controlling lagged Δfunding and ΔOI in coins | 3 | EXP |
| D10 | the change, not the level or another lookback | full L sweep {6,24,72,168,720}h plus level; PIT expanding-quarter rule; chosen-L series; followed-rule headline | 4 | EXP |
| D11 | R's own content, not T's mirrored (C9 ρ −0.22) | partial IC of x controlling Δlog T | 4 | EXP (G hours, C19-biased) |
| D12 | **effect:** lagged x has negative IC at h ∈ {4,8,12,24}h | quarter table first; grid {1,2,4,8,12,24}h; PIT horizon rule; chosen-h series; followed-rule headline | 5 | EXP |
| D13 | not a stamp artifact | IC at lags {0,1,3,6,12} bars; a cliff at 0→1 means an artifact | specific | EXP |
| D14 | significance not made by overlap | effective n, Newey-West lag ≥ L+h, non-overlapping subsamples, block bootstrap | specific | EXP |
| D15 | monotone across quintiles, not one tail | quintile means within vol bins; linear-in-rank fit | 7 | EXP |
| D16 | symmetric: R falls ⇒ positive return | tails separately | 7, specific | EXP |
| D17 | the reversal is partial and finishes (< D6 concession, flat by 24h) | cumulative path after top-quintile x | 6 | EXP |
| D18 | new positions carry it (stronger when ΔOI coins > 0) | IC split by sign of ΔOI | 6, specific | EXP |
| D19 | stable era by era over 6 EXPLORE quarters | decay-first gate before pooling | 8 | EXP |
| D20 | out-of-period replication (not fresh vs x099; counts for less) | frozen spec, one look | 10 | CONF |
| D21 | out-of-symbol: ETH, then BNB/SOL (pre-declared at Step 0) | frozen spec, no re-tuning | 10 | EXP per symbol |
| D22 | edge ~ time-varying round trip | fee 8–10 bp RT + spread bracket (C1b re-run on perp tick; 04-costs §4b fork) + funding | 9 | EXP |

**Floor coverage (no floor row dropped):**

| floor row | sub-claims |
|---|---|
| 1 | D1, D2, D3 |
| 2 | D4, D5 |
| 3 | D7, D8, D9 |
| 4 | D10, D11 |
| 5 | D12 |
| 6 | D6, D17, D18 |
| 7 | D15, D16 |
| 8 | D19 |
| 9 | D22 |
| 10 | D20, D21 |

**Rows beyond the floor (claim-specific):** D2, D5, D11, D13, D14, D16, D18, and the hygiene half of D3.

**Considered and dropped, with reasons:**
- **H1's C19 (blackout state bias):** R has no blackout. D11 alone uses G hours and carries that bias explicitly.
- **H1's C2 (structural lean):** H2 is about changes and assumes no lean.
- **H1's C10 (count vs notional):** no retail notional series exists. What matters from it is covered by D4 and D18.
- **Time-of-day concentration:** nothing in the claim depends on it.
- **Vol-conditioned compensation:** confounded with D8 and #045. D18 is the cleaner side bet.

**Carried over from H1:**
- C1 → D1.
- C9 → H2-e7 and D11's reason.
- C1b's return half is superseded by cell_06 (perp klines complete). Its cost half feeds D22 through the pending re-run.
- C19 → dropped for H2.

**Running order:** D2 → D3 → D6 → D4 → D5 → D12 → D13 → D14 → D7 → D8 → D9 → D10 → D11 → D15 → D16 → D17 → D18 → D19 → D20 → D21 → C1b re-run → D22.
- D2 and D3 gate every forward return.
- D6 decides which reading D7 must defeat.
- CONFIRM opens last.

## What passed or failed against expectation

- **Contamination recorded as instructed.** I also found one footprint I did not expect: cell_04 borrowed code from x099's cells.
- **The re-check did not flip the choice**, but the margin is thin and rests on planning estimates. H5 is a close, uncontaminated runner-up.
- **Decomposition:** 22 rows, all ten floor rows covered, eight rows claim-specific. D6 is the sharpest discriminator I found, because the liquidity-demand story and the dip-buying story predict **opposite** contemporaneous signs.
- **Fixed this invocation:** H6's "not eligible" label is withdrawn in `BELIEFS.md`, because the rule changed. Nothing else needed fixing.

## Files
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\step_1b_decomp_report.md`
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\PLAN.md` (contamination record, re-check, H2 decomposition, next = D2)
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\BELIEFS.md` (e1 struck, H2 0.44, H6 eligible, re-check table)
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\ATTEMPTS.md` (row #16, zero looks)

**HALT.** No cell run, no data opened. Next is `cell_08_rule.md` for D2.
