# PLAN — x101 run state

**This file is the run's state. Read it first, every invocation.** It was created after cell 06 by
transcribing the runner's own Step-1 claim and its own revised decomposition verbatim from its
replies — those were produced before reports were saved to disk, so they existed nowhere in this
folder. Nothing here was added by the orchestrator: no priorities, no suggested next step.

From now on **the runner maintains this file** (see its definition file).

## CONTAMINATION RECORD — 2026-09-14, second invocation (`step_1b_decomp_report.md`)

**Ledger entry H2-e1 came from a file I was wrongly directed to read:**
`notebooks/x099_prob_ev_btc/SPLITS.md`. It records the withheld study's specification and part of its
outcome, and it is now off-limits in full. The direction to read it was the orchestrator's error.
**Consequence: the choice of first claim (H2) was not made independently of the withheld study.**
- H2-e1 is **kept** in `BELIEFS.md` and marked *STRUCK — OFF-LIMITS SOURCE*.
- Its weight is removed (applied LR 1.0), so **H2 moves from P 0.49 to 0.44**.
- H2's "Born from" line carries a provenance flag.
- Reason 3 of the original choice ("puts the x099 selection under an independent check") is struck.

Other x099 footprints in this folder, recorded here and not edited, since several are never-revise files:

| file | what it carries from x099 |
|---|---|
| `x101_SPLITS.md` L9 | cites x099 `SPLITS.md` rule 1 for the TRAIN bound. The bound itself (2017-08-18 → 2023-03-19) is now taken from the runner definition, which states the same dates |
| `x101_SPLITS.md` L99 | **quotes the leaked feature name** (`retail_ls z7`) in the "does not cure" section |
| cells 01–06 (`TRAIN_HI` comments), `ACCESS_LOG.md` L4, `DATA_ADDED.md` L70, `RUN.md` L30 | "rule 1" TRAIN bound only |
| `cell_04_rule.md` L185, `cell_04_report.md` L173, `cell_04.py` L17 | a per-day kline-loading idiom borrowed from **x099 cells 01/02/03**. So a pre-restart invocation read x099 **code**. The recorded borrowing is a load pattern, not a result |

**Caveat:** because the pre-restart invocations cite `SPLITS.md`, I cannot show that H1's grids
({1,2,4,8,12,24}h, lags {0,1,3,6,12}) were set without sight of its other sections. I inherit them as
the least-contaminated grids available and say so.

## FIRST-TEST RE-CHECK — 2026-09-14, second invocation

With e1 struck and H6 eligible (location is no longer a reason to exclude a claim), the ledger reads
**H6 0.55 · H1 0.49 · H2 0.44 · H5 0.36 · H3 0.33 · H4 0.32**. The criterion is still the largest
expected update, using planning-estimate LRs scaled by power. Full table in `BELIEFS.md`:

| claim | own update | total with cross-move |
|---|---|---|
| **H2** | **0.246** | **0.32** |
| H5 | 0.225 | 0.23 |
| H4 | 0.21 | 0.21 |
| H1 | 0.163 | 0.17 |
| H6 | 0.065 | 0.07 |

H6 loses on power: about 24 non-overlapping 4-week windows in EXPLORE. It does not lose on location.

**H2 STANDS, on narrower grounds.**
- Its lead is small and comes from planning estimates.
- H5 (OI in coins against price) is the runner-up. It is uncontaminated and has equal power.
- H2 inherits an **unknown look count** from x099's search, and the engine must be told.
- An H2 result is not an independent replication of the withheld study.
- Grids come from pre-restart files only, and the x099 point (12h, 7-day window, +1 shift) is never
  privileged.

## H2 DECOMPOSITION (Step 1b, 2026-09-14) — the live hunt

**Claim (H2, unchanged wording from `BELIEFS.md`):** a rise in Binance BTCUSDT-perp's all-account
long/short ratio R (`count_long_short_ratio`) over the trailing day predicts a negative forward
BTCUSDT-perp return over the next 4–24 hours, because the accounts that move R are small, leveraged,
uninformed position-takers whose position changes are liquidity demand; the suppliers who absorb them
are paid by a partial reversal once the demand is absorbed (Kang-Rouwenhorst-Tang's short-horizon
premium, carried to a perp account ratio).

**Notation:**
- x = log R(t) − log R(t − 24h), at 5-minute stamps.
- Forward return = log change of the perp klines `close`, which is a trade print. There is no BTC quote
  inside TRAIN, so returns cannot come from a mid (see D3).
- Entry is at the execution lag that D2 sets.
- **Slices:**
  - "desc" = all TRAIN, descriptive: predictor-vs-predictor or contemporaneous, never a forward return
    (`x101_SPLITS.md` rule 5).
  - "EXP" = EXPLORE.
  - "CONF" = CONFIRM, opened once on a frozen spec.

| # | sub-claim | falsifiable by | floor | slice | if refuted | status |
|---|---|---|---|---|---|---|
| D1 | R exists, varies, covers TRAIN; its 24h change is not stale | coverage census; exactly-zero change share | 1 existence | desc | nothing to test | **SUPPORTED by reuse**: 267,339/267,840 stamps (99.81%) from 2020-09-01 to 2023-03-19 (cells 01/05); zero-change share ≤0.18% at 5m/1h/4h/24h (cell_07). No cell |
| D2 | R stamped at `create_time` t is knowable at t (the stamp closes the snapshot window) | lead-lag Spearman of 5-min Δlog R vs 5-min perp return at lags −6…+6 bars. A peak at a positive lag means the stamp is early; it sets the minimum execution lag | 1 existence + claim-specific | EXP | every forward test runs at the lag it implies; not a kill | **SUPPORTED** (cell_08): peak ρ +0.301 at k=0; A5 0.002; A1 0; 0/6 quarters leak-like. **Execution lag for D12/D13/D17 = 2 five-minute bars** (ℓ_final 1 from 2020Q3's one-bar-late stamp, plus 1 bar publication allowance). Hygiene: metrics `c` = P(t+5m), a **look-ahead: never use the metrics file's o/h/l/c as the price at t** |
| D3 | perp trade-print closes are a usable proxy for mid returns at 1–24h | Roll bounce: first-order autocovariance of perp 5m/1h returns; implied bounce variance as a share of 4h return variance; refuted above 1% | 1 existence (hygiene, PROTOCOL §6) | EXP | effect rows blocked: they would need a mid we do not have | **INCONCLUSIVE** (cell_09): pooled worst-case bounce share at 4h 0.67% (≤1%), but only 4/6 quarters ≤1% (2020Q3 3.40%, 2021Q1 1.14%, both on the 1h sampling alone); most-favourable share ≈0 everywhere, so no refute. c is not sampling-invariant (1m ≤1.45, 5m ≤6.44, 1h ≤17.35 bp): the coarse-sampling "bounce" is price reversal. **Per the rule: D12 proceeds on trade prints with the straddle as a caveat; D13's lag sweep is the tighter test** |
| D4 | assumption: a rise in R is liquidity demand, i.e. it comes with net taker buying in the same window | Spearman(x_k, same-window taker imbalance 2·taker_buy_base/volume − 1), k = 1h and 24h, era by era | 2 assumption | desc | the "liquidity demand" leg of the reason fails; any effect needs a new reason | **REFUTED** (cell_11): 24h pooled ρ **−0.465** (CI −0.515…−0.411), negative in **10/10** quarters, 0 sign flips, strengthening (trend −0.733); 1h **+0.136**, positive in 11/11 → SUPPORTED level, so a **split**, pre-declared REFUTED. 4h census −0.165. Rank-partial given the same-window return −0.273 at 24h: not only the price channel. Attenuation cannot explain it (dilution shrinks, never flips, a sign). **Over a day R rises while aggressive flow is net SELLING** — the R accounts look passive/absorbing, the opposite of the demanders the claim names. H2 0.39 → 0.31 |
| D5 | assumption: the accounts that move R are not the top traders | R² of Δlog R on Δlog `count_toptrader_long_short_ratio` at 1h, on hours where that column exists | 2 assumption | desc | R is not a small-account series; H2 collapses toward H3 | **REFUTED** (cell_12): pooled R²_1h **0.6590** ≥ 0.35, and ≥0.35 in **9/9** populated quarters; rank twin 0.6794 agrees. Slope **+0.943** (near one-for-one), positive in 9/9. Sweep 5m 0.6117 → 24h 0.8516. Only **34.1%** of R's hourly variation is not shared with the top-trader ACCOUNT leg. **Key context:** T_c and T_s are distinct series (equal on 0.0000%, level Pearson +0.2487) with **opposite-signed** relations to Δlog R (+0.812 vs −0.222) — the smart-money/crowd opposition lives in the **count-vs-notional weighting**, not the population split. Mechanical inclusion was pre-declared as biasing toward refutation, but inclusion attenuates, it does not make legs near-parallel. H2 0.31 → 0.19 |
| D6 | side bet: demanders pay a concession on entry, so when R rises, price rises over the same window | Spearman(x, same-window perp return) at 24h and 1h, era by era; negative → refuted | 6 side bet | desc | no concession to recover; dip-buying or liquidation mechanics is the default reading and D7 carries the claim. Necessary, not sufficient (short liquidations on a rally also raise R) | **REFUTED** (cell_10): 24h pooled ρ **−0.442** (CI −0.494…−0.388), positive in 1/10 quarters; 1h +0.079 (10/11 positive) is at SUPPORTED level, so the result is a **split**; 4h census −0.186. The sign flips between 1h and 4h. Top x_24h quintile's same-day return −189 bp vs bottom +164. **R rises because price fell** is now the default reading D7 must defeat. H2 0.44 → 0.39 |
| D7 | impostor: not "R rises because price fell"; x's forward content is not trailing-price content | IC of x vs forward return, raw and after residualising x on trailing perp returns at {6,24,72,168,720}h (a control set, not a sweep); the trailing 24h return's own IC as comparison | 3 impostor | EXP | H2 is price momentum or reversal with a positioning label | not started |
| D8 | impostor: not the leverage→vol channel (#045) | corr(x, trailing realised vol); IC of x with forward return ranked within matched trailing-vol bins (never vol-normalised) | 3 impostor | EXP | a vol signal in disguise | not started |
| D9 | impostor: not funding or OI in coins | corr(x, lagged Δfunding), corr(x, ΔOI coins); partial IC controlling both. Funding is a control here, not a signal | 3 impostor | EXP | content belongs to funding (outside the corner) or to H5 | not started |
| D10 | attribution: the content is in the trailing-day change, not R's level or another lookback | IC of level log R, of log R − trailing mean, and of the change at L ∈ {6,24,72,168,720}h. Full sweep; PIT rule = best L on EXPLORE quarters strictly before the one scored; chosen-L series; the followed rule is the headline | 4 attribution | EXP | narrows to the form that carries it (redirect, new rule file) | not started |
| D11 | attribution: the content is R's own, not T's mirrored through their −0.22 change correlation (cell_07) | partial IC of x controlling Δlog T, and the reverse, on hours with both legs | 4 attribution | EXP (G hours only; carries C19's state bias) | H2 is H1/H3 in disguise | not started. **WIDENED by cell_12:** "Δlog T" was written on cell_07's −0.22, which is the **T_s** leg. cell_12 found **two** top-trader legs with opposite-signed relations to R, so D11 must control for **both T_c and T_s**. Its rule file will say so |
| D12 | **the effect:** lagged x has a negative Spearman IC with the forward perp return at h ∈ {4,8,12,24}h | IC per EXPLORE quarter first, then pooled. Grid {1,2,4,8,12,24}h (1–2h a census outside the claim). PIT horizon rule = expanding over earlier EXPLORE quarters; chosen-h series; the followed rule is the headline; sign accuracy | 5 effect | EXP | central claim refuted; map where the data points under a new rule file | **SUPPORTED** (cell_13; rule file written in an interrupted invocation that read no data, reused verbatim). **IC^PIT = −0.1104** (headline, chosen-h series [8,24,24,24,24]); pooled IC 4h −0.0447 · 8h −0.0784 · 12h −0.0941 · **24h −0.1138**, negative in 4/4 band horizons; f_neg 0.83/1.00/1.00/1.00; decay-first passes (0 sign flips, trend −0.60 = strengthening). Non-overlapping agrees (24h −0.1118). Weakest quarter **2022Q3** (+0.0118 at 1h). **Does NOT restore the reason** — a predictor in search of a mechanism |
| D13 | not a stamp artifact | D12's IC at execution lags {0,1,3,6,12} 5-min bars; a cliff between 0 and 1 → artifact | claim-specific | EXP | effect is publication timing | **SUPPORTED** (cell_14). No cliff anywhere: retention₁ = IC(ℓ=1)/IC(ℓ=0) = **0.972 / 0.986 / 0.990 / 0.992** at 4/8/12/24h (floors: 0.80 support, 0.60 cliff), absolute drop 0.0009–0.0013 of IC. **IC^PIT ≤ −0.02 at 4/4** horizons (−0.0468 / −0.0789 / −0.0979 / **−0.1155**), chosen-ℓ **[2,2,2,2,2]**, 0 switches; PIT restricted to the implementable lags {2,3,6,12} because D2 licensed 2 bars. Profile **smooth and monotone in ℓ**: an hour of delay costs 7.4% of the IC at 24h, 16.2% at 4h (geometry). Reproduces cell_13 at ℓ=2 to **0.00004** (asserted). Grid: {0,1,3,6,12} inherited verbatim from C13, **ℓ=2 added** solely for comparability with cell_13. **Method gate — pre-committed LR 1.0, H2 stays 0.42** |
| D14 | significance is not manufactured by overlap (24h lookback × up to 24h horizon) | effective n; Newey-West with lag ≥ L + h; IC on non-overlapping subsamples; block bootstrap | claim-specific | EXP | effect is inside noise | **SUPPORTED** (cell_15). Worst-case HAC t ≤ −2.0 at **4/4** band horizons (**−2.35 / −2.97 / −3.03 / −2.91**); widest block-bootstrap CI excludes 0 at **4/4** (upper bounds −0.0040 / −0.0236 / −0.0326 / −0.0436); n_eff ≥ 30 at 4/4 (**3,324 / 1,655 / 1,178 / 768**); decay-first passes (0 flips, trend −0.43). Reproduces cell_13's IC to **0.00004** (asserted). **The correction is huge and the effect survives it:** n_eff falls 165x at 24h (~1 independent obs per 13.8 h) and the naive t −40.8 becomes −2.91. **Caveat kept in view: only 2 of 6 quarters clear t ≤ −2 alone.** Engine primitive `BlockBootstrapGenerator` USED for T4. **Method gate — pre-committed LR 1.0, H2 stays 0.42** |
| D15 | shape: monotone across x quintiles (within vol bins), not carried by one tail | mean forward return by quintile; linear-in-rank least-squares fit | 7 shape | EXP | narrows to a tail rule ("contrarian at extremes") | not started |
| D16 | shape: symmetric, i.e. falls in R predict positive returns as rises predict negative ones (retail selling is liquidity demand too) | the two tails separately | 7 shape, claim-specific | EXP | asymmetry points to liquidation mechanics or a structural lean, not liquidity provision | not started |
| D17 | side bet: the reversal is partial and finishes, i.e. smaller than D6's concession and flat by 24h | cumulative forward path after top-quintile x vs the same-window concession | 6 side bet | EXP | a drift, not a recovered concession | not started |
| D18 | side bet: new positions carry it; the effect is stronger when x coincides with a rise in OI (coins) | IC of x split by the sign of same-window ΔOI | 6 side bet, claim-specific | EXP | account rotations predict as well as new positions, so "position changes are liquidity demand" is not the working part | not started |
| D19 | stability: era by era over the 6 populated EXPLORE quarters (2020Q3 Sept, 2021Q1, 2021Q3, 2022Q1, 2022Q3, 2023Q1) | decay-first gate: quarter table before pooling; monotone decay or on/off alternation → kill | 8 stability | EXP | crowding or noise | not started |
| D20 | replication out-of-period: the frozen EXPLORE spec on CONFIRM, once | frozen rule file written after the EXPLORE result | 10 replication | CONF (1 look) | fitted to EXPLORE. **CONFIRM is not fresh relative to x099**, so a pass counts for less | not started |
| D21 | replication out-of-symbol: the frozen spec on ETHUSDT perp, then BNB and SOL (the Step-0 pre-declared symbols, via `_pull_binance_metrics.py`) | same statistic, no re-tuning | 10 replication | EXP of each symbol | one coin carries it (#024) | not started |
| D22 | economics: the edge at the acting threshold is the same order as the time-varying round trip | mean forward move at the threshold vs taker fee 8–10 bp RT + spread bracket (**C1b re-run on the perp tick first**; 04-costs §4b fork re-surfaced) + funding over the hold | 9 economics | EXP | stops expression | not started |

**Dropped with reasons:**
- H1's C19 (blackout state bias): R has no blackout and EXPLORE is whole calendar quarters. D11 alone
  uses G hours and says so.
- H1's C2 (structural long lean): H2 is about changes and assumes no lean.
- H1's C10 (count vs notional): R is counted in accounts and no retail notional series exists. The part
  that matters is D4 and D18.
- Time-of-day concentration: nothing in the claim depends on it (14c: lean outside the hypothesis).
- A vol-conditioned compensation side bet: it is confounded with D8 and #045, and D18 tests the same
  mechanism with less confounding.

**Carried over from H1:**
- C1 → D1 (reuse).
- C9 → H2-e7 and D11's reason; it is not an H2 sub-claim.
- C1b's return half is superseded by cell_06: perp klines are complete with zero missing minutes.
  Its cost half feeds D22 through the pending re-run.
- C19 → dropped for H2.

**Running order:** D2 → D3 → D6 → D4 → D5 → D12 → D13 → D14 → D7 → D8 → D9 → D10 → D11 → D15 → D16 →
D17 → D18 → D19 → D20 → D21 → C1b re-run → D22.
- D2 and D3 gate every forward return.
- D6 is cheap and descriptive, and it decides which reading D7 must defeat.
- The mechanism rows (D4, D5) come before the effect so that the effect is read against a known story.
- CONFIRM (D20) opens only after every EXPLORE row.

**Done: D2 (cell_08, SUPPORTED); D3 (cell_09, INCONCLUSIVE — D12 not blocked); D6 (cell_10, REFUTED at
24h, split with 1h); D4 (cell_11, REFUTED at 24h, split with 1h); D5 (cell_12, REFUTED, R²_1h 0.6590 in
9/9 quarters); D12 (cell_13, SUPPORTED, IC^PIT −0.1104); D13 (cell_14, SUPPORTED, no cliff — retention₁
0.97–0.99); D14 (cell_15, SUPPORTED, worst-case HAC t ≤ −2 at 4/4, n_eff 768 at 24h). Next action: **D7 —
the price impostor**, the first of the three rows that now decide H2: write `cell_16_rule.md` (IC of x
raw and after residualising on trailing perp returns at {6,24,72,168,720}h — a control set, not a sweep —
with the trailing 24h return's own IC as comparison), then run it as cell 16.** Running
order unchanged.

**Carry forward from D14 (cell_15):**
- **The inference question is closed and nothing else changed.** D14 is the fourth **method gate** (with
  D2, D3, D13): it removes a way D12's number could have been false and says nothing about its sign or
  size. LR pre-committed at 1.0 so a pass could not be inflated into fresh confirmation of cell_13.
  **H2 stays at P 0.42, still a predictor with no surviving reason — D7, D8 and D9 remain the rows that
  decide it.**
- **Every later stage must count n_eff, not n.** 126,771 nominal pairs are worth **768** independent
  observations at 24h. The downstream engine's DSR deflation, and any t-stat anyone computes on this
  predictor, must use the effective count or they will be wrong by ~13x. This is the single most
  transportable number the cell produced.
- **The effect is significant but ordinary-sized.** Honest t between 2.3 and 3.0 across the band — a
  normal finding, not the 40-sigma the naive arithmetic implied. **Nothing downstream should quote the
  naive t**, and the margin is thin enough that D7/D8/D9 could plausibly remove it.
- **Only 2 of 6 quarters clear t ≤ −2 alone** (2021Q3, 2023Q1). The pooled result rests on sign
  consistency, which is what the decay-first gate tests and it passes — but **D19 must read this
  directly**, as cells 13 and 14 already flagged for 2022Q3 (t −0.32 at 24h, +0.12 at 4h).
- **Statistical strength peaks at 12h, not 24h** (t −3.03 vs −2.91) because n_eff falls faster than the
  IC grows. This **cuts against cell_13's "the peak may lie beyond 24h"**, which was read off the IC
  alone. Recorded as a future-hunt candidate born on EXPLORE; **not chased**.
- **D22 (economics) is unaffected by this row** — it prices an edge, not a t-stat — but it should note
  that the per-observation edge is being earned roughly once every 14 hours at 24h, not every 5 minutes.

**Carry forward from D13 (cell_14):**
- **The artifact route is closed, and nothing else changed.** D13 is a **method gate** like D2 and D3: it
  removes a way D12's number could have been false and says nothing about its sign or size. The LR was
  pre-committed at 1.0 so a pass could not be inflated into fresh confirmation of cell_13. **H2 stays at
  P 0.42, still a predictor with no surviving reason — D7, D8 and D9 remain the rows that decide it.**
- **D3's straddle is now mostly answered, but not its magnitude half.** Bounce acts at lag 1 and cell_09
  found 5-min reversal at lag 2, yet the IC is −0.1070 at 24h a full hour past the stamp. Neither drives
  the effect. **What cell_14 cannot do is recover a mid that does not exist on disk**, so the trade-print
  caveat still applies to sizes — it matters for **D22 (economics)**, not for existence.
- **D14 inherits an unchanged target.** The operating point is confirmed at ℓ = 2 and reproduces cell_13
  exactly, so D14's inference runs against IC(2,h) = −0.0447 / −0.0784 / −0.0941 / −0.1138 with no
  re-derivation. Overlap, not timing, is now the live threat to significance.
- **The effect is barely latency-sensitive** (7.4% of IC lost per hour of delay at 24h). Recorded as a
  signal-construction input for a later stage; **not acted on in this run**.
- **2022Q3 is still the exception and gets worse with lag** at 4h (+0.0038 at ℓ=0 → +0.0080 at ℓ=12).
  **D19** must read it directly, as cell_13 already flagged.
- The PIT lag rule is **pinned to the boundary** of the implementable set (always ℓ=2, 0 switches) — the
  same boundary effect cell_13 recorded for its horizon rule. Robust, but not discriminating.

**Carry forward from D12 (cell_13):**
- **H2 now has a measured effect and no surviving reason.** D6/D4/D5 refuted all three premises; D12
  SUPPORTED. The claim is a **predictor in search of a mechanism** — it can be credited neither to
  Kang-Rouwenhorst-Tang nor to "the crowd" as a distinct population, and it needs a **new stated reason**.
  **D7, D8 and D9 are now the rows that decide H2.**
- **The trailing-price impostor points the WRONG WAY, so D7 has more to explain, not less.** The trailing
  24h return's own IC against the same forward returns is only **−0.020…−0.036**, and cell_10 measured
  Spearman(x_24h, trailing 24h return) at **−0.44**. The product-of-correlations contribution of the price
  channel to x's forward IC is therefore ≈ **+0.009 — the opposite sign** to the −0.11 observed. This is an
  approximation, not a residualisation; D7 does the real test, but it should expect the effect to
  **strengthen** under the control, not vanish.
- **2022Q3 is the weak quarter** (+0.0118 at 1h, +0.0054 at 4h, only −0.0295 at 24h). D19 must read it
  directly rather than through the pooled number.
- **The effect is monotone increasing in horizon across the whole grid** (1h −0.016 → 24h −0.114) with no
  peak inside the tested band, so the natural horizon may lie **beyond 24h** — outside the claim's band and
  outside the inherited grid. Future-hunt candidate, born on EXPLORE, **not chased**.
- **Sign accuracy is barely above chance** (0.4988 at 1h → 0.5346 at 24h) while the 24h top-minus-bottom
  quintile spread is −128 bp, and the tails are lopsided (Q1 +82.7 bp vs Q5 −45.4 bp). The content is in
  magnitude and tails, not hit rate — D15 (shape) and D16 (symmetry) inherit this directly.
- **Cost sanity passes at context level:** top-minus-bottom quintile move −34.2/−59.8/−83.4/−128.1 bp at
  4/8/12/24h against an 8–10 bp round-trip taker fee. It is a long-short spread, so one leg is about half,
  and spread and funding are not in it. **D22 is still the real row.**
- **Census flag resolved for filtered counts:** cell_13 counts 261,580 usable R stamps, reproducing
  cell_12's number exactly. The gap to cell_01's 267,339 non-null is the exact-grid/positive/dedup filter,
  not a data defect.

**Carry forward from D5 (cell_12):**
- **All three of H2's premises are now refuted on their own pre-committed rules** — the concession (D6),
  the liquidity demand (D4), and now the identity of the movers (D5). D12 still runs under the explorer
  rule, but a D12 effect can be credited neither to Kang-Rouwenhorst-Tang nor to "the crowd" as a
  distinct population. **It would need a new stated reason.**
- **There are TWO top-trader legs, not one, and they point opposite ways.** `count_toptrader_ls` (T_c,
  accounts) is +0.812 with Δlog R; `sum_toptrader_ls` (T_s, position value) is −0.222 (cell_07). They are
  equal on 0.0000% of shared stamps. **Every later row that says "T" must say which.** D11 is widened to
  control for both.
- **The smart-money/crowd opposition in this dataset is a count-vs-notional effect**, not a population
  effect. That is H1's C10 question, and C10 is now H1's decisive row.
- Co-movement strengthens with window (0.61 at 5m → 0.85 at 24h) and is weakest in the two most recent
  populated quarters (0.457, 0.501). Recorded, not chased.
- **Census discrepancy flagged:** cell_12 counts 261,580 usable R stamps under its pre-committed filter
  vs cell_01's 267,339 non-null. Cannot affect D5 (its pairs require exact-grid stamps on both legs; its
  1h count matches cell_07's G hours to within 39 pairs). Check before any cell relies on R's absolute
  census.

**Carry forward from D4 (cell_11):**
- **Both legs of H2's stated mechanism are now refuted on their own pre-committed rules** — the
  concession (D6) and the liquidity demand (D4). D12 still runs (explorer rule), but a D12 effect can no
  longer be credited to Kang-Rouwenhorst-Tang; it would need a new stated reason.
- The 1h/24h sign flip is now confirmed in **two independent quantities** (returns, cell_10; aggressive
  flow, cell_11). D13's lag profile and D7's residualisation must both be read against it.
- **D18** (new positions vs rotations, "position changes are liquidity demand") inherits a refuted
  premise. It stays in the running order but its framing is now weaker than when it was written.
- D5 is unaffected by D4 and runs as specified: it asks *whose* accounts move R, not what they do.
- Taker imbalance and the same-window return are +0.65…+0.70 rank-correlated at every k, so the two
  descriptive rows are largely one channel — but the rank-partial (−0.273 at 24h) shows they are not
  identical.

Carry forward from D6:
- x_24h is −0.44 rank-correlated with the same-day trailing return, and more strongly so from 2021Q3. D7
  (residualise on trailing returns) is now the row most likely to decide H2. D12 must be read next to it,
  never alone.
- D4 should be read against D6: if taker flow over 24h is net selling while R rises, "liquidity demand
  by the R accounts" is not what the aggressive flow shows.
- D17 has no same-window concession at 4–24h to compare a reversal against, only at ≤ 1h.

Carry forward from D3:
- 5-min returns reverse at lag 2 (pooled −0.038, 6/6 quarters) and hourly returns reverse in 2020Q3/2021Q1.
  That is unconditional price reversal. D7 must show x's content is not this, and D13 reads the lag profile.
- About half of cell_08's k=+1 dip (−0.017 of −0.034) is mechanical.
- The Roll number is **not** a cost input. The 04-costs §4b fork is re-surfaced at the C1b re-run before D22.

## RESTART 2026-09-14 — Step 1 redone under the Bayesian rules (`step_1_report.md`)

- **Split declared:** `x101_SPLITS.md`. Q1+Q3 are EXPLORE, Q2+Q4 are CONFIRM. There is a 24h embargo at
  the start of each quarter and a purge of each horizon's length at every quarter end. Every
  forward-return test runs on EXPLORE first, and CONFIRM opens once per frozen specification.
- **Ledger:** `BELIEFS.md`. Six claims are scored. The claim below is now **H1** (P 0.49), a candidate
  like any other.
- **Chosen first test: H2** (P 0.49), which is not the claim below:
  > A rise in Binance BTCUSDT-perp's all-account long/short ratio over the trailing day predicts a
  > negative forward perp return over the next 4–24h, because retail position changes are liquidity
  > demand and the suppliers who absorb them are paid by a partial reversal (Kang-Rouwenhorst-Tang
  > short-horizon premium).
- **Why H2 first:** it nests in H1 (it is H1's C12 leg), gives about 11,300 EXPLORE hours with no 2022
  blackout, ~~and puts the x099 study's selection under an independent check~~. **That third reason is
  struck** (see CONTAMINATION RECORD above): it came from an off-limits file. H2's P is now 0.44, not
  0.49. The choice was re-checked and stands on the first two reasons.
- **Step 0 corner is unchanged** (crowd positioning × Binance USDT perps × directional; funding
  excluded).
- **H1's four measured sub-claims stay valid as measurements:**
  - C1 is SUPPORTED.
  - C9 is SUPPORTED, and it enters H2's ledger.
  - C1b is REFUTED and flagged CHANGES.
  - C19 is REFUTED and flagged RELABELLED.

  **H1 is PAUSED, not dropped.** Its running order resumes if the H2 result or the ledger makes it the
  best next test.
- **Next action (as of the restart):** Step 1b for H2: decompose, reuse C1/C9, write the first rule file.
  **Done 2026-09-14 (second invocation):** the decomposition is D1–D22 (see H2 DECOMPOSITION above), and
  the impostor "R rises because price fell" is D7. **Current next action: `cell_08_rule.md` for D2.**

## The claim (Step 1, passed both judges) — now candidate H1, PAUSED

> A widening of the gap between Binance's retail account long/short ratio (`count_long_short_ratio`)
> and its top-trader position long/short ratio (`sum_toptrader_long_short_ratio`) predicts the sign
> of the forward BTCUSDT/ETHUSDT perp return over the next few hours, in the direction the top
> traders leaned, because retail's long lean is structural and price-insensitive — retail extends
> long without demanding a better price — so the accounts absorbing the other side must be induced to
> carry unwanted inventory, and the price concession that induces them is recovered as that
> inventory is worked off.

**Source:** cookbook catalog, `part-3g-etfs-futures.md` Ch.30 "Follow the (smart) money — COT".
**Corner (Step 0):** crowd-positioning quantity series on crypto perps (funding excluded) × Binance
USDT perps, BTC+ETH primary, BNB+SOL pre-declared replication × directional predictability.
Frozen axis: idea/dataset.

## Decomposition (revised against the skill-14c floor; both judges passed)

| # | sub-claim | falsifiable by | floor row | status |
|---|---|---|---|---|
| C1 | gap well-defined, non-degenerate, enough usable TRAIN coverage, legs not near-duplicates | monthly census; Spearman between legs; IQR and modal share of G | existence | **SUPPORTED** — cell 01 |
| C1b | forward-return side and cost side exist on the same 14,633 usable hours; price-column identity and knowability stated | coverage census of mid and cost on C1's hours; forward-mid availability per horizon | existence | **REFUTED** — cell 03 (supersedes cell 02). Cell 06 assigned it **CHANGES** (tick reasoning built on spot's constant 0.01 tick; perp tick went 0.01→0.1 on 2022-02-16). Verdict stands until re-run. |
| C2 | retail's long lean is structural, not price-chasing | share of bars with retail ratio > 1; signed corr of retail level on trailing 24h/7d/30d return | assumption | not started |
| C9 | the two legs are opposite sides of the same book | sign and stability of corr(legs) across frequency, sub-period, symbol; enters with a known conflict +0.269 (BTC) / −0.745 (ETH) / −0.120 (prior art) | assumption | **SUPPORTED** — cell 07. On CHANGES: BTC ρ_1h −0.222, negative in 9/9 quarters and at every k (5m/1h/4h/24h). Level conflict was slow co-drift (BTC level +0.78 in 2020, negative from 2021Q4). Caveats: 2020Q4 ≈ 0 (−0.007). The test cannot tell counterparties from opposite reactions to price, so **C2 and C3 now decide it**. |
| C10 | G measures population disagreement, not a count-vs-notional weighting artifact | rebuild as `G_cc = log(count_ls) − log(count_toptrader_ls)`; corr(G, G_cc); does C4's effect survive on G_cc | assumption | not started. **NOW H1'S DECISIVE ROW (cell_12).** D5 largely pre-answers it: Δlog R and Δlog T_c are +0.812 correlated with slope ≈0.943, so G_cc's *changes* largely cancel — from cell_12's printed slopes, Var(ΔG_cc)/Var(Δlog R) ≈ **0.34** (a derivation, not a separate measurement). **H1 must not be resumed before C10 runs.** |
| C11 | the claim's quantity is a widening (change), not a level | IC of level G, of ΔG over matched lookbacks, and of G minus trailing mean; PIT lookback rule, full sweep | claim-specific | not started |
| C3 | G is not a disguised price, vol, funding or OI signal | corr vs trailing return, trailing vol, funding, OI and OI-in-USD; target ranked within matched vol bins, never vol-normalised | impostor | not started |
| C12 | the edge lives in the difference, not in one leg | IC of retail leg alone, top-trader leg alone, and G; IC of G orthogonalised to each leg | attribution | not started |
| C4 | G has directional predictive content at a few-hour horizon, in the top-trader direction | Spearman IC and sign accuracy of lagged G vs forward return at h ∈ {1,2,4,8,12,24}h; full sweep, PIT horizon rule, chosen-horizon series, followed-mechanism number as headline | the effect | not started |
| C13 | not a publication-stamp artifact | C4's IC at execution lags {0,1,3,6,12} five-minute bars | claim-specific | not started |
| C14 | significance not manufactured by overlap and G's autocorrelation | effective-n; Newey–West / non-overlapping subsamples / block bootstrap vs naive t | claim-specific | not started |
| C5 | monotone in G, not carried by one tail | mean forward return by vol-matched G quantile bin | shape | not started |
| C15 | asymmetric, concentrated on G>0 | split the two tails; symmetry refutes the structural-long framing | shape | not started |
| C16 | side bet: funding co-moves with G | corr(G, contemporaneous and forward funding); does C4 survive controlling for funding | side bets | not started |
| C17 | side bet: concession-then-recovery is a hump, not a drift | cumulative forward return path conditional on high G | side bets | not started |
| C18 | side bet: the inventory works off on the payoff clock | AR(1)/ACF half-life of G and ΔG vs C4's chosen horizon | side bets | not started |
| C6 | not era-specific noise | era-by-era edge on a calendar-quarter grid fixed before looking; verdict withheld below 3 populated eras | stability | not started |
| C19 | usable hours are not a state-biased sample created by the archive blackout | vol, abs return, trend sign: usable vs unusable TRAIN hours | claim-specific | **REFUTED** — cell 04. Cell 06 assigned it **RELABELLED** (numbers computed on SPOT prints; returns transfer to the perp, corr 0.9992; secondary comparison is intrinsically spot-only). |
| C7 | edge same order as the contemporaneous, time-varying round trip | mean forward move at acting threshold vs bar-specific cost at C4's chosen horizon | economics | not started |
| C8 | replication — ETH pre-declared underpowered, weight moved | ETH directional read, no verdict weight; replication weight to the held-aside 2022-12→2023-03 BTC block and to G_cc | replication | not started |

## Running order — as the runner proposed it at decomposition time

C1b → C19 → C9 → C10 → C11 → C2 → C3 → C4 → C13 → C14 → C12 → C5 → C15 → C16 → C17 → C18 → C6 → C7 → C8

The runner may revise this order. A revision is logged in `ATTEMPTS.md` with its reason.

**Revised order (ATTEMPTS #12, before cell 07):** C9 → C10 → C11 → C2 → C3 → C4 → C13 → C14 → C12 → C5 →
C15 → C16 → C17 → C18 → C6 → **C1b re-run (perp tick, perp klines)** → C7 → C8. Reason: the C1b CHANGES flag
only matters for cost, and C7 is the only sub-claim that uses cost, so the re-run moves to just before C7.
C19 needs no re-run.

**Done so far (H1):** C1, C1b, C19, C9. **H1 is PAUSED as of the 2026-09-14 restart.** When it resumes,
its next row is C10 (rebuild the gap as `G_cc`, both legs counted in accounts). **The run's next action
is D2 of H2's decomposition (`cell_08_rule.md`)** (see H2 DECOMPOSITION at the top).

## Non-sub-claim cells

| cell | what | outcome |
|---|---|---|
| 02b | redirect after C1b: why the estimator failed | C1b-i SUPPORTED — estimator clips to zero, not missing input |
| 05 | provenance probe: is the 2022 top-trader blackout Binance's or our puller's? | source defect; puller exonerated; extent narrower than the tracker states (2022 = 12.73% present, June 79%, Dec 56%) |
| 06 | instrument fix: price file was SPOT; banked the PERP's klines | returns transfer (corr 0.9992); perp tick changed 0.01→0.1 on 2022-02-16. Banked `data/binance_btcusdtperp_1m.parquet`, `_5m.parquet`, puller `_pull_binance_perp_klines.py` |

## Data on hand (as of cell 06)

- Positioning: `btcusdt_metrics_5m.parquet` (perp, 2020-09→), `ethusdt_metrics_5m.parquet` (perp, 2021-12→)
- Perp prices: `binance_btcusdtperp_1m.parquet`, `binance_btcusdtperp_5m.parquet` (2020-01-01 → 2023-03-19 23:59, zero missing minutes)
- Spot prices: `binance_btcusdt_1m/` (2017-08-17 →) — SPOT, not perp
- Funding: `btcusdt_funding_8h.parquet` (perp)
- Quotes (bid/ask) for BTC inside TRAIN: **none on disk**
- **Trap (cell_08):** `btcusdt_metrics_5m.parquet`'s `o,h,l,c,v,n,tbv` belong to the kline bar that OPENS at
  `create_time`. Its `c` equals P(t+5m) on 100% of rows. Take prices from `binance_btcusdtperp_*.parquet`
  using `close_time`, never from the metrics file
