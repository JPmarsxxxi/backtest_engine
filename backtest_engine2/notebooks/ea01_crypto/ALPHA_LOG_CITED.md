# ALPHA_LOG_CITED - the batch tracker lines this run's claims cite

The full `alpha_log.md` is not on this machine. These are the exact lines `SUBCLAIMS.md` and
`CLAIMS.md` cite, with two lines of context either side, labelled with their original line
numbers so a citation like `alpha_log.md:81` can be looked up here.

**Tracker verdicts are hypotheses at roughly 30% trust. Record them where they touch your
sub-claim; never obey them.**

## alpha_log.md lines 74-111

  74: ## Session 2026-09-03/08 — #047 POKER LENS on BTC (Chen & Ankenman, *The Mathematics of Poker*): probability / EV / Bayesian updating as a trading frame. **FINDINGS ONLY — arc OPEN, no verdict. I SPENT VAL TWICE (both pre-registered, both recorded below).** Notebooks `backtest_engine2/notebooks/x099_prob_ev_btc/` (26 research cells) and `.../x100_engine_val/` (9 engine cells).
  75: 
  76: **The signal.** Binance `count_long_short_ratio` — the share of ACCOUNTS long vs short on BTCUSDT perpetuals — as a 7-day rolling z-score, traded as *fade the crowd*. Endpoint `/futures/data/globalLongShortAccountRatio`, period 5m.
  77: 
  78: ### What was measured
  79: 
  80: **On TRAIN (2020-09 → 2023-03), the effect is real and survives every in-sample test we could build.**
  81: - IC (Spearman, non-overlapping): **6h −0.0727 (t −4.38) · 12h −0.0874 (t −3.72) · 24h −0.0573**. Sign consistent across all windows and horizons tested.
  82: - 13 of 13 cells at |t|>3 in the cell-9 scan share the sign; `toptrader_ls` (size-weighted) is silent while `count_toptrader_long_short_ratio` is **rho 0.97 with retail_ls and takes the same position 99.8% of bars** — one series, two names, not two witnesses.
  83: - Not mean reversion: the identical quintile rule on trailing returns **loses in all 9 configurations** (−6 to −47 bp net); on bars where crowd and reversion disagree (16% agreement), the crowd signal is *stronger* (+9.26 shrunk, p 91.7%).
  84: - Not beta: `mean(side)·mean(move)` is under 0.5 bp everywhere on the quintile rule.
  85: - Engine-reproduced: `backtest/` on a different price source gives TRAIN **+18.84 shrunk** vs the hand-rolled notebook's +13.12.
  86: 
  87: **Two nulls, both pre-registered, both p = 0.032 (0 of 30).**
  88: - Narrow null (rotate the feature, replay 24 rule settings): best-of-search on noise = **−0.61 bp**.
  89: - Wide null (rotate all 5 opponent features, let the pipeline pick its own by IC t, then search): noise best = **−1.42 bp**; real = +7.32. Under noise the criterion picks `retail_ls` only 7% of the time (20% = uninformative).
  90: - **The Bayesian prior absorbs the multiple-testing penalty on its own** — measured, not assumed. Inflation from nominal to permutation p was 1.1×, not the large factor I expected.
  91: 
  92: **VAL (2023-03-25 → 2023-11-30, 251 days) — spent twice, both pre-registered in `SPLITS.md` before the run, same unrelaxed bar.**
  93: 
  94: | crossing | rule | n | gross | cost | net | t | shrunk |
  95: |---|---|---|---|---|---|---|---|
  96: | #1 | our `q_in`=0.90 | 195 | 4.05 | 10.19 | **−6.13** | −0.44 | −8.43 |
  97: | #2 | the book's indifference, `q_in`=0.50 | 255 | 3.02 | 8.79 | **−5.77** | −0.54 | −7.07 |
  98: 
  99: **THE IC DID NOT DECAY — IT INVERTED.** 12h: TRAIN **−0.0874** → VAL **+0.0893 (t +2.00)**. Same magnitude, opposite sign, at all three horizons (6h +0.058, 24h +0.123). We traded the old sign for eight months.
 100: 
 101: **VAL was underpowered by design and I did not compute it beforehand.** se 10.7 bp → 95% CI **[−26.8, +15.2]**. That interval contains +13, +7 and 0. 251 days of one asset could never have confirmed the effect even had it been entirely real.
 102: 
 103: ### Why it could not adapt — and the floor underneath it
 104: 
 105: - We shipped **λ = 1.0 (never forget)** because it scored best on TRAIN. **A synthetic sign-flip test (flip the feature's sign mid-sample, TRAIN only) shows λ=1.0 NEVER crosses zero afterwards.** λ=0.999 takes 641 bars, λ=0.995 422, λ=0.99 31.
 106: - **Any selection criterion run on a stable sample picks infinite memory.** Three scoring rules tried — plain P&L, predictive likelihood, and P&L-weighted-with-a-calibration-gate — all three land on long memory, because forgetting only costs you when nothing changes. This is an identification problem, not a scoring-rule problem.
 107: - **Likelihood-weighted mixtures award on the wrong skill.** Decomposing `log lik = −e²/2S − ½log(2πS)`: the fast filter beats λ=1.0 by +0.1804 nats, of which **96% is the CONFIDENCE term and 4% accuracy** — the filters are a dead heat on direction, and the fast one wins on variance estimation, a skill the directional decision never consumes. It dragged `b = −137` (vs a stable ~19) and a +108 bp forecast through with it. **No filter was miscalibrated** (|resid|/√S 0.69–0.75 vs the 0.798 half-normal target) — my "overconfidence wins" hypothesis was wrong, as was my retraction to "accuracy wins".
 108: - **Detection floor: ~129 non-overlapping observations ≈ 65 days.** From IC ~0.09, a sign shift of ~0.176, and se(IC)≈1/√n. λ=0.99's 31-bar "detection" is below that floor — it is twitching, not detecting. A perfect detector still spends ~25% of a 251-day VAL trading the old sign.
 109: 
 110: ### Breadth: measured and it does not buy the floor down
 111: 

## alpha_log.md lines 113-117

 113: 
 114: ```
 115: 12h RETURNS correlation ....... +0.887
 116: CROWD SIGNAL correlation ...... +0.825      <- BTC's crowd IS ETH's crowd
 117: RESIDUAL correlation .......... +0.882      <- the one that matters

## alpha_log.md lines 355-359

 355: | SOL | 0.5175 | yes | **−19.13** | 0.097 | fail |
 356: 
 357: **Built on the user's recall of C7 — feed BTC's funding to the other coins, keep their own too.** Vindicated by feature importance on ETH: **`btc_funding_z` 0.166 vs ETH's own `funding` 0.052 — BTC's gauge is 3x more useful for trading ETH than ETH's own.** A model handed both, told nothing, independently reproduced C7's 2x2. Also added the cross-wired `xadv = −sign(btc_funding_z)·own_ret_4h/(own_rv·√48)`.
 358: **Volatility dominates on every coin** (`rv_ratio`/`rv_24h` top-2 or top-3 on all three) — the same theme as everywhere else.
 359: *Accidental cross-check:* this run's val window swallowed the old test period, and BTC's net fell **+17.78 → +5.50**. Consistent with cell 9's figure being substantially window-fitted.

## alpha_log.md lines 514-518

 514: ### C0 — coverage gate PASSED, and one leg lost its data
 515: `_pull_binance_metrics.py` (**banked, works on any USDT-perp symbol**) pulls the free `metrics` archive: `sum_open_interest`, `sum_open_interest_value`, `count_long_short_ratio`, `sum_toptrader_long_short_ratio`, `count_toptrader_long_short_ratio`, `sum_taker_long_short_vol_ratio` at **5-min from 2020-09-01**. Funding 8-hourly from 2020-01. **`liquidationSnapshot` is 404 — withdrawn, no free archive**, so the oxygen leg has no direct data; ΔOI substituted (every forced close mechanically reduces OI, but it cannot separate forced from voluntary — a stated limitation, not a claim).
 516: **Unplanned finding:** the archive separates **retail accounts** (median L/S **1.604** — retail is structurally long) from **top-trader positions** (median **1.394**), and they lean **opposite (corr −0.120)**. That is Kang-Rouwenhorst-Tang's decomposition available directly, free, at 5-min — the pooling error that killed #024 is avoidable **by construction** here.
 517: 
 518: ### C1–C1d — fuel alone, four measures, both tails, and TWO of my own measures discarded by screens

## alpha_log.md lines 520-526

 520: - **The vol control earned its keep**: retail crowding on the RAW target reads **1.053, t +7.38** — a clean 5-sigma-looking "crowding predicts big moves" result. Vol-controlled it is **0.997, t −0.56**. All of it was the leverage→vol channel.
 521: - **C1b — the disagreement table.** **98.8% of woodpiles never lit. 80.3% of fires had no woodpile.** And the wait until the next fire is **LONGER** after high fuel (median 73 vs 61 bars). Lift 1.10–1.25 at q99, never reaching the 1.5 bar.
 522: - **ARTIFACT 1 — `z(OI in USD)` is a PRICE SIGNAL, not fuel.** corr **+0.527** with trailing 30d return; **87.6% of its "high fuel" bars followed a price rise** (base rate 54.3%); mean trailing return in the bucket **+15.06%** vs −0.19%. C1/C1b were substantially measuring "price went up recently". Coin-denominated OI is clean (−0.047).
 523: - **C1c — fuel as the SOURCE defines it** ("large positions" — one-sided and money-weighted): funding-rate z, top-trader position lopsidedness, OI in coins, OI/turnover. **Funding — the measure the corpus points at — is BELOW 1.0 on both tails** (0.94 crowded long, 0.73 crowded short @q99). Top-trader lopsidedness *falls* monotonically as the threshold rises (0.91→0.78) — the explicit pre-committed refutation clause.
 524: - **ARTIFACT 2 — `OI/turnover` is a VOLATILITY artifact.** corr **−0.874** with trailing vol; **93% of its high-fuel bars sit in the "very calm" bucket**. On the biased target (|move| ÷ trailing vol) it read **1.48**; on a clean target (raw |move| ranked WITHIN matched trailing-vol bins) it **inverts to 0.78**.
 525: - **METHOD: the vol-normalised target is biased whenever the conditioning variable correlates with trailing vol** (vol mean-reverts, so dividing by an unusually small denominator manufactures large normalised moves). Replaced with **rank-within-matched-vol-bins**. Look-ahead audited: **0 violations across all five bins**, tightest contributor window closes at exactly t+0 (sampling interval = forecast horizon, so windows tile edge-to-edge).
 526: - Three independent measurements now say the same thing: **crowding accumulates during calm, and calm persists.**

## alpha_log.md lines 534-538

 534: | crowded **short** | −15% | +49% | +98% | −35% | +9% | **−28%** |
 535: 
 536: **Alternating, both tails, n 44–122 per era** — the A02 / #039-C4 noise signature named in `part-0`. The rule required it to hold in 2025 **and** 2026; it fails both. **Also: almost all the pooled lift is the LOSS leg (1.38–1.92), not the fuel leg (1.06)** — and "loss" is a 4-hour adverse move, i.e. largely a *faster volatility measure than the 24-hour control*. Volatility clustering wearing a positioning label.
 537: 
 538: ### C4 — timing PASSES, and this is what separates it from #044

## alpha_log.md lines 546-550

 546: 
 547: ### THE SURVIVING LEAD (not a verdict — undeflated, holdout spent)
 548: > **BTCUSD. Binance BTC funding z < −1.5 (crowd crowded short and paying) AND price up >=1 sigma against them over trailing 4h → LONG at next bar, hold 1h, flat.**
 549: > Clean window 2020-09 → 2024-07: **n=469 (120/yr), +9.71 bp, t +2.24, annualised Sharpe 1.13, skew +2.80**, flat overnight so **swap = 0**, edge/cost **52x at today's price / 17x at $20k BTC**. Fits every stated constraint. Positive skew is the payoff shape the ±10% barrier rewards.
 550: > **Fragility flag:** BTC's t slips **2.24 → 1.93** on a two-week shift of the window start. The evidence is thinner than any single number suggests.

## alpha_log.md lines 691-695

 691: 
 692: **Order splitting (idea #1) — the headline — resolved on GENUINE signed flow.** Dukascopy `vb`/`va` are the BID-feed and ASK-feed volumes, **not** aggressor classification: their imbalance has **−0.017** contemporaneous correlation with the same-bar return, and its apparent "long memory" (+0.969 at 1min, +0.874 at 60min) is an artifact of two ~identical series (corr 0.977) with a drifting ratio. Binance aggTrades carries a real aggressor flag (**+0.42 to +0.54** contemporaneous). On it:
 693: - **Flow persistence is REAL** — autocorr +0.128 / +0.069 / +0.044 / +0.022 / +0.009 / +0.007 at 1/5/15/60/240/1440 min, against a **sign-shuffled null of 0.000 at every lag**. Same shape on ETHUSDT.
 694: - **Flow predicts FUTURE FLOW at +0.17 to +0.20** (15-min horizon) — an order of magnitude above any IC in the existing pool.
 695: - **And it predicts PRICE at +0.008, then goes negative** (−0.003 to −0.005 at 15/60/240 min; decile spreads −0.20 to −0.88 bp).
