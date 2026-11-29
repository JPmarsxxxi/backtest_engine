# SEALED HOLDOUT — BTC flow-imbalance arc (#043–#064)

Declared 2026-08-23 at the user's instruction. Recorded here rather than merely stated, because
the previous seal (#044's second half) was spent without anyone deciding to spend it.

## Sealed — DO NOT MEASURE ANYTHING ON THESE

| series | sealed from | sealed to | why this boundary |
|---|---|---|---|
| **Binance BTCUSDT** | **2024-08-01** | present | two most recent years, per the instruction |
| **Binance ETHUSDT** | **2024-08-01** | present | added 2026-08-25 at the user's instruction ("hold out recent years regardless") when ETH was brought in as an independent replication asset for arc #045. Declared BEFORE any ETH measurement was taken. |
| **Binance SOLUSDT** | **2024-08-01** | present | added 2026-08-25, arc #045 validation asset. Declared BEFORE any SOL measurement. |
| **Binance XRPUSDT** | **2024-08-01** | present | added 2026-08-25, arc #045 validation asset. Declared BEFORE any XRP measurement. |
| **FTMO BTCUSD** | **2026-05-01** | present | most recent ~3.5 months; the FTMO feed only spans one year and that year is where the rule was built, so this is the largest clean slice available |

## Open for work

| series | from | to |
|---|---|---|
| Binance BTCUSDT | 2017-08-17 | 2024-07-31 |
| Binance ETHUSDT | 2020-01-01 | 2024-07-31 |
| Binance SOLUSDT | 2020-09-14 | 2024-07-31 |
| Binance XRPUSDT | 2020-09-01 | 2024-07-31 |
| FTMO BTCUSD | 2025-08-14 | 2026-04-30 |

## Rules

1. No measurement, plot, fit, sweep or diagnostic touches the sealed range. Not "just to look".
2. It is opened ONCE, for a pre-registered test with a pass condition written before the run.
3. Opening it is the user's call, not mine.
4. Anything already measured on it is spent and cannot be reused as evidence: that includes
   #044's sealed test (2026-02-17 onward), x060/x063's 2025 and 2026 rows, and x064's full-span
   cross-correlation. Those numbers stand as history, not as out-of-sample evidence.

## What is already spent, for the record

- #044 pre-registered sealed test — 2026-02-17 → 2026-08-18, FTMO-priced
- x060 nine-year engine run — every year including 2025/2026
- x063 bounce-correction comparison — same span
- x064 lead-lag and basis measurements — full FTMO overlap
- The Cell-4 engine runs — 2025-09-13 → 2026-08-18


## 2026-08-25 — arc #045 (flow lens, positioning-fragility on BTC)

**BREACH, recorded.** Every cell of arc #045 (C0-C4, scripts x073-x082) was run on Binance BTCUSDT
over the FULL span 2020-09-01 -> 2026-08-23, including the sealed range. I did not read this file
before pulling the data. Under rule 4 the following are now **spent, and stand as history rather
than out-of-sample evidence**:

- the C1/C1b/C1c/C1d lift and era tables for 2025 and 2026
- the C2 superadditivity era split for 2025 and 2026
- the C4 timing event study and the squeeze return series for 2024-08-01 onward
  (2025: n=63, mean +31.47 bp; 2026: n=30, mean -1.91 bp)

**ETHUSDT was sealed from 2024-08-01 BEFORE any ETH measurement**, at the user's instruction, so the
ETH replication is a genuine held-out design on the 2020-09 -> 2024-07 window only.

**Still unspent and available for a future pre-registered test:** BitMEX XBTUSD funding 2016-05-14
onward (10.3 yrs, different venue, covered by no seal); Binance SOLUSDT and other symbols; and both
sealed ranges above.

## 2026-09-06 — arc #047 (poker lens, BTC crowd positioning): BTC **VAL spent twice**, both pre-registered

Not a seal breach. VAL is a declared split in `notebooks/x099_prob_ev_btc/SPLITS.md`, not part of the
sealed range, and both crossings were authorised by the user with a pass condition written BEFORE the
run. Recorded here so the state of every BTC window is in one place.

| window | status |
|---|---|
| BTC VAL 2023-03-25 -> 2023-11-30 | **SPENT x2** (crossing #1 tuned rule, crossing #2 the book's indifference rule). Same unrelaxed bar both times; both came back net-negative. **Closed** — any further variant needs TEST. |
| BTC TEST 2023-12-06 -> 2024-07-31 | **untouched** |
| Binance BTCUSDT from 2024-08-01 | **untouched** (still sealed) |
| Binance ETHUSDT from 2024-08-01 | **untouched** (still sealed) |

## 2026-09-23 — BTC 21:00->23:00 UTC seasonality EDA (Vojtko & Javorska, SSRN 4581124): **BREACH, recorded**

Notebook `notebooks/btc_seasonality_2123/`. I did not read this file before loading `btc_30m.parquet`
and `binance_hourly.parquet`. The user caught it after Cell 2 ("we need holdout data we never do
exploration on, are you solid on that"). What was touched, on Binance BTCUSDT:

- **Cell 1 (coverage + timestamp check), full span to 2026-06-10.** Coverage only, no returns. Lesser breach.
- **Cell 2 (2h-window return by start hour, best-of-24 bootstrap), full span 2017-08-18 -> 2026-06-09.**
  Includes a row labelled "2023-07 -> 2026-06 (unseen)": 7.28 bp, excess t 3.20, rank 1/24. That row
  and the full-sample row (8.82 bp, t 4.71) are **SPENT** under rule 4 and stand as history only.

Clean and reusable: the paper-period row (to 2023-06: 9.61 bp, t 3.73, rank 1), which is inside the open range.

**Repair.** Cells 1 and 2 are re-run capped at 2024-07-31 (Cell 1r, Cell 2r). The old cells stay in the
notebook, marked spent. No sealed-range data has been loaded since. A VAL slice is reserved
(see `notebooks/btc_seasonality_2123/SPLITS.md`); note it is only SOFT-clean, because the spent
2023-07 -> 2026-06 pooled row contains it.

**ETH was used once, inside its OPEN range, and not as a strategy test.** Cell x100/9 measured the
residual correlation between the BTC and ETH belief residuals over 2021-12 -> 2023-03-19 (BTC capped
at its TRAIN_END, ETH far inside its 2024-08-01 seal). That is a property of the two series — it
produced no P&L, no fit and no parameter choice — and the ETH holdout remains a genuine held-out
design for any future replication.

## 2026-09-25 — arc #049 (BTC-dislocation -> ADA propagation): BTC TEST crossing, PRE-REGISTERED before the run

Authorised by the user ("just go to the cells and edit the date and simply rerun and register").
Notebook `notebooks/x049_btc_propagation/`, cell_29. #049 had NO split of its own: parameters, coin
choice (ADA) and variant were all fixed on the discovery window 2020-01-01 -> 2023-03-19, so this
is the first out-of-sample look. Ledger: ALPHA. Crossing #1 of 1 for #049 on this window.

**Frozen (nothing may change after the result):** ADA-only `AdaPropagationStrategy(hold_hours=48)`;
BTC trigger = hourly (close - rolling-4h VWAP)/close <= its own rolling-90d 1st percentile,
FieldSpec(lag=1); full notional; costs_ada = Commission 3.25bp/side + Spread half 7.555bp + Swap
-30%/yr continuous accrual (round trip ~38.0bp for a 48h hold). Basket variant is NOT run.

**Window:** engine trades 2023-12-06 -> 2024-07-31 23:00 (BTC TEST). Prices loaded from 2023-09-01
ONLY as rolling-threshold warmup (overlaps #047's spent VAL, no P&L or return statistic is computed
there). Nothing at or after 2024-08-01 is loaded.

**Pass condition (written before the run), primary = engine-realized entries/exits at true mids, zero cost:**
- PASS: n_trades >= 10 AND mean gross bp/trade >= 38.0 (edge/cost >= 1).
- REFUTED: n_trades >= 10 AND mean gross bp/trade <= 0.
- INCONCLUSIVE: anything else (0 < gross < 38, or n_trades < 10).
Also reported, NOT pass conditions: t-stat, net return, Sharpe, max drawdown, and a random-entry-timing
null (100 reps, same trade count, same engine and costs, same window; p = share of reps with Sharpe >= real).

**Power caveat, stated in advance:** discovery implies ~35 trades/yr, so ~23 trades here; per-trade sd
~1070bp implies se ~220bp. This window can refute a failing signal but cannot confirm a working one.
A PASS here would NOT rescue the discovery-sample verdicts on the 5-10x cost bar or the -65% drawdown;
it would only say the excess survived out of sample at >= 1x cost.

**AMENDMENT (same day, written BEFORE any output of the cell_29 run was read).** The user directed that
the discovery decisions carry over: exact copies of the discovery single-path cells (10-13, 16, 17, 19),
CPCV cells (20, 24) and generative Monte Carlo cells (26, 27), with only the window edited, in a separate
notebook `notebooks/x049_btc_propagation_TEST/`. So the crossing now covers BOTH variants (basket and
ADA-only), CPCV (n_splits=6, n_test_groups=2, purge 48, embargo 1%) and generative MC (gaussian +
block_bootstrap + permutation, 50 paths, BTC co-generated) exactly as in discovery. Trials on this window: 2 variants.
- Window start moves from 2023-09-01 to 2023-10-21 22:00 so `WARMUP_BARS=1082` is unchanged and the engine
  starts at 2023-12-06 00:00 (rolling-threshold uses the same 45-day min-periods at start as in discovery).
  End stays 2024-07-31 23:00. Nothing >= 2024-08-01 loaded.
- Non-date edits, unavoidable and listed: PIT-audit index `15000 -> 3000` (the panel is shorter);
  `n_jobs=-1 -> 4` in the CPCV/MC cells (memory); plots go to the TEST notebook's own folder.
- PRIMARY = exact-copy ADA-only single-path gross tripwire, pass condition above, unchanged.
  cell_29 (ADA-only, warmup from 2023-09-01, started before this amendment) is a secondary corroboration.
  Both are reported. If they disagree on PASS/REFUTED, the result is INCONCLUSIVE and both are shown.
- The cell_23 random-timing null is NOT copied: by code inspection its entries were drawn on an absolute
  bar index but matched against a per-run relative counter, so some entries never fire and the first
  `warmup` bars were excluded (not yet quantified). cell_29's null draws on the relative index.

**RESULT — BTC TEST 2023-12-06 -> 2024-07-31 is now SPENT for #049 (2026-09-25). Do not rerun or tune.**
- Primary (exact-copy ADA-only, pre-registered): **PASS.** 30 paired trades, mean gross +236bp/trade (t 1.9)
  vs cost 38.04bp = 6.2x. cell_29 agrees (31 trades, +229bp, t 1.94). Net +67.6%, Sharpe 1.80 (95% CI -0.68..4.27),
  max DD -21.4%, 37.9% of bars below -10%. Basket (secondary): +245bp/trade, net +71.9%, Sharpe 2.00, max DD -22.5%.
- Random-timing null (cell_29, relative-index draw, 100 reps, 31 trades/rep): mean Sharpe 0.75 (sd 0.58) vs real 1.79, p=0.02.
- Generative MC (BTC co-generated, 50 paths/generator): real Sharpe is ~+1.2 sd above the block-bootstrap mean for
  both variants and inside its q05-q95 range; not decisive.
- CPCV: the reported Sharpe (0.33/0.29) is single-path Sharpe x sqrt(252/8766) — `MultiPathResult.metrics_per_path()`
  uses the daily default ann_factor=252 on hourly bars. Corrected it matches the single path. No information either way.
- Still true: Sharpe CI crosses zero; MinTRL 7,661 bars > 5,736 available; a -10% FTMO breach occurs in both variants.

