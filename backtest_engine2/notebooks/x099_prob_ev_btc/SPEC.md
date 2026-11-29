# x099 — STRATEGY SPECIFICATION

**Status: TRAIN-only. Nothing has touched VAL, TEST or SEALED.**
Derived over 26 cells and ~1,138 trials from Chen & Ankenman, *The Mathematics of Poker*.

---

## 1. The specification

```
ASSET        BTCUSD (FTMO CFD)
SIGNAL       Binance BTCUSDT count_long_short_ratio
             /futures/data/globalLongShortAccountRatio, period=5m
STAMP        shift +1 bar (+5 min) — the archive dates readings before they exist.
             Venue publishes ~2.7 min after stamp, leaving ~2.3 min of margin.
FEATURE      7-day rolling z-score of that ratio, lagged 1h
CADENCE      decide hourly (15m and 5m tested; no gain)

BELIEF       recursive Bayesian regression of the 12h-forward return on the feature
             theta=(a,b) ~ N(m,P);  P- = P/lambda;  K = P-z/S;  m += K*(r - z'm)
             lambda = 1.0   (no forgetting — the exit does that job)
             fit only on observations whose forward window has closed
             m0=(0,0), P0 diffuse, minimum 200 observations before trading

ENTER        when P(edge > cost) > 0.90        (yhat - c)/sqrt(v) > Phi^-1(0.90)
             side = sign(yhat)   — fade the crowd
HOLD         while P(edge > cost) > 0.50       re-asked EVERY hour
EXIT         when that fails, the belief flips, or 48h elapses
             median hold ~10h; 17% reach the cap
STACKING     one position at a time

COST         $1.00 spread scaled by point-in-time widening
             + 6.50 bp commission
             + 8.22 bp per rollover, TRIPLED on Friday
```

---

## 2. Provenance — every piece is a mapped chapter

| component | chapter | cell |
|---|---|---|
| trade when `\|E[r]\| > cost`; the cutoff is derived, not chosen | Ch11 p.114, Ch12 eq 12.1/12.3 | 14 |
| cost is the rake — prior centred at −cost | Ch3 p.42 | 8, 12 |
| shrink the measured edge before believing it | Ch3 pp.42–44 | 8, 12 |
| carry a belief and update it; never refit from scratch | Ch3 pp.37–41 | 20 |
| act on the whole belief, not its centre | Ch3 + Ch11 | 20 |
| re-decide each street; never pre-commit to later ones | Ch4 pp.52–53, Ex 4.6 | 22 |
| find the opponent's weakness (exploitive step one) | Ch4 pp.660–668 | 9–13 |
| risk of ruin | Ch22 eq 22.4 | 16 |
| ruin integrated over an uncertain edge | Ch23 | 17 |
| tournaments need direct calculation, not the normal formula | Ch22 | 18 |

**Tested and found absent**

| idea | chapter | result |
|---|---|---|
| pot odds / brackets | Ch4 pp.50–51 | **REFUTED** — 0 of 96 reach the required hit rate; short by ~12pp |
| implied odds | Ch4 pp.53–54 | **PRESENT BUT UNPROFITABLE** — winners do continue, swap rent eats it |

---

## 3. Measured performance

```
shrunk edge    +13.12 bp/trade    n = 870    t = 3.21
wide null      +7.32 bp when the pipeline must pick its own feature
p-value        0.032 on both nulls (0 of 30 each)
```

**The honest expectation is +7 to +13 bp, closer to +7.**
The gap is our feature and horizon judgment, which no null can validate.

Null calibration: a 24-setting search on rotated (signal-free) data returns a best
shrunk edge of **−0.61 bp**. The Bayesian prior absorbs the multiple-testing penalty
on its own — measured in cell 25, not assumed.

---

## 4. What is NOT settled

| open item | status |
|---|---|
| **position size** | cell 18's `f = 1.25` was fitted to the OLD rule (n=1,419, fixed 12h). This rule trades 870 times with variable holds. **Must be redone.** |
| **risk of ruin, funded phase** | cell 17: ~15% ruin at best. Ch22's withdrawal warning — skim profits and ruin → 100% — applies to FTMO's payout model directly. We have a route in, none for staying. |
| **2022** | negative (−1.3 to −7.9 depending on setting). Returns concentrate in 2020 and 2023. |
| **slippage** | unmodelled; the log lists it as never established |
| **live feed cold-start** | the API serves only ~30 days; a live system must seed from archive and accumulate |
| **venue** | signal is Binance, execution is an FTMO CFD. #044/#064: the two track within ~2 bp *on the corrected clock* — use `ftmo_btcusd_1m_clockfixed.parquet`, never a tz name |
| **VAL / TEST / SEALED** | untouched |

---

## 5. The one question TRAIN cannot answer

Whether the true edge is nearer **+7** (a mechanical pipeline's answer) or **+13**
(ours, after judgment). Every remaining TRAIN-side test moves this less than the
last one did. Only the holdout resolves it.
