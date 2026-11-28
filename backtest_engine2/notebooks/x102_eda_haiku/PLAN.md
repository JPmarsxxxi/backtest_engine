# PLAN — x102 EDA Roadmap

## Claim under test

**Claim 2:** Retail net position predicts ETH return direction.

**Form:** Extreme retail positioning (state) at ≥2σ predicts 1h forward return sign because retail sentiment/herd behavior at extremes precedes reversal.

**Current prior:** 52% (base 50% + orthogonality + weak #024 decorrelation evidence; 25% anchor trust).

---

## Sub-claims decomposition (14c floor + specifics)

| # | Sub-claim | Test name | Data | Status |
|---|---|---|---|---|
| **2.1** | Existence | Signal IC on 1h return | Explore slice, retail position vs next-hour return sign | — |
| **2.2** | Assumption | Position state not lagged price | Check causality: position Granger-caused by prices? | — |
| **2.3** | Impostor | Not funding-rate or OI proxy | Partial correlation: position IC net of funding+OI | — |
| **2.4** | Mechanism side-bets | Position state persists within 1h | Check lag-correlation within horizon; ensure position valid for full entry-to-exit | — |
| **2.5** | Attribution | Edge > round-trip cost (cost sanity) | Measure signal frequency + bid-ask spread on ETH | — |
| **2.6** | Effect shape | Holds across eras (decay-first) | Split explore 50/50 by time; compare IC era-by-era | — |
| **2.7** | Mechanism | Liquidity adequate for entry | Check OI + vol on extreme position bars | — |
| **2.8** | Replication | Compare with top-trader (Claim 1) | After Claim 2 passes, test Claim 1 on same horizon | — |

---

## Cell plan (Step 1b)

| Cell | Sub-claim(s) | Input | Output | Go-no-go gate |
|---|---|---|---|---|
| **cell_01** | 2.1: Existence | Explore slice metrics + returns | IC, t-stat, rank | IC > 0.02 or t > 1.5 |
| **cell_02** | 2.2, 2.3: Causality + impostor | Position, price, funding+OI 5-min | Granger p, partial corr | Granger p > 0.05 (no lag), partial corr > 0.5 |
| **cell_03** | 2.4: Mechanism side-bets | Position lag-correlation within 1h | Lag-corr at 5, 10, 15, 20 min | Corr > 0.6 at entry lag |
| **cell_04** | 2.5: Cost sanity | Signal bins, bid-ask spreads | Cost per round-trip vs edge | Cost < 50% of edge |
| **cell_05** | 2.6: Decay-first gate | Era-split IC (explore 50/50) | IC per era + p-value trend | No alternating flips (A02/C4 noise) |
| **cell_06** | Verdict | Summary + replication plan | PASS / REFUTED / NARROWED | — |

---

## Data on hand

| File | Coverage | Rows | Use |
|---|---|---|---|
| `ethusdt_metrics_5m.parquet` | 2021-12-01 to 2023-03-19 | 136k | Position state, OI, volume |
| Price (OHLCV) | Embedded in metrics (`o/h/l/c/v` cols) | 136k | Forward returns, spread proxy |
| Funding rate | NOT BANKED | — | Sourcing decision for 1.3 |

---

## Decision points

**If cell_01 (existence) fails (IC < 0.02, t < 1.5):**
→ Sub-claim 2.1 REFUTED. Record number; move to Claim 1 (top-trader positioning).

**If cell_05 (decay-first) shows alternating era split (noise pattern):**
→ Sub-claim 2.6 REFUTED. Corner dies per Step 0 gate; move to Claim 1.

**If cell_01 passes but cell_04 (cost) fails (cost > 50% edge):**
→ Sub-claim 2.5 REFUTED. Record; continue to cell_06 verdict and move to Claim 1.

**If all cells pass through cell_05:**
→ Claim 2 SURVIVES. Open confirm slice; re-run cell_01 on confirm. Then test Claim 1 (higher-coverage version of positioning mechanism).

---

## Budget

- Steps: Step 1b (cells 01–05); if survives, confirm check; if confirm survives, move to Claim 2.
- Data loads: 1 (metrics only for cells 01–05; funding optional for 1.3).
- Cells: ~5 for Claim 1; ~3 for Claim 2 if needed.
- Wall-clock: shallow tests only (IC, correlations, cost lookup); no backtest engine.
