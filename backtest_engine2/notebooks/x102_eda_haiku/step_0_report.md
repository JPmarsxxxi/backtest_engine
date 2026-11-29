# Step 0 — TAP Corner Selection

## The Triple-Axis Plan

| Axis | Selection | Status |
|---|---|---|
| **Idea / dataset** | Crowd-positioning data on crypto perpetual futures — Binance 5-min metrics (top-trader net positions, retail net positions, 2020-09-01 onward) | **FROZEN** |
| **Performance parameter** | Directional predictability of forward return (1h–12h horizon) | **FROZEN** |
| **Region / universe** | Ethereum (ETH-USDT perpetual, Binance) | **CHOSEN** |

## Freeze Rationale

**Idea/dataset frozen because:**
- Official source (Binance `fapi/v1/fundingRate`, metrics endpoint) — no scraping, no credentials
- Hypothesis tightly scoped: positioning *state* predicts direction, not magnitude or timing
- Same data source applies across all coins; varying coins preserves methodology

**Region to ETH chosen because:**
- **#045 tested BTC only** (tracker lines 388, 457, 566). Directional prediction on ETH's own metrics has not been measured
- Data exists: `ethusdt_metrics_5m.parquet` banked (line 569), 2021-12 onward
- Cross-asset finding (line 266): BTC's funding 3× more useful than ETH's own — ETH's own series is weaker but untested standalone
- ETH is FTMO tradable, second-largest non-stablecoin, directional range sufficient
- Fills gap: #045 refuted positioning+loss interaction at BTC; whether it holds for ETH is unknown

## Batch Tracker Evidence

| Claim | Tracker Citation | Verdict |
|---|---|---|
| #045 positioning+loss (fire triangle) refuted | Lines 388, 437-438, 442 | **REFUTED** — funding z <1.0 both tails; loss leg often dominated; alternating 2025–26 |
| BTC funding squeeze signal survived | Lines 388, 457 | **SURVIVED** — "every horizon tested" — but DSR failed (p not < 0.05 post-swap) |
| ETH metrics exist but untested for direction | Line 569 | **CONFIRMED** — `ethusdt_metrics_5m.parquet` + funding data banked |
| Retail ↔ top-trader orthogonality reusable | Line 425 | **CONFIRMED** — "corr −0.120" allows decomposition without pooling error that killed #024 |
| OI-in-coins vs OI-in-USD hygiene | Line 431 | **NOTED** — ETH will use coin-denominated OI (corr −0.047 clean vs +0.527 dirty) |

## First Gate (Step 1 entrypoint)

If ETH's positioning signal shows **alternating era-split decay** (2017–2023 windows) matching #045's A02/C4 noise signature (line 442), corner dies. If it holds **monotone-decay or flat**, corner survives Step 1b entry.

## Data Hygiene (from actual data via eda_guard)

**Instrument & venue:**
- ETHUSDT perpetual (Binance USD-M futures), same instrument as tracker #045 BTC tests
- File `ethusdt_metrics_5m.parquet`: full span 2021-12-01 to 2026-08-24; TRAIN slice 2021-12-01 to 2023-03-19 (136,505 rows)

**Price columns:**
- Columns `o`, `h`, `l`, `c` are trade_print (mark price at Binance, executable at order entry)
- No separate bid/ask columns in metrics file; mark price is the relevant price for perpetual entry
- Forward returns will use close price (mark); no bid/ask bleed possible
- Spread cost not embedded in price; will come from separate liquidity analysis

**Position columns:**
- `count_long_short_ratio`: ratio of long-count to short-count accounts (98.84% non-null in file; 95.79% in TRAIN)
- `count_toptrader_long_short_ratio`: top-trader variant, far sparser (81.47% non-null in file; 32.51% in TRAIN)
- Both are ratios, not absolute positions; extremes at ≥2σ define signal entry

**Hard constraint:** TRAIN only: 2017-08-18 → 2023-03-19. Data starts at 2021-12-01; no conflict.
