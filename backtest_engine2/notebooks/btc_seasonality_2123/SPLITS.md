# SPLITS — btc_seasonality_2123 (declared 2026-09-23, before any further measurement)

| split | range | rule |
|---|---|---|
| **TRAIN (exploration)** | Binance BTCUSDT 2017-08-17 -> 2023-06-30 | all EDA cells (C2r, C3, C4, C5, C6). This is the paper's own sample, so it is discovery data for the authors too: evidence here is NOT independent of their hour-picking. |
| **VAL (reserved)** | 2023-07-01 -> 2024-07-31 | NO exploration. Opened once, pre-registered pass condition written first. **Soft-clean only:** the spent Cell-2 row "2023-07 -> 2026-06" (7.28 bp, t 3.20) pooled this window, so a VAL-only number is not blind. |
| **SEALED** | Binance 2024-08-01 -> present; FTMO BTCUSD 2026-05-01 -> present | per `_SEALED_HOLDOUT.md`. Opening is the user's call. The only fully clean test. |
| **FTMO open** | FTMO BTCUSD 2025-08-14 -> 2026-04-30 | cost / rollover / spread check (C7) only. |

Spent, history only: Cell 1 (full span, coverage) and Cell 2 (full span 2017-08 -> 2026-06).
Cell 1 data-integrity check is allowed to read up to 2024-07-31 (no returns measured).
