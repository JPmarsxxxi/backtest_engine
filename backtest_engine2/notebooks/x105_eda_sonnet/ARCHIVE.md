# ARCHIVE — overflow moved from PLAN.md to fit its 120-line cap

Nothing here is deleted content — only moved out of PLAN.md because it duplicates detail already in
`step_0_report.md` / `HYGIENE.jsonl`. This file is appended to, never re-read by the runner.

---

## Moved at cell_03 (PLAN.md was 127 lines, cap is 120)

### Universe — verified through `eda_guard`, cell_00

| instrument | file | rows in TRAIN | file span | TRAIN realised span |
|---|---|---|---|---|
| BTCUSDT perpetual | `data/btcusdt_metrics_5m.parquet` | 267,339 | 2020-09-01 → 2026-08-23 | 2020-09-01 → 2023-03-19 |
| ETHUSDT perpetual | `data/ethusdt_metrics_5m.parquet` | 136,505 | 2021-12-01 → 2026-08-24 | 2021-12-01 → 2023-03-19 |

### Coverage of the 4 long/short-ratio columns, TRAIN only, overall %

| column | what it measures | BTC | ETH |
|---|---|---|---|
| `count_long_short_ratio` | retail accounts, headcount-weighted | 97.85 | 95.79 |
| `count_toptrader_long_short_ratio` | top-trader accounts, headcount-weighted | 65.53 | 32.51 |
| `sum_toptrader_long_short_ratio` | top-trader **positions**, size-weighted | 65.53 | 32.51 |
| `sum_taker_long_short_vol_ratio` | taker buy/sell executed volume | 86.06 | 72.71 |

### The gap, dated (both instruments, identical months — a collector/archive gap, not instrument-specific)

| period | count_long_short | top-trader (both cols) | taker vol ratio |
|---|---|---|---|
| pre-2022 (BTC only: 2020-09→2021-11) | ~100% | ~100% | ~100% |
| 2022-01 | 40% | 3% | 3% |
| 2022-02→2022-04 | ~100% | 0% | 0% |
| 2022-05→2022-11 (partial recovery Jun, Dec) | ~100% | 0–79% | ~100% (recovers 2022-05) |
| 2023-01→2023-03 | ~100% | ~100% | ~100% |

Candidates with no local file at all: SOLUSDT, XRPUSDT, BNBUSDT, DOGEUSDT, ADAUSDT — **not in
universe**, not opened as data (only checked for file existence).
