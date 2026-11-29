# x102 — Explore/Confirm Split

**Declared before any forward return measurement. Based on coverage counts, not file row counts.**

## Data coverage (TRAIN, usable-column basis for Claim 2)

| Source | Full span | TRAIN availability | File rows | Usable rows (retail position) |
|---|---|---|---|---|
| `ethusdt_metrics_5m.parquet` | 2021-12-01 to 2026-08-24 | 2021-12-01 to 2023-03-19 | 136,505 | 130,756 (95.79%) |

## Split declaration

TRAIN available data for Claim 2 (retail positioning): 2021-12-01 to 2023-03-19 (130,756 usable rows).

**Split by time, declared from usable-row coverage:**

| Slice | Date range | File rows | Usable rows | Usable % | Purpose |
|---|---|---|---|---|---|
| **EXPLORE** | 2021-12-01 to 2022-09-10 | 81,497 | 75,748 | 92.95% | Hypothesis formation, cell development |
| **CONFIRM** | 2022-09-10 to 2023-03-19 | 55,008 | 55,008 | 100.0% | Pre-registered validation (opened at first confirm-slice sub-claim) |

**Caveats:**
- Claim 1 (top-trader positioning) has only 32.51% coverage in TRAIN (44,371 usable rows). If Claim 2 succeeds, Claim 1 will be tested on sparse data; split at 2022-09-10 gives ~14,200 and ~30,200 usable rows respectively.
- Split date (2022-09-10) chosen from time order, never revised after forward returns are touched.
- Same split applies to all claims; if funding data is sourced (Claim 3), same split applies.
