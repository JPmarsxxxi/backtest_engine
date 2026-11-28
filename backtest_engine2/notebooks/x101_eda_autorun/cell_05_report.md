### Step 1b — cell 05: data-provenance probe (not a sub-claim)

**What this step will do:**
- Read `_pull_binance_metrics.py`, the banked puller for this exact archive, and establish how it maps columns before concluding anything about the data.
- Write `cell_05_rule.md` FIRST, pre-committing four branches — source defect / puller defect / source-but-narrower / inconclusive — with numeric triggers, before a single byte is fetched.
- Fetch, directly from `https://data.binance.vision/data/futures/um/daily/metrics/BTCUSDT/`, a rule-selected pair of days inside the 2022 blackout, two fixed control days outside it, and a 27-day monthly census grid (15th of each month 2021-01 .. 2023-03) — all inside TRAIN.
- Compare raw source against `data/btcusdt_metrics_5m.parquet` stamp by stamp: non-null share at source (s), in our file (p), row retention (m), and the puller-loss counter x = stamps where the source HAS a top-trader value and our file does not.
- Run the banked puller end-to-end on the same days, so the audit covers its whole pipeline and not only its reader.
- Log the fetch in `ACCESS_LOG.md` (source URL, range requested, range realised, rows) and the attempt in `ATTEMPTS.md`.

**Inputs it needs:** `cell_05_rule.md` (written first); `_pull_binance_metrics.py`; `data/btcusdt_metrics_5m.parquet` (TRAIN slice); Binance's public daily `metrics` archive; cell_04's finding that 7,675 of 7,687 blackout hours have a row present with the field empty.

**What it will produce:** a verdict on which side of the pipe the hole is on, with the raw archive bytes as evidence; a per-day census table; the realised month-by-month extent of the blackout; and a statement of which completed cells, if any, must be re-run.

---

## Verdict

**SOURCE DEFECT — branch (C), "narrower than believed". The blackout is Binance's, not ours. Nothing in this run needs re-running. But the tracker's "~all of 2022" overstates the extent, and that part of the premise is corrected below.**

The archive ships the field as a literal empty string. Verbatim, first data rows of `BTCUSDT-metrics-2022-04-01.zip` as downloaded:

```
create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio
2022-04-01 00:00:00,BTCUSDT,75200.08800000,3421831298.88895900,"","",1.5400700600514727,""
2022-04-01 00:05:00,BTCUSDT,75420.23700000,3435075030.35460000,"","",1.544943218341547,""
2022-04-01 00:10:00,BTCUSDT,75394.64600000,3437068503.45420000,"","",1.5568318251052773,""
```

and the control day, same reader, same code path, five minutes of 2021:

```
2021-06-15 00:00:00,BTCUSDT,49644.99300000,2010191510.02381565,1.11052857,1.10407463,1.09207503,0.71963298
2021-06-15 00:05:00,BTCUSDT,49700.76100000,2002442914.25912092,1.09972220,1.10407868,1.07789241,0.90767944
```

The row is there, the stamp is there, open interest is there, the **retail** `count_long_short_ratio` is there — and the two top-trader fields and the taker field are `""` at source. That is the whole answer: cell_04's "row present, column empty" pattern is exactly what the archive itself contains.

## The pre-committed rule, evaluated

Decided on `sum_toptrader_long_short_ratio`, named in the rule file before the look so the verdict could not drift to whichever column read best.

| branch | condition | realised | met |
|---|---|---|---|
| **(A) source defect** | s ≤ 5% on both selected blackout days; s ≥ 95% on both controls; x ≤ 1% of rows | 2022-04-01 **0.00%**, 2022-04-02 **0.00%**; 2021-06-15 **100.00%**, 2023-01-15 **100.00%**; x = **0.00%**, **0.00%** | **TRUE** |
| **(B) puller defect** | any probe day with s ≥ 50% AND p ≤ 5% | **no such day exists** (0 of 29) | false |
| **(C) narrower than believed** | (A)'s first two conditions AND a 2022 day with s ≥ 95% and p ≥ 95% | **2022-06-15** and **2022-12-15**, both 100% at source and 100% in our file | **TRUE** |
| **(D) inconclusive** | control empty / undownloadable day / s in (5%, 50%) | controls 100%, 29/29 downloaded, no s in the dead band | false |

Branch (B) is the one that would have cost the run several re-runs, and it is not close: **x = 0 across all 9,785 fetched rows**. There is not one stamp, on any of 29 probe days, where Binance has a top-trader value and `btcusdt_metrics_5m.parquet` does not.

## Evidence that the puller is exonerated, not merely un-accused

| check | result |
|---|---|
| distinct raw header lines across 29 days | **1** — `create_time,symbol,sum_open_interest,sum_open_interest_value,count_toptrader_long_short_ratio,sum_toptrader_long_short_ratio,count_long_short_ratio,sum_taker_long_short_vol_ratio`. 8 columns, same order every day, order identical to the parquet. **A column-mapping bug has nothing to map wrongly.** |
| how the puller reads | `_csv()` = `pd.read_csv(zip member)` with **default kwargs** — no `header=`, no `names=`, no `dtype=`. Columns come from the file's own header; positional mis-assignment is structurally impossible. (Contrast its `pull_klines_5m`, which *does* pass `header=None, names=cols` — that one *could* mis-map, and is not the file in question.) |
| puller pipeline run end-to-end on the same days | `pull_metrics` on 2022-04-01 → 288 rows, 0 missing days, **0.00%** non-null; 2022-04-02 → 288 rows, **0.00%**; 2021-06-15 → 288 rows, **100.00%**. Identical to raw text and to the banked parquet on all three. |
| row retention m | **100%** on every probe day — the inner merge with klines drops nothing |
| value agreement where both sides carry a number | **100.0000%** of stamps identical |
| form of the empty cells | **100%** blank string, **0%** literal zero — so "non-positive" in earlier cells was NaN-from-blank, never a real 0.0 being misread |

## What the census actually shows, day by day

Source non-null share (s) / our file (p), `sum_toptrader_long_short_ratio`, 29 probe days:

- **2021-01-15 → 2021-12-15** (12 days): s = p = **100%** everywhere.
- **2022-01-15, 02-15, 03-15, 04-01, 04-02, 04-15, 05-15, 07-15, 08-15, 09-15, 10-15, 11-15** (12 days): s = p = **0%**.
- **2022-06-15** and **2022-12-15**: s = p = **100%**.
- **2023-01-15, 02-15, 03-15**: s = p = **100%**.

Column-specific, not file-wide: retail `count_long_short_ratio` is ≥ 95% on 28 of 29 days (the exception is 2022-01-15, where **all four** ratios are blank for the whole day, and 2022-03-15 at 98.26%). `sum_taker_long_short_vol_ratio` is blank on **2022-01 .. 2022-04 only** and back to 100% from 2022-05-15 — which matches the tracker's "Jan–May 2022" to within the resolution of a monthly grid.

## The part of the premise that was wrong — stated plainly, not softened

The tracker records, as a verified data trap:

> "Binance's public archive ships `sum_toptrader_long_short_ratio` / `count_toptrader_long_short_ratio` **BLANK for ~all of 2022** … every file has its full 288 rows; the columns inside are empty … 2021-06-15, 2022-06-15, 2023-06-15 all full."

Two corrections, both from this probe's numbers:

1. **"~all of 2022" is too strong.** Realised extent from our file — now *validated* as a byte-faithful mirror of the source on 29 days:

   | month | non-null | days fully blank | days fully present |
   |---|---|---|---|
   | 2021-12 | 95.52% | 1/31 | 29/31 |
   | 2022-01 | 3.23% | 30/31 | 1/31 |
   | 2022-02 | 0.00% | 28/28 | 0/28 |
   | 2022-03 | 0.00% | 31/31 | 0/31 |
   | 2022-04 | 0.00% | 30/30 | 0/30 |
   | 2022-05 | 14.03% | 25/31 | 4/31 |
   | **2022-06** | **79.04%** | 5/30 | 23/30 |
   | 2022-07 | 0.00% | 31/31 | 0/31 |
   | 2022-08 | 0.00% | 31/31 | 0/31 |
   | 2022-09 | 0.23% | 29/30 | 0/30 |
   | 2022-10 | 0.00% | 31/31 | 0/31 |
   | 2022-11 | 0.00% | 30/30 | 0/30 |
   | **2022-12** | **55.97%** | 13/31 | 17/31 |
   | 2023-01 | 100.00% | 0/31 | 31/31 |

   **2022 as a whole is 12.73% non-null**, not ~0%. The tracker's own feature-set table says "2022 kept 12.7%" for the full-feature set, so its *numbers* were right all along — only the prose generalised. The blackout is two long holes (Feb–May and Jul–Nov) around a substantially intact June, plus half of December.

2. **"Every file has its full 288 rows" is false in the other direction.** Rows per fetched day run **287 to 576**. Five early-2021 days (2021-01-15, 02-15, 03-15, 04-15, 05-15) ship **every 5-min stamp twice** — 576 rows for 288 distinct stamps. `pull_metrics`' `drop_duplicates('t')` absorbs it and our parquet holds a clean 288, so it costs us nothing today. **Candidate for a future hunt, recorded not chased:** any future reader of this archive that skips the dedupe will silently double-count early 2021.

## Consequences for the run — what changes and what does not

- **C19 stands as run.** Its refutation rested on the blackout existing and being 2022-shaped; both hold. The usable sample is still conditioned on market state.
- **C1's coverage numbers stand.** 14,633 usable hours is what the source permits; there is no recoverable data sitting unread on disk. TRAIN-wide the parquet is 65.53% non-null on top-trader, 97.85% on retail — and those are the archive's own numbers.
- **C6's era test is not rescued, but it is slightly less two-point than assumed.** Whatever 2022 contributes (12.73% of its 5-min rows, concentrated in June and December) is *already inside* C1's 14,633 hours. Nothing is added by this probe — but an era split should treat 2022 as a thin, **calendar-clustered** stratum (June + December) rather than as absent, and must not assume those two months are representative of the 2022 bear.
- **No cell is re-run.** C1b, C19 and C9 are untouched by this invocation, as instructed.

## Honest limits of this probe

- The monthly grid is **one day per month**; it cannot resolve within-month structure at source. The full-resolution monthly table above comes from our own file, which is proven to mirror the source on **29 days**, not on all 931. The inference "our file's monthly shape = the source's monthly shape" is an extrapolation from a 29-day perfect match — strong, but not a per-day proof for every day of 2022.
- Only BTCUSDT was probed. ETH's `ethusdt_metrics_5m.parquet` (which cell_01 found starts 2021-12-01) was **not** checked against source; whether it has the same or a different hole is open.
- Nothing here says the blank period is *unrecoverable* — only that this archive does not carry it. A different Binance endpoint or a vendor may; not pursued in this invocation.

## Scope, cost and hygiene of the fetch

- **Sized before pulling:** ≤ 31 daily zips, ~0.3 MB. **Realised: 29 files, 330,650 bytes (0.331 MB), ~4.5 s**, plus ~34 KB for the three puller-pipeline days. Pre-committed caps were 50 MB / 300 s; the instruction's stop-and-report limit is ~2 GB / ~20 min. Nothing written to `data/`; raw CSVs held in memory.
- **Official source only** — Binance's own public archive, free, no key, no credential, no private endpoint, no paywall.
- **TRAIN only.** Latest day touched anywhere: **2023-03-15**. Nothing on or after 2023-03-20 was requested, downloaded, parsed or counted.
- **Instrument and venue, stated on arrival:** Binance **USD-M futures, BTCUSDT perpetual** — a *different instrument* from `data/binance_btcusdt_1m/`, which cell_04 showed is one continuous **spot** series across TRAIN. `create_time` is the 5-min snapshot stamp (UTC); OI columns are levels; `count_long_short_ratio` is accounts long/short over all accounts; the top-trader pair is accounts / position value among top traders by margin balance; `sum_taker_long_short_vol_ratio` is taker buy/sell volume over the interval **ending** at the stamp. All snapshot or backward-looking, knowable at `create_time`. **None is a price** — no trade-print/bid/ask/mid question arises, and no return is computed anywhere in this cell.
- **Logged:** `ACCESS_LOG.md` (requested range, realised range, rows, bytes, URL) and `ATTEMPTS.md` (#10 the probe, #10b the three re-runs). `DATA_ADDED.md` carries the proposed `DATA_LOCATIONS.md` amendment — the per-column coverage trap and the early-2021 duplicate-stamp quirk — for the human to apply; `DATA_LOCATIONS.md` itself was not edited.

## Files

- Rule (written before the cell existed, never edited after): `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_05_rule.md`
- Cell: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_05.py`
- Per-day census: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_05_source_probe.csv`
- Plot: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\plots\cell_05_provenance_2022_toptrader_blackout.png`
- Proposed data-locations entry: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\DATA_ADDED.md`

**Expectation check:** I had no prior and pre-committed both directions. The result came back on the side that costs nothing to fix — the archive is the thing that is empty — and the probe still moved the run, by narrowing a premise that had been stated too broadly and by catching a duplicate-row quirk nobody had looked for.

**HALTING after cell 05**, as instructed. C1b and C19 are not re-run; C9 is not started.
