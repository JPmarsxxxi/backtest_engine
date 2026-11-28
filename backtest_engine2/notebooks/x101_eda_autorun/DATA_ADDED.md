# DATA_ADDED — proposed `DATA_LOCATIONS.md` entries from the x101 run

Written by the runner; **the human applies these**. `DATA_LOCATIONS.md` is outside the runner's write
scope and was not edited.

---

## 1. No new dataset was banked by cell_05

The provenance probe fetched 29 daily `metrics` zips (0.331 MB) from Binance's public archive and held
them **in memory only**. Nothing was written to `backtest_engine2/data/`. The only artefact is the
per-day census table `notebooks/x101_eda_autorun/cell_05_source_probe.csv` (29 rows), which is
evidence, not a dataset.

## 2. Proposed AMENDMENT to the existing `btcusdt_metrics_5m.parquet` / `_pull_binance_metrics.py` entry

> **`data/btcusdt_metrics_5m.parquet`** — Binance **USD-M (`um`) FUTURES, BTCUSDT PERPETUAL**, 5-min
> `metrics` archive merged (inner, on `t`) with the futures 5-min klines. Built by
> `_pull_binance_metrics.py`. Columns: `create_time` (5-min snapshot stamp, UTC), `symbol`,
> `sum_open_interest` (OI, base units), `sum_open_interest_value` (OI, USDT),
> `count_long_short_ratio` (accounts long / short, **all** accounts),
> `count_toptrader_long_short_ratio` (accounts long / short among **top traders** by margin balance),
> `sum_toptrader_long_short_ratio` (**position value** long / short among top traders),
> `sum_taker_long_short_vol_ratio` (taker buy vol / taker sell vol **over the interval ending at the
> stamp**), plus `o,h,l,c,v,n,tbv` from the klines (**trade prints**, not quotes). All snapshot or
> backward-looking; knowable at `create_time`.
>
> **This is the PERPETUAL FUTURES venue. `data/binance_btcusdt_1m/` is SPOT** (x101 cell_04). Do not
> treat them as the same instrument.
>
> **PER-COLUMN COVERAGE TRAP — verified at source, x101 cell_05 (2026-09-11).** Binance's archive
> itself ships the top-trader columns as literal `""` for most of 2022. Raw line from
> `BTCUSDT-metrics-2022-04-01.zip`:
> `2022-04-01 00:00:00,BTCUSDT,75200.08800000,3421831298.88895900,"","",1.5400700600514727,""`
> — the row is present and `count_long_short_ratio` is populated; only the top-trader (and, Jan–Apr
> 2022, taker) fields are blank. **This is Binance's defect, not the puller's**: across 29 probe days
> spanning 2021-01-15 .. 2023-03-15, our file matched the source on **29/29** days, with **0** stamps
> where the source carried a value we lack, and identical values on 100.0000% of stamps where both
> carry one.
>
> **Realised extent (our file = validated mirror of the source), `sum_toptrader_long_short_ratio`:**
> 2022 as a whole **12.73%** non-null — 2022-01 3.23%, 2022-02/03/04 **0.00%**, 2022-05 14.03%,
> **2022-06 79.04%**, 2022-07/08 0.00%, 2022-09 0.23%, 2022-10/11 0.00%, **2022-12 55.97%**,
> 2023-01 100%. So "blank for ~all of 2022" is the right order of magnitude but **June and December
> 2022 are largely present** and must not be discarded by a blanket year filter.
> `sum_taker_long_short_vol_ratio` is blank **2022-01 .. 2022-04 only**; `count_long_short_ratio`
> (retail) survives throughout except 2022-01-15 (whole day blank on all four ratios).
>
> **Second source quirk, same probe:** the daily files for **early 2021** ship every 5-min stamp
> **twice** (2021-01-15: 576 rows for 288 distinct stamps; same on 2021-02/03/04/05-15).
> `pull_metrics`' `drop_duplicates('t')` absorbs this, so the banked parquet is clean — **but any
> reader that skips the dedupe will double-count early 2021.**
>
> **Standing rule this confirms:** a complete FILE is not complete DATA. Census coverage **per
> column**, never per row.

---

## 3. NEW DATASET banked by cell_06 — the PERPETUAL's own price history

> **`data/binance_btcusdtperp_1m.parquet`** and **`data/binance_btcusdtperp_5m.parquet`** — Binance
> **USD-M (`um`) FUTURES, BTCUSDT PERPETUAL** klines, 1-minute and 5-minute.
> Built by **`_pull_binance_perp_klines.py`** (new; reuses `_pull_binance_metrics`'s `B` / `_get` /
> `_csv` rather than re-implementing them).
> Source: `https://data.binance.vision/data/futures/um/{monthly,daily}/klines/BTCUSDT/{1m,5m}/`.
> Public, free, no key.
>
> **Coverage: 2020-01-01 00:00 → 2023-03-19 23:59 UTC**, 1,690,560 (1m) / 338,112 (5m) bars =
> 1,174 days x 1,440 / x 288 **exactly — zero missing bars**, asserted in-cell.
> Deliberately stops at the TRAIN bound (x099 `SPLITS.md` rule 1); extend with the same puller when
> a later split is opened. The `um` **monthly** archive does **not** go back to the perp's
> 2019-09-08 listing — 2019-09 .. 2019-12 return 404 on both intervals, so 2020-01 is the earliest
> monthly start (the daily archive may cover the gap; not pulled).
>
> Columns: `open_time, open, high, low, close, volume, close_time, quote_volume, count,
> taker_buy_base, taker_buy_quote` plus `t` (= open_time, UTC) and `t_close` (= close_time, UTC).
> Binance's documented unused `ignore` field is dropped — it is the only column that stays `object`
> when header-bearing and header-less monthly files are concatenated, and it breaks the parquet write.
> **`open/high/low/close` are TRADE PRINTS** — executed trades, not quotes and not a mid. A bar is
> knowable at `close_time`.
>
> **Why it exists:** `data/binance_btcusdt_1m/` is Binance **SPOT** (x101 cell_04), while
> `data/btcusdt_metrics_5m.parquet` and `data/btcusdt_funding_8h.parquet` are the **PERPETUAL**
> (x101 cell_05). Any work that puts positioning or funding next to a price needs the price from the
> same instrument. Note `btcusdt_metrics_5m.parquet` already carried perp 5m `o,h,l,c` inside its
> inner merge — but only on stamps where the metrics archive has a row, and only from 2020-09.
>
> **Kline column mapping — VERIFIED, x101 cell_06 (2026-09-11).** `pull_klines_5m` reads klines with
> `header=None, names=[...]`, i.e. a positional mapping that could silently mis-assign a column. It
> does not. The archive files ship their **own header line**
> `open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore`
> — 12 fields in Binance's documented order, positionally identical to the assumed `names[]`. Checked
> four ways: header vs documented schema; per-bar OHLC invariants (1.000000 on 2.03M bars); stamp
> geometry (modal gaps 60,000 / 300,000 ms, `close_time − open_time` = interval − 1 ms); and a
> re-aggregation cross-check — freshly pulled 1m rolled up to 5m reproduces the `o,h,l,c` already
> inside `btcusdt_metrics_5m.parquet` on **100.0000% of 267,339 shared stamps**.
>
> **INSTRUMENT TRAP — spot and perp agree on RETURNS but not on the BOOK.** Over C1's 14,604
> licensed hours: hourly log returns Pearson **0.99916** / Spearman 0.99879, sign disagrees on
> **1.29%** of hours, realised-vol ratio **1.0094**, basis (perp/spot − 1) median **+0.77 bp**,
> |basis| median **4.80 bp**, p99 **21.55 bp**, flat across every year. So a *return* statistic
> computed on the wrong one of the two transfers. **A cost or microstructure statistic does not.**
>
> **TICK-SIZE TRAP — the perp's price grid CHANGES inside TRAIN.** Perp closes sit on the **0.01
> USDT** grid up to 2022-02-15 and on the **0.1 USDT** grid from **2022-02-16** onward (2023:
> 100.00% of closes on the 0.1 grid; 2022 as a whole 89.63%). Spot stays on **0.01** throughout
> (10.7–14.4% of its closes happen to land on the 0.1 grid, i.e. chance). **Any one-tick spread
> floor, tick-size plausibility check or bounce estimate must use the instrument's own tick AND
> respect the 2022-02-16 change** — a constant-tick assumption is wrong on the perp by 10x over the
> back fifth of TRAIN.
>
> Minute completeness differs too: over 2020-01-01 .. 2023-03-19 the perp has **every one** of
> 1,690,560 minutes; spot has 1,688,212 (2,348 real venue gaps).

## 4. NEW PULLER banked by cell_06

> **`_pull_binance_perp_klines.py`** — Binance USD-M futures klines at any interval with a **hard end
> bound**: whole monthly files up to the last fully-included month, then **daily** files for the
> partial tail month, so no row past the bound is ever downloaded or parsed. This is what
> `_pull_binance_metrics.pull_klines_5m` cannot do (5m only, whole months only), and it is what any
> TRAIN/VAL split falling mid-month requires. 3-try retry per URL — a single transient failure
> otherwise punches a silent hole in the banked file (it did, once, in this run's 5m pull).
> `first_line(sym, interval, month)` returns the raw first line of a monthly zip for header checks.

## 5. CORRECTION to §2 (x101 cell_08, 2026-09-15): the metrics file's kline columns are a 5-min LOOK-AHEAD

> §2 says the columns of `data/btcusdt_metrics_5m.parquet` are "all snapshot or backward-looking; knowable
> at `create_time`". **That is true of the ratio and OI columns. It is false for `o,h,l,c,v,n,tbv`.**
> `_pull_binance_metrics.pull_klines_5m` keys each kline by its OPEN time (`k['t'] = ot`), and the
> merge is on `t = create_time`. So metrics row t carries the bar [t, t+5m). Measured: `c` equals the
> perp close at t+5m on **100.0000%** of 267,339 TRAIN rows, and equals the close at t on 0.15%.
> **Never use the metrics file's `o,h,l,c,v,n,tbv` as the market state at `create_time`.** Take prices
> from `binance_btcusdtperp_{1m,5m}.parquet`, aligned on `close_time`.
>
> **Stamp convention, measured on EXPLORE (cell_08):**
> - `count_long_short_ratio` at `create_time` t CLOSES its window. Its 5-min change co-moves with the
>   perp bar ending at t (Spearman +0.301), and no same-signed content lies after t.
> - At 1-minute resolution the content ends about 1 minute before t.
> - Sept 2020, the archive's first month, runs one bar late.
> - `sum_taker_long_short_vol_ratio` at t is the taker buy/sell ratio of the kline bar ending at t.
>   The exact match (1e-6) holds on 98–100% of stamps per quarter through 2022Q1 and on 48–62% from
>   2022Q2. No other offset ever matches.
