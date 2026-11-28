# cell_06 — pre-committed decision rule

**Written BEFORE `cell_06.py` existed and BEFORE any perp price byte was parsed. Never edited after
seeing a result.** (The only thing that preceded it is the HEAD-only size probe demanded by the
"size it BEFORE you pull, and say the number" rule; it returns `Content-Length` integers and no
price data, so it cannot bias a threshold below.)

## What this cell is

An **instrument fix**, plus **one new sub-claim** created by that fix. It is NOT a re-run of C1b or
C19 and it must not become one.

cell_04 established that `data/binance_btcusdt_1m/` is Binance **SPOT** (first day-file 2017-08-17;
the USD-M BTCUSDT **perpetual** did not list until 2019-09-08; no volume/trade-count discontinuity
across the listing date). cell_05 confirmed `data/btcusdt_metrics_5m.parquet` is the **PERPETUAL**
(USD-M futures `metrics`). The hunt therefore reads positioning and funding off the perp and prices
off spot, and cell_03 priced a **perp funding leg against a spot price archive**.

## Sub-claim under test

**C20** — *Over the hours C1 licensed, Binance BTCUSDT perpetual and Binance BTCUSDT spot are close
enough that a statistic computed on spot prices transfers to the perp. The instrument mix-up is
therefore a **labelling** error, not a **measurement** error.*

Falsifiable by: correlation and sign-agreement of hourly returns, the distribution of the basis, the
ratio of realised volatilities, and the price grid each instrument actually trades on.

## Gate that runs FIRST — column mapping (M1–M4). No number is trusted until all four pass.

cell_05 flagged the trap: `_pull_binance_metrics.pull_klines_5m` reads klines with
`header=None, names=['ot','o','h','l','c','v','ct','qv','n','tbv','tbq','ig']` — explicit positional
mapping, the one place a column can be silently mis-assigned. Binance's documented kline schema is
`open_time, open, high, low, close, volume, close_time, quote_asset_volume, number_of_trades,
taker_buy_base_volume, taker_buy_quote_volume, ignore` (12 fields).

| # | check | pass condition |
|---|---|---|
| **M1** | raw first line of one downloaded zip printed verbatim | a header row is either present (and then must be dropped, not read as data) or absent — **stated either way**, not assumed |
| **M2** | per-bar invariants on 100% of banked bars | `low <= min(open,close)`, `high >= max(open,close)`, `low <= high`, `volume >= 0`, `n >= 0`, `taker_buy_base_volume <= volume` |
| **M3** | stamp geometry | modal `open_time` spacing == 60,000 ms (1m) / 300,000 ms (5m); `close_time - open_time` == interval − 1 ms |
| **M4** | independent cross-check | my freshly pulled 1m, aggregated to 5m, reproduces the `o/h/l/c` **already inside** `data/btcusdt_metrics_5m.parquet` (which `pull_klines_5m` itself wrote) on **>= 99.9%** of shared stamps, to 1e-8 relative |

**If any of M1–M4 fails, nothing is banked to `data/`** and the cell reports a mapping defect instead
of a comparison. C20 is then not evaluated.

## Test names, and where they come from (skill 14c menu)

| what | test | menu row |
|---|---|---|
| do the two price series carry the same return? | **Pearson and Spearman correlation of hourly log returns** | *"two series measure the same thing → correlation / rank agreement"* |
| how often do they disagree in direction? | **sign-disagreement rate** (proportion, with a binomial se) | *"agreement between two labelings → agreement rate"* |
| basis | **distribution: median, IQR, p1/p99, and the sign of its drift** | *"describe the shape before testing it"* |
| realised-vol ratio | **ratio of medians of within-hour realised vol** | **off-menu, justified**: this is the *exact decision input* to C19's criterion (a) (`A_vol`), so it is the statistic that says whether C19's verdict could move. |
| price grid | **modal price increment (tick) per instrument** | **off-menu, justified**: this is the *exact decision input* to cell_03's one-tick spread floor, so it is the statistic that says whether C1b's cost bracket could move. |

## Pre-committed thresholds

Evaluated on **C1's 14,633 licensed hours** intersected with perp price coverage. Reported **era by
era (per calendar year) BEFORE pooling**, per the decay-first gate; the pooled numbers below decide,
but a year that disagrees with the pool in direction is reported as such and forces INCONCLUSIVE.

### (A) RELABEL — the mix-up is cosmetic; earlier cells' NUMBERS carry, only their LABELS change
All four must hold:
- **R1** Pearson corr of hourly log returns **>= 0.99**
- **R2** hourly-return sign disagreement **<= 2.0%** of licensed hours
- **R3** ratio of median within-hour realised vol (perp / spot) inside **[0.95, 1.05]**
- **R4** median `|basis|` **<= 25 bp** and p99 `|basis|` **<= 150 bp** (i.e. basis is a slow level, not
  a return driver)

### (B) RE-RUN FORCED — a decision input could flip, so the affected cell must be re-run
Any one is enough:
- **F1** Pearson corr **< 0.98**
- **F2** sign disagreement **> 5.0%**
- **F3** vol median ratio outside **[0.90, 1.10]**
- **F4** p99 `|basis|` **> 300 bp**
- **F5** the perp's modal tick differs from spot's modal tick **by a factor >= 2**. This forces
  **cell_03 / C1b specifically**, regardless of R1–R4, because cell_03's spread bracket is built from
  the tick grid *and* from both-sided busy-minute counts of the instrument — both of which are
  instrument properties, not price-level properties.

### (C) INCONCLUSIVE — anything between
e.g. corr in [0.98, 0.99), disagreement in (2%, 5%], vol ratio in [0.90,0.95) or (1.05,1.10],
p99 |basis| in (150, 300] bp, or any single year contradicting the pooled reading in direction.
Consequence: **relabel, and flag the affected cell as "verdict standing on a substituted instrument,
re-run recommended but not forced"**.

**Stated prediction, before looking, so it can be scored:** I expect (A) on R1–R4 (spot and perp BTC
are arbitraged to within a few bp intraday) and I expect **F5 to fire** (Binance spot BTCUSDT quotes
in 0.01 USDT; the USD-M perp quotes in 0.1 USDT — a 10x grid difference). If that is what comes back,
the net verdict is **narrowed**: returns relabel, the cost side re-runs.

## Consequence mapping — pre-committed per cell, so no verdict can be moved after the fact

Whatever the branch, **no earlier verdict is edited by this cell.** Each completed cell is assigned
exactly one of three words, and any cell assigned CHANGES keeps its current verdict standing until it
is actually re-run in a later invocation.

| cell | assigned CHANGES if | assigned RELABELLED if | assigned STANDS if |
|---|---|---|---|
| **C1** (cell_01) | never — C1 reads only the metrics parquet, which is already the perp | — | always: C1 touches no price |
| **C1b** (cell_02/02b/03) | F5 fires, or F1/F2/F3/F4 fires | no F fires and all R hold | — |
| **C19** (cell_04) | F1 or F3 fires | R1 and R3 hold | — |

C19 carries an extra, pre-stated structural note that no threshold can change: its set **P**
(pre-archive TRAIN hours, 2017-08-18 → 2020-08-31) **cannot exist on the perp at all**, because the
perp did not trade before 2019-09-08. So C19's U-vs-B primary comparison is re-runnable on the perp
and its U-vs-(B∪P) secondary comparison is **not** — that half is intrinsically spot-only and must be
labelled so.

## Parameters

**No parameter is swept in this cell**, so the four-item parameter rule has nothing to report and no
PIT selection mechanism is needed. Everything is fixed a priori by re-use:
- return horizon = **1 hour**, the grid cells 01/04 already use;
- realised vol = **sd of within-hour 1-min log returns, >= 30 minutes required**, identical to
  `cell_04.py`'s `MIN_MIN = 30`;
- basis is measured at the **hour-end stamp**, no smoothing, no window.
The era split is **calendar year**, fixed before looking, not chosen.

## Data hygiene, committed in advance

- Binance klines are **TRADE PRINTS** — last/extreme executed trades in the interval. They are **not
  quotes and not a mid**. This cell fixes **which instrument** the prints come from; it does **not**
  supply the mid that cell_03 found missing. The measured route of 04-costs §4b remains unsatisfiable
  on BTC inside TRAIN whether the prints are spot or perp.
- `open_time` is the interval OPEN; a bar is knowable at `close_time`. Returns are built from closes
  and are therefore knowable at the end of the hour.
- Instrument/venue: **Binance USD-M (`um`) futures, BTCUSDT PERPETUAL**, quoted and margined in
  USDT — a different instrument from Binance **SPOT** BTCUSDT even though the ticker is identical.

## Scope of the fetch, sized before pulling

HEAD-only probe (no data parsed), realised: monthly `um` klines exist from **2020-01** (2019-09 →
2019-12 return 404 for both intervals, so the perp's first four listed months are not in the monthly
archive). **87.5 MB** over the wire total: 1m monthly 70.5 MB + 5m monthly 15.5 MB + 1m daily
2023-03-01..19 1.18 MB + 5m daily 0.26 MB. That is **2.3% of the 2 GB stop-and-report limit** and an
estimated 3–8 minutes. 19 GB free on C:.

**TRAIN bound enforced by URL, not by slicing:** monthly files only up to **2023-02**; March 2023 is
taken as **daily** files 2023-03-01 .. 2023-03-19 so that no post-TRAIN row is ever downloaded,
parsed or held in memory.

## What halts this cell

Cell 06 only. C1b and C19 are **not** re-run, C9 is **not** started. This invocation decides whether
those re-runs are needed; it does not perform them.
