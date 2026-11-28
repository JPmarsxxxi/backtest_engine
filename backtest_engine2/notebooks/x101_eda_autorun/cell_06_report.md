### Step 1b — cell 06: instrument fix (bank the perp's prices, measure what the mix-up costs)

**What this step will do:**
- Write `cell_06_rule.md` first, pre-committing the mapping gate (M1–M4) and the RELABEL / RE-RUN-FORCED / INCONCLUSIVE thresholds, before a single perp price byte is parsed.
- HEAD-size the pull and say the number; then extend a banked puller (`_pull_binance_perp_klines.py`, reusing `_pull_binance_metrics`'s `B`/`_get`/`_csv`) to fetch Binance USD-M **perpetual** klines with a hard TRAIN bound — monthly files to 2023-02, **daily** files for 2023-03-01..19, so no post-TRAIN row is ever downloaded.
- Verify the positional column mapping cell_05 flagged (`header=None, names=cols`) against Binance's documented kline schema four independent ways, and bank nothing unless all four pass.
- On C1's licensed hours, compare perp against spot: correlation of hourly returns, sign-disagreement rate, the basis distribution, the realised-vol ratio, and each instrument's price grid — era by era before pooling.
- State the consequence for C1, C1b and C19 separately, applying none of them silently.
- Log the fetch in `ACCESS_LOG.md`, the attempt in `ATTEMPTS.md`, the proposed `DATA_LOCATIONS.md` entry in `DATA_ADDED.md`; end with a `cellplot` figure.

**Inputs it needs:** `cell_06_rule.md` (written first); `_pull_binance_metrics.py`; Binance's public `futures/um` kline archive; `data/btcusdt_metrics_5m.parquet` (C1's licensed hours + the M4 cross-check target); `data/binance_btcusdt_1m/` (spot, the comparison side).

**What it will produce:** the perp's own 1m/5m price history banked in `data/`; a verified column mapping; a numeric answer to "how much does the instrument matter"; and a per-cell CHANGES / RELABELLED / STANDS assignment for C1, C1b and C19.

---

## Verdict — C20: **SPLIT.** Returns relabel. The book does not.

Spot and perp are the same **return** series and a different **instrument**. Every return statistic
in this hunt transfers; every cost and microstructure statistic does not.

## Mapping gate — PASS on all four. The `names[]` trap is not a trap here.

The archive ships its **own header line**, verbatim from `BTCUSDT-1m-2022-06.zip`:

```
open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore
```

12 fields in Binance's documented order, **positionally identical** to `pull_klines_5m`'s assumed
`['ot','o','h','l','c','v','ct','qv','n','tbv','tbq','ig']`.

| gate | result |
|---|---|
| M1 header vs documented schema | PASS — normalised header == documented order, field for field |
| M2 per-bar invariants (`low<=min(o,c)`, `high>=max(o,c)`, `low<=high`, `vol>=0`, `n>=0`, `taker_buy<=vol`) | **1.000000** on all 2,028,672 bars |
| M3 stamp geometry | modal gaps 60,000 / 300,000 ms; `close_time − open_time` = interval − 1 ms; 100% at modal |
| M4 fresh 1m re-aggregated to 5m vs the `o,h,l,c` already inside `btcusdt_metrics_5m.parquet` | **100.0000%** of **267,339** shared stamps, all four columns |

So `btcusdt_metrics_5m.parquet`'s price columns really are the perp's, correctly mapped.

## The numbers — era by era first, as the rule requires

C1's licensed hours with a clean 1-hour predecessor on **both** instruments: **14,604 of 14,633
(99.80%)**.

| era | n | Pearson | Spearman | sign disagree | vol ratio p/s | basis median | \|basis\| median | \|basis\| p99 |
|---|---|---|---|---|---|---|---|---|
| 2020 | 2,919 | 0.9990 | 0.9987 | 1.54% | 0.9945 | −0.21 bp | 4.23 bp | 16.06 bp |
| 2021 | 8,695 | 0.9991 | 0.9989 | 1.17% | 1.0086 | +4.74 bp | 5.96 bp | 23.31 bp |
| 2022 | 1,118 | 0.9996 | 0.9981 | 0.98% | 1.0149 | −4.39 bp | 4.39 bp | 8.48 bp |
| 2023 | 1,872 | 0.9996 | 0.9989 | 1.60% | 1.0262 | −3.19 bp | 3.54 bp | 9.77 bp |
| **POOLED** | **14,604** | **0.99916** | **0.99879** | **1.287%** | **1.0094** | **+0.77 bp** | **4.80 bp** | **21.55 bp** |

No era contradicts the pool. Sign disagreement is 188 hours out of 14,604.

### The price grid — and this is where it breaks

| era | perp tick | spot tick | ratio | perp share on the 0.1 grid | spot share on the 0.1 grid |
|---|---|---|---|---|---|
| 2020 | 0.01 | 0.01 | 1x | 0.1783 | 0.1439 |
| 2021 | 0.01 | 0.01 | 1x | 0.1568 | 0.1351 |
| 2022 | 0.01 | 0.01 | 1x | **0.8963** | 0.1215 |
| 2023 | **0.1** | 0.01 | **10x** | **1.0000** | 0.1072 |

**The perp's tick changes inside TRAIN.** First day with >=99% of perp closes on the 0.1 grid:
**2022-02-16**. **20.3% of C1's licensed hours** fall at or after it. Spot stays on 0.01 throughout.
The pooled tick ratio is 1.0x and is **meaningless** — pooling a grid that changes hides the change.

## The pre-committed rule, evaluated

| | trigger | value | reading |
|---|---|---|---|
| R1 | Pearson >= 0.99 | 0.99916 | HOLDS |
| R2 | sign disagree <= 2.0% | 1.287% | HOLDS |
| R3 | vol ratio in [0.95, 1.05] | 1.0094 | HOLDS |
| R4 | \|basis\| med <= 25 bp and p99 <= 150 bp | 4.80 / 21.55 bp | HOLDS |
| F1 | Pearson < 0.98 | 0.99916 | quiet |
| F2 | disagree > 5.0% | 1.287% | quiet |
| F3 | vol ratio outside [0.90, 1.10] | 1.0094 | quiet |
| F4 | \|basis\| p99 > 300 bp | 21.55 bp | quiet |
| **F5** | **tick ratio >= 2x** | **10.0x (worst era)** | **FIRES** |

**My pre-stated prediction was half right and half wrong, and the wrong half is the finding.** I
predicted R1–R4 hold (they do) and predicted F5 would fire because "spot quotes in 0.01, the perp in
0.1". F5 fires, but **not for the reason I gave**: the perp quoted in **0.01 as well** until
2022-02-16. The difference is not a fixed instrument property — it is a **mid-TRAIN venue change**,
which is worse, because a constant-tick assumption is silently correct on the first four fifths of
the licensed sample and silently 10x wrong on the last fifth.

## Consequences — stated per cell, applied to none

| cell | assignment | reason |
|---|---|---|
| **C1** (cell_01) | **STANDS** | touches no price at all; it reads the perp metrics file, which M4 just validated |
| **C1b** (cell_02 / 02b / 03) | **CHANGES** | F5. cell_03's one-tick floor (0.0028 bp RT) and cell_02b's tick-size plausibility check (median 9.18 bp = "599x the one-tick floor") are built on **spot's** 0.01 tick and assume it is **constant**. On the perp, the floor is 10x larger from 2022-02-16. The busy-minute both-sided bound is likewise a spot-book measurement. **Its REFUTED verdict stands until re-run — this cell does not re-run it.** |
| **C19** (cell_04) | **RELABELLED** | Pearson 0.9992 and vol ratio 1.0094 clear R1 and R3, so its vol and trend-sign numbers carry to the perp. Relabel "BTCUSDT 1-min prints" as "**SPOT** BTCUSDT 1-min prints" and the verdict is unchanged. |

**Structural note on C19 that no threshold can change:** its set **P** (pre-archive TRAIN,
2017-08-18 → 2020-08-31) **cannot exist on the perp** — the perp did not trade before 2019-09-08,
and the `um` monthly archive does not even start until 2020-01. So C19's U-vs-B **primary**
comparison is re-runnable on the perp; its U-vs-(B∪P) **secondary** comparison is intrinsically
spot-only and must be labelled that way.

**What this does NOT fix:** klines are **trade prints**, not quotes. This cell corrects the
*instrument*; the *mid* is still missing. `data_hygiene.load_mid_panel` still refuses on BTC in
TRAIN, 04-costs §4b's measured route is still unsatisfiable, and every vol/return number here still
carries Roll bounce. Fixing the instrument does not narrow cell_03's [0.0028, 17.26] bp spread
bracket by one basis point — it only says the bracket was measured on the wrong book.

## What I fixed while unblocking myself (four defects, all mine, all recorded in ATTEMPTS #11b)

1. **Parquet write failed** (`ArrowInvalid` on `ignore`): the archive mixes header-bearing and
   header-less monthly files, so Binance's documented unused field stays `object`. Coerce all 12,
   drop `ignore`.
2. **A mathematically impossible gate reading** (`low<=high` = 0.000000 while `low<=min(o,c)` and
   `high>=max(o,c)` both read 1.000000) that did not reproduce on the live object. Root cause: the
   kernel had imported the puller in an earlier execution and my edit never took effect. Hardened
   with `importlib.reload(PK)` and by rewriting the invariants on plain numpy arrays.
3. **A real bug against my own pre-committed rule**: `tickgrid` took the *smallest* grid holding
   >=99.9% of closes, which is trivially 0.01 for both instruments because every 0.1-multiple is
   also a 0.01-multiple. The rule file says "modal tick", so the *statistic* was wrong, not the rule.
   Fixed to the largest such grid and evaluated era by era, as the rule file's own decay-first clause
   requires. **This flipped F5 from quiet to FIRES and the verdict from RELABEL to SPLIT** — recorded,
   not quietly absorbed.
4. **A silently banked hole**: the 5m pull lost one day (288 bars) to a transient download failure
   and wrote the gap to disk without complaint. Fixed with a 3-try retry in the puller **and** a hard
   completeness assert in the cell (1,174 days → exactly 1,690,560 / 338,112 bars) — the guard that
   would have caught it.

## Scope, cost and hygiene of the fetch

- **Sized before pulling: 87.5 MB** (HEAD only), = 2.3% of the 2 GB stop-and-report limit; realised
  ~40 s per execution. 19 GB free on C:.
- **TRAIN bound enforced by URL, not by slicing**: monthly files stop at 2023-02, March 2023 comes as
  19 daily files. Latest bar anywhere: **2023-03-19 23:59 UTC**, asserted in-cell.
- **Realised coverage 2020-01-01 → 2023-03-19**, 1,690,560 1m and 338,112 5m bars = 1,174 × 1,440 and
  × 288 **exactly**, zero missing. The `um` **monthly** archive 404s for 2019-09 .. 2019-12, so the
  perp's first four listed months are not in it (the daily archive may have them; not pulled).
- **Instrument/venue on arrival**: Binance **USD-M (`um`) futures, BTCUSDT PERPETUAL**, USDT-margined
  — a different instrument from Binance **SPOT** BTCUSDT despite the identical ticker. `open_time` is
  the interval open; a bar is knowable at `close_time`. `open/high/low/close` are **trade prints**.
- **Official source only**, public, free, no key, no credential, no private endpoint.
- **Side finding, recorded not chased:** over the same window the perp has **every one** of 1,690,560
  minutes; spot has 1,688,212 — 2,348 real venue gaps. The perp is the more complete price series.

## Files

- Rule (written first, never edited after): `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_06_rule.md`
- Cell: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_06.py`
- Plot: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\plots\cell_06_instrument_fix_perp_vs_spot.png`
- Banked data: `C:\Users\User\backtest_engine\backtest_engine2\data\binance_btcusdtperp_1m.parquet` (124.5 MB), `...\binance_btcusdtperp_5m.parquet` (27.9 MB)
- New puller: `C:\Users\User\backtest_engine\backtest_engine2\_pull_binance_perp_klines.py`
- Proposed `DATA_LOCATIONS.md` entries (for the human to apply): `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\DATA_ADDED.md`

**HALTING after cell 06.** C1b and C19 are not re-run; C9 is not started.
