# DATA CARD — crypto. What is on disk, what each column IS, where it is dirty.

**Correct anything wrong here before a run. This is the single source of truth the agents read.
They never guess a column's meaning and they never open a file to find out.**

It asserts nothing about what predicts what — that is the agents' job. It says only: what exists,
what it is, and where it lies to you. Every number below I measured off these files.

---

## THE SEAL — 2023-03-20

Discovery sample is **everything before 2023-03-20**. Anything on or after is unreachable.

Why here and not the repo's wider 2024-08-01 seal: VAL opens 2023-03-25 and TEST runs
2023-12-06 → 2024-07-31. EDA stopping at the end of TRAIN keeps **both** clean for the backtest
engine. If you want EDA to see more, widen it here deliberately — don't let an agent drift into it.

The metrics files physically run to 2026-08. Those rows cannot be returned. **If a claim needs
out-of-sample evidence, carve a confirm slice from inside the discovery window** — never later dates.

---

## 1. Positioning metrics — 5-minute. The centre of gravity.

| | |
|---|---|
| files | `data/btcusdt_metrics_5m.parquet`, `data/ethusdt_metrics_5m.parquet` |
| instrument | BTCUSDT / ETHUSDT **perpetual**, Binance USD-M futures |
| time | column `t`, naive UTC, over a RangeIndex — **bar OPEN time** |
| BTC discovery rows | **267,339** (2020-09-01 → 2023-03-19) |
| ETH discovery rows | **136,505** (2021-12-01 → 2023-03-19) |

**Columns.** Three positioning ratios, and the distinction between them is the whole point:

| column | what it actually counts |
|---|---|
| `count_long_short_ratio` | **all accounts**, net-long accounts ÷ net-short accounts. **One account = one vote**, a \$100 account and a \$10m account count the same |
| `count_toptrader_long_short_ratio` | same **headcount** vote, restricted to the **top 20% of accounts by margin balance** |
| `sum_toptrader_long_short_ratio` | those same top accounts, but **weighted by position size** — long notional ÷ short notional |
| `sum_taker_long_short_vol_ratio` | taker buy volume ÷ taker sell volume over the bar — a **flow** measure, not a positioning stock |
| `sum_open_interest` | open interest, contracts |
| `sum_open_interest_value` | open interest, USD |
| `o h l c` | the perp's OHLC **for that same 5-minute bar** |
| `v` `n` `tbv` | base volume, trade count, taker-buy base volume |
| `create_time` | **identical to `t` on every row** — carries no extra information |

**Coverage, discovery window:**

| | BTC | ETH |
|---|---|---|
| `count_long_short_ratio` | 97.85% | 95.79% |
| both top-trader columns | 65.53% | 32.51% |
| `sum_taker_long_short_vol_ratio` | 86.06% | 72.71% |

**TRAPS — all measured, all real:**

- **`t` is the bar's OPEN. `c` is that bar's CLOSE.** The close is not knowable until `t + 5min`.
  Pairing a ratio stamped at `t` with `c` from the same row and calling it "the price when I saw the
  signal" **uses five minutes of the future.** This is the easiest lookahead in the dataset and it
  will not announce itself. Entry lag is enforced ≥ 1 bar for this reason.
- **The 2022 top-trader blackout.** Both top-trader columns collapse, *identically on both coins*:

  | 2022 | Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | % present | 3.2 | 0.0 | 0.0 | 0.0 | **14.0** | **79.0** | 0.0 | 0.2 | 0.0 | 0.0 | 0.0 | **56.0** |

  Nine months are effectively gone; **May, June and December are not** — June is a near-complete
  month. Do not describe this as "all of 2022". The retail column is ~100% throughout.
  The pattern being identical across two separately-pulled symbols points upstream, to Binance.
- **ETH's top-trader history barely exists in discovery** — the file starts 2021-12-01, one month
  before the blackout opens. Usable top-trader ETH is roughly three months. Fine as a replication
  check, not as a standalone base.
- **`sum_open_interest` reads exactly 0.0 on a handful of bars, and it is a pull artifact.** Open
  interest cannot reach zero and recover minutes later on a live perp. Smallest genuine BTC value in
  the window is 2,772 contracts, so 0.0 is not a small number — it is a missing one wearing a
  number's clothes. Found by `cell_C4.1`, confirmed independently:

  | | BTC | ETH |
  |---|---|---|
  | bars affected in explore | 127 (0.052%) | 117 (0.103%) |
  | 2021-05-22 04:25 → 05:10 | 10 bars | — |
  | **2022-03-07 15:30 → 03-08 01:05** | **116 bars** | **116 bars** |
  | 2022-03-08 07:10 | 1 bar | 1 bar |

  The big episode is **identical on both coins to the minute** — upstream at Binance, like the 2022
  top-trader gap, not a per-symbol pull failure.

  **Why this bites harder than its size suggests:** the price column is 100% populated on those same
  bars, so nothing looks wrong unless you check OI itself. A rate-of-change across a zero produces a
  −100% spike and then a vast positive one, which lands in the extreme tail of any OI-change
  measure. Measured downstream: 130 observations below −0.5 and 4 above +0.5 at a 24h lookback
  (`cell_C4.1`), and at 12h a maximum rate-of-change of **+9.58 — a nonsensical 858% jump**
  (`cell_C7.1`). **Anything that buckets on OI extremes will treat these as the
  highest-conviction observations in the sample.** Drop them, or treat OI as missing there — do not
  let a zero into a ratio or a log.

- **The 5-minute grid has holes.** 152 of 244,874 bar-to-bar gaps in the BTC explore window (0.062%)
  are not 5 minutes — they run from 10 minutes up to **5h20m**. So a fixed bar count is not a fixed
  wall-clock horizon: a "12-hour" 144-bar window occasionally spans considerably more. It does not
  break causality, and for most work it does not matter. It does matter when the horizon itself is
  the finding, or when a gap sits inside a window you are calling by its clock name. Say which you
  meant.

## 2. Perp price — klines

| | |
|---|---|
| files | `data/binance_btcusdtperp_5m.parquet` (338,112 rows), `data/binance_btcusdtperp_1m.parquet` (1,690,560), `data/ethusdt_5m.parquet` |
| instrument | perpetual futures, Binance USD-M |
| time | BTC files: `t` **tz-aware UTC**, bar open; `t_close` = t + 4:59.999. ETH file: `t` naive UTC |
| span | BTC perp files already stop at 2023-03-19. ETH runs past the seal and is clipped |
| columns | `open high low close volume`, `quote_volume`, `count`, `taker_buy_base`, `taker_buy_quote` |

**Traps:**

- **`close` is a trade print, not a mid.** There is no bid/ask in any of these files. A spread must be
  estimated and the estimate stated — `skills/04-costs.md` §4b — never silently assumed.
- **Timezone mismatch across families.** Perp klines are tz-aware UTC; metrics are naive UTC. They
  align exactly once normalised, but a careless join silently produces nothing or nonsense.
- **The metrics file's own `o h l c` are the same series** — ETH matched at 100.00% across all
  497,521 rows, BTC at 100.00% across the overlap. You do not need a separate price file for the
  perp; if you use one, do not treat it as independent corroboration.
- **The tick size changed.** Share of perp closes on a 0.1 grid: **15.6% through 2021 → 16.9% Jan-22
  → 57.7% Feb-22 → 100% from March 2022.** Before that the tick was 0.01. Anything sensitive to price
  precision — microstructure, rounding, last-digit effects — is **measuring a venue rule change**
  across that boundary, not behaviour.

## 3. Funding — 8-hourly

| | |
|---|---|
| files | `data/{btcusdt,ethusdt,solusdt,xrpusdt}_funding_8h.parquet` |
| columns | `t` (naive UTC), `funding` |
| span | 2020-01-01 → 2026-07 (clipped at the seal) |

**Traps:**

- **SOL and XRP have funding and nothing else** — no positioning metrics, no klines on this card.
  They cannot carry a positioning claim. A previous run died on exactly this assumption.
- Funding is **8-hourly against 5-minute positioning**. Joining them forward-fills a stale value for
  up to 480 minutes. State how you aligned it.
- `solusdt_funding_8h` timestamps carry millisecond noise (`16:00:00.004`), unlike the others.

## 4. Spot — separate instrument, different history

| | |
|---|---|
| dir | `data/binance_btcusdt_1m/` — 2,406 daily parquet files from **2017-08-17** |
| columns | `open high low close vol quote n buy_vol` |

**Traps:**

- **This is SPOT, not the perpetual.** Same ticker, different instrument, different price, different
  participants. The perp did not list until 2019-09-08 — any series reaching back to 2017 is spot.
- `data/binance_ethusdt_1m/` starts **2025-08-19**, entirely past the seal. Useless here.

---

## Standing rules for every agent

1. **The seal is absolute.** Nothing on or after 2023-03-20, in any file, for any reason.
2. **Entry lag ≥ 1 bar, always.** A ratio stamped at `t` cannot be traded at `t`'s close.
3. **Declare nothing from memory.** Column meanings come from this card. If what you need is not
   here, say so and stop — do not open a file to find out.
4. **Spot is not perp. Headcount is not notional. Flow is not position.** Three different mistakes,
   all available by grabbing a similarly-named column.
5. **A number without a mechanism is not a finding.** Say who is trading and why.
6. **Cost before excitement.** There is no measured spread in any of these files. Every cost is an
   estimate — say so, and compare the edge to it.
