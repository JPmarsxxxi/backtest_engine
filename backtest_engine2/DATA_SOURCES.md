# DATA_SOURCES — how to pull each source correctly

Companion to `DATA_LOCATIONS.md` (where data is STORED) and `finding-alphas/data-hygiene.md` (what a price
may be). Created 2026-10-18 from the 2026-10-17 sourcing research.

**How to use this file.** Write a fresh puller for each job — no puller is infrastructure. Each source
below gives the endpoint, format, clock, traps and the checks a pull must pass. "Worked example" names an
old script whose FORMAT handling has worked: read it, don't run it (they hard-code one trial's symbols,
dates and outputs). Facts marked (unverified) come from vendor docs via search; check before relying.

**Roles.** P = primary: may feed signals. V = validator: votes on returns / level / clock / gaps /
calendar, never a signal or a cost. **Costs come ONLY from the venue traded:** FTMO quotes for CFDs; for US
stocks traded at a stock broker, the SIP NBBO from Alpaca `/stocks/quotes` (amended 2026-11-06).

## Every pull, every source
1. **Both quote sides**, or a labelled trade print. Never one quote side alone (rule 1, #016).
2. **Raw first.** Save exactly what the source returns, before any cleaning, re-timing or filling. Clean into a separate copy.
3. **Record per pull:** source, endpoint, request range, row counts per month, first/last stamp, sha256.
4. **One provenance line** before the first use: "these prices are [type] from [venue], timestamped
   [when], knowable at [when]".
5. **Accept only after:** bid ≤ ask on every row; zero-gap rate by year (< ~2%); minute-return correlation
   vs a second source ≈ 0.99 at the measured clock offset; spread-by-NY-hour profile plotted.
6. **Validator rules.** Compare a trade print against our MID (level gap ≲ one half-spread). A bid-only
   series sits a half-spread below mid, and that gap moves on a clock: compare returns, or de-mean by hour.

---

## FTMO MT5 — FX, metals, index/stock/crypto CFDs — P (the venue)
- **Get:** `MetaTrader5` Python package attached read-only to the RUNNING, logged-in terminal
  (`mt5.initialize()`, never send orders). Ticks: `copy_ticks_range(sym, from, to, COPY_TICKS_ALL)`,
  one month per request with 1-day margins, trimmed on `time_msc`. Bars: `copy_rates_from_pos`.
- **Format:** `time`, `time_msc`, `bid`, `ask`, `last`, `volume`, `flags`, `volume_real`.
- **Clock:** server time = **New York wall clock + 7 h** (UTC+2 in NY winter, UTC+3 in NY summer). Convert:
  server − 7 h → localise `America/New_York` → UTC (US500 CLEANING_LOG Gate 2, 184/186 days vs Dukascopy).
  Request bounds are also read as SERVER time.
- **Depth:** about 2021-10 onwards (where pulled: US500, BTC, ETH, majors coins); FX majors only pulled
  back to 2025-08 so far — server floor unconfirmed for them.
- **Traps:** quote-only (volume / last / buy-sell flags 0%); `copy_rates_range` silently returns 0 for
  far-past starts; first heavy call can fail while the terminal syncs ("Terminal: Call failed") → retry;
  offset from one current tick is wrong across DST or on a closed symbol; undocumented flag bit 1024 from
  2025-09-07; US500 feed invalid 2022-01-07 → 03-28; `data/mt5_quote_ticks/*` is raw server time labelled
  UTC (2-3 h off) and misses each window's last 2-3 h — don't build on it; demo specs/spreads → re-measure.
- **Worked example:** `eda-routine/tools/export_ftmo_ticks.py` (raw monthly export + manifest);
  `D:\trading_data\ftmo_ticks_clean\US500.cash\CLEANING_LOG.md` (the full 10-gate onboarding).

## Dukascopy — FX, metals, index CFDs, WTI — P / V
- **Get:** `https://datafeed.dukascopy.com/datafeed/{SYM}/{YYYY}/{MM-1:02d}/{DD:02d}/{BID|ASK}_candles_min_1.bi5`
  (hour/day candles and `{HH}h_ticks.bi5` follow the same tree). Free, no key. Bulk: AWS S3, requester pays (unverified).
- **Format:** LZMA; candles = 24-byte big-endian `>5if` (secs offset, O, C, L, H as ints ÷ 10^digits, volume).
- **Clock:** UTC.
- **Depth:** 2003 for majors.
- **Traps:** month folder 0-indexed; volume can be zeroed server-side (keep rows with vol>0 OR price
  changed); closed-market padding; 404/empty on holidays; its own ECN, not the market; `vb`/`va` are
  bid-feed / ask-feed volumes, NOT buyer/seller flow.
- **Worked example:** `x030_pull_1min_ohlc.py` (both sides via `DUKA_FEED`; its output naming is what
  `data_hygiene.load_mid_panel` reads); `_pull_duka_1m_volume.py`. (`_pull_fx_h1.py`, `_pull_us500_1m.py`,
  `_pull_ftmo_daily.py` show the same format but pull BID only — never copy that part.)

## Alpaca Market Data v2 — US stocks & ETFs, SIP bars + NBBO quotes — P (trades; quotes = cost) (added 2026-11-06)
- **Get:** `{data_endpoint}/stocks/bars?symbols=A,B,..&timeframe=1Day|1Min&start&end&feed=sip&adjustment=raw|all&limit=10000`
  and `/stocks/quotes?symbols=..&start&end&feed=sip&limit=10000&sort=asc|desc`; page with `next_page_token`. Key in
  `D:\trading_data\_keys\alpaca.json` (`key_id`, `secret`, `data_endpoint`), never printed. Always `feed=sip` (all US
  exchanges), never the IEX default. Free plan: 200 requests/min; newest 15 min locked; LIVE free data is IEX-only
  (confirm before going live — backtest on SIP, live on IEX would not match).
- **Format:** bars `o h l c v n vw t`; quotes `bp ap bs as bx ax c t z` (bid/ask price, size, exchange, conditions).
- **Clock:** `t` in UTC. Daily bar `t` = 00:00 America/New_York of the trading date (04:00Z summer / 05:00Z winter).
- **What each daily column covers (measured 2026-11-05, 26 stock-days rebuilt from 1-min bars):** o, h, l, c, vw =
  regular session 09:30-16:00 (c = official closing-auction price; vw ~ incl. the auction) -> knowable 16:00.
  **v and n = 04:00-20:00 extended hours -> knowable only at 20:00.** `vw * v` mixes the two windows; build dollar
  volume as `c * v`.
- **Close vs mid (86 stock-days, last NBBO before 16:00):** big/mid names close ~2-3 bp from mid (fine as a mid proxy);
  thin names 22-109 bp median, often exactly the bid or ask (bounce). Zero-gap rate liquid top-500 2.26%, flat by year.
- **Quotes, fast:** multi-symbol requests with a narrow window (last 10 s before 16:00, sort=desc; first 10 s after
  09:30, sort=asc), widening only for symbols still missing: batches of 100 = 0.03 requests per stock-day, 98% coverage
  (Step 9). One request per stock-day is ~30x slower. Busy names page more — measure before a big run.
- **Traps:** survivor-biased (dead names largely absent: SIVB, FRC, BBBY...); ticker reuse spliced across companies (FB,
  SHLD, HTZ); zero-volume bars repeat the last price (1.05M bars); `adjustment=all` is adjusted as of the pull date
  (levels contain the future; use raw for levels); ~781 symbols rejected as invalid; **pandas reads the ticker `NA` as
  NaN — read symbol lists with `keep_default_na=False`**; quotes can be locked/crossed/empty -> drop (bid > 0, ask > bid).
- **Worked example:** `D:\trading_data\alpaca_equity_raw\_scripts\alpaca_pull.py` (resumable multi-symbol daily bars,
  page tokens, state files, retry policy); checks in `D:\trading_data\alpaca_equity_raw\rule_checks_2026-11-05\`;
  record `D:\trading_data\alpaca_equity_raw\GATE0_PROVENANCE.md`.
- **Quotes, more traps (quote-snapshot build 2026-11-07..12, `D:\trading_data\alpaca_quote_snapshots\`):** `end` is
  INCLUSIVE (a "before 16:00" snapshot must skip t >= 16:00:00 itself); stub quotes (bid $0.01 / ask $199,999) pass
  "bid > 0, ask > bid" - skipping them needs a yardstick (see LULD below); a price band vs the previous close has NO
  natural gap (D-37 census) and the adjusted bars carry wrong split dates (ASTI, AKTS, XOG) - don't trust split
  factors from `adjustment=all`; SIP quote channels can drop out for part of a day while trades continue (2018-01-24
  15:30-16:00, tapes A/B) - check coverage per tape vs nearby days; locked/crossed are normal fleeting states (0.6% /
  0.1%). 6 workers on one shared ~170 req/min limiter is safe. Records: `GATES_LOG.md`, decision log
  `finding-alphas\data-skill\decisions\alpaca_quotes.md` (D-01..).
- **Clean quote table (2026-11-15):** `D:\trading_data\alpaca_quote_snapshots\clean_v1\quotes\` (Gates 0-10 passed,
  sha256 manifest); `ts_utc` = knowable time; cost-gate rules in that folder's README (status != ok = can't trade
  then; report with/without `flag_wide_band_only`). Recipes there: LULD top-up, detached runs, memory-lean pattern.
- **IEX feed traps (2026-11-14, D-47):** historical IEX quotes start **2020-07-30** (earlier days return empty, no
  error). Alpaca's IEX quote history **misses updates** on some days (worst 2024-25): the last recorded IEX quote can
  "beat" the NBBO for seconds to minutes after it was gone (proved by IEX trades through its own recorded price). IEX's
  own book is thin at the close (spread ~96x the NBBO). Usable only as a weak inequality check, never as a price.
- **Trades endpoint:** `/stocks/trades?symbols=..&feed=sip|iex&start&end&limit=10000&sort=asc`, records `p s x c t`.
- **1-minute bars around snapshots (2026-11-12, `D:\trading_data\alpaca_minute_windows\`):** 200 symbols x 35-min
  window per request fits one page (<= 7,000 bars); 45,900 requests for 4.53M stock-days, ~5 h, ~3-4 GB gz.
  Worked example `alpaca_minute_windows\_scripts\minute_puller.py` (plan file, resumable done.log, manifest sha256).

## LULD Plan (Limit Up-Limit Down) — the market's own junk-quote rule — reference, not data (added 2026-11-12)
- **Get:** plan text `https://www.luldplan.com/` (Plan PDF "through Amendment 20", posted 2020-05-05; amendments list);
  Nasdaq LULD FAQ PDF (rollout dates); SEC order 34-71851 (2014, pilot text with 09:30-09:45 doubling). PDFs: the
  web-fetch tool can't read them -> save and extract with `pypdf`.
- **Content:** reference = mean of trades over the prior 5 min (1% move / 30 s rule); Tier 1 (S&P 500, Russell 1000,
  ETPs > $2M notional ADV prior half-year, non-leveraged) 5% > $3, Tier 2 10%; 20% for $0.75-3; < $0.75 lesser of
  $0.15 / 75%; doubled 15:35-16:00 (Tier 1, Tier 2 <= $3); rights/warrants excluded; quotes outside = "unexecutable"
  but still disseminated. Live 2013-04-08 (Tier 1) / 2013-12-08 (all day, all NMS). Open doubling removal date unknown.
- **Use:** threshold source for quote cleaning (D-38). Decision log `alpaca_quotes.md` D-38..D-41.

## Index membership, point-in-time (S&P 500, Russell 1000) — P (added 2026-11-12, D-41)
- **SEC fund filings (best):** iShares Trust CIK 1100663; IWB (Russell 1000 ETF) series S000004347, IVV (S&P 500 ETF)
  S000004310 (map fund ticker -> series: `https://www.sec.gov/files/company_tickers_mf.json`). Filing lists:
  `https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=<seriesId>&type=NPORT-P|N-Q|N-CSR&count=100`.
  N-PORT-P (from period 2019-09-30): raw XML at `<filing folder>/primary_doc.xml` (NOT the `xslFormNPORT-P_X01/` copy),
  `invstOrSec` rows with `name`, `cusip`, `balance`, `assetCat` (EC = common stock), `repPdDate`. Before: N-Q (Jun/Dec
  quarters) and N-CSR (Mar/Sep) = ONE trust-wide HTML (~34 MB, ~300 funds); cut the "Schedule of Investments ...
  iSHARES RUSSELL 1000 ETF" pages; security NAMES + shares + value only (no CUSIP/ticker).
  SEC requires a User-Agent with a real contact (the user's own; never a made-up one); <= 10 requests/s.
- **Wikipedia S&P 500 changes:** the CURRENT page dropped the change table; revision `oldid=1329075976` (2025-12-23) has
  388 dated changes. Backward rebuild gives 503-510 members since 2015 (a few missing changes). Tickers are today's
  (rename map needed). Fetch revisions via `https://en.wikipedia.org/w/api.php?action=query&prop=revisions...`.
- **Dead ends (don't retry):** iShares dated holdings CSV (`...1467271812596.ajax?...asOfDate=`) returns the HTML page,
  even in a real browser; its date list holds only 2025-12-31 onward. Wayback CDX query for those CSVs: empty.
- **Raw:** `D:\trading_data\index_membership\raw\` + `_fetch_log.csv` (url, bytes, sha256).

## Market calendar
- **exchange_calendars 4.13.2** (`XNYS`): sessions, early closes. Checked against SPY 1-min bars on 561 days
  (quote snapshots Gate 2). Detect a half day from trades per minute, not volume (after-hours blocks inflate volume).
  Needs the user site-packages: run without `python -I`.

## Binance public data — crypto spot and USD-M perps — P (trades)
- **Get:** `https://data.binance.vision/data/{spot|futures/um}/{daily|monthly}/{aggTrades|trades|klines|metrics|fundingRate|bookTicker}/...`
  Free, no key. Monthly archive for history (daily archive 404s pre-2020); `.CHECKSUM` per zip.
- **Format:** CSV in zip; aggTrades carry `is_buyer_maker` (aggressor side).
- **Clock:** UTC; spot switches **ms → µs on 2025-01-01** (futures stay ms) — detect by magnitude.
- **Traps:** kline close time = interval end − 1 unit → join on OPEN time; bookTicker (only real bid/ask
  history) exists only ~2023-05 → 2024-03 for USD-M; a month can hold 100M+ trades → stream / chunk to
  disk; files silently revised in 2022; LUNA history may splice two coins.
- **Worked example:** `_pull_binance_monthly.py` (chunked monthly aggTrades), `_pull_binance_signed_flow.py`,
  `_pull_binance_metrics.py`, `_pull_binance_perp_klines.py` (hard end bound, for TRAIN/VAL cuts).
- **Holdout:** read `_SEALED_HOLDOUT.md` first — Binance sealed from 2024-08-01.

## SEC EDGAR — filings, XBRL fundamentals, earnings times — P
- **Get:** `https://data.sec.gov/submissions/CIK##########.json`, `/api/xbrl/companyfacts/CIK##########.json`.
  Free; set a User-Agent with contact info (the user's own, approved 2026-11-12; never a made-up one).
- **Clock:** acceptance datetime is the public stamp. A filing after 17:30 ET carries the NEXT business
  day as its filing date.
- **Traps:** keep the EARLIEST filing per fiscal period = as-first-reported; `frames` returns the latest
  filed value (restatements leak); XBRL only from ~2009-11.
- **Worked example:** `_pull_earnings_calendar.py` (8-K Item 2.02 dates + times).

## ALFRED / FRED — macro values and release dates — P
- **Get:** API with `realtime_start`/`realtime_end` or `vintage_dates`; `output_type=4` = initial release
  only. Release dates: `alfred.stlouisfed.org/release/downloaddates?rid=<ID>&ff=txt`. Free key.
- **Clock:** dates only — clock time from the agency calendar (BLS 08:30 ET).
- **Traps:** a default call returns the LATEST revised values (look-ahead); ICE BofA series cut to 3 years
  from 2026-04; SP500 ~10 years; FRED has been unreachable from some hosts (BIS / CBOE used instead).
- **Worked example:** `_pull_macro_calendar.py` (release dates), `_pull_regime_signals.py`.
- **Second source for the Cboe vol indexes (added 2026-11-19, user):** `VIXCLS` (VIX close) and `VXVCLS` (VIX3M
  close), daily, `fred.stlouisfed.org/graph/fredgraph.csv?id=<ID>` (no key). Republished from Cboe: it confirms the
  copy, not the calculation. No VVIX on FRED.

## Other free sources already used
- **BIS policy rates** (`data.bis.org/static/bulk/WS_CBPOL_csv_flat.zip`) — P; step function, ffill is
  PIT-correct. Worked example: `_pull_fx_short_rates.py`.
- **CBOE VIX / VIX3M CSV** (`cdn.cboe.com/api/global/us_indices/daily_prices/{SYM}_History.csv`) — P,
  lag any gating use (VIX-gate postmortem). Worked example: `_pull_regime_signals.py`.
- **ECB / BoJ meeting dates** — P. Worked example: `_pull_cb_calendar.py`.
- **CFTC COT** (dataset `6dca-aqww`) — P; stamp by PUBLICATION date.

## Crypto and alt-data sources (added 2026-10-25, data-skill REAL-04 step 0)

Worked example for every source below unless stated: `finding-alphas_wt_eda02/hunts/2026-09-30_crypto-cost10/pull/`
(branch `claude/crypto-data-availability-cltiy2`; `lib.get()` = retry with 429 back-off). Those pullers ran on 2026-09-30,
so endpoints and formats are seen-working; **but they reduced data on arrival and deleted the raw, and they used Yahoo —
never copy either part** (every-pull rule 2). Depths marked (seen) are first rows in that hunt's `CATALOG.md`; the rest
are (unverified). Two-sided crypto coverage per coin: hunt `coverage_two_sided.csv`, `mt5_depth.csv`.

### Two-sided crypto quotes (target candidates and validators)
- **FTMO MT5 crypto CFDs** — P. Same recipe as the FTMO section above. **Depth (hunt `mt5_depth.csv`):** two-sided ticks from
  **2022-02** for BTC ETH XRP DOGE ADA LTC DOT, from **2025-05** for BNB SOL BCH (the local cache holds a `202110.tkc` for BTC/ETH:
  confirm on export which is right). **Trap:** the server reports M1 bars from **2005-01** for every coin — padding, the coins did
  not exist; never use crypto M1 bars before the first real tick.
- **Dukascopy crypto CFDs** — P / V. Same URL tree as the Dukascopy section, symbols `BTCUSD ETHUSD LTCUSD XRPUSD BCHUSD ADAUSD`.
  **Depth (hunt session notes):** BTC 2017 →, ETH 2018 →, LTC/XRP/BCH 2019 →, ADA 2022 →; **no SOL, DOGE, DOT, BNB** under any name
  tried. Crypto trades weekends: request Sat/Sun too. Rate-limits hard (HTTP 429; block lifted next day): one request at a time,
  back off, never parallel with another Dukascopy pull.
- **BitMEX public quotes** — V only. `https://s3-eu-west-1.amazonaws.com/public.bitmex.com/data/quote/YYYYMMDD.csv.gz`: every best
  bid/ask change, all instruments, one file per UTC day, 2014-11 →. Large: stream to disk, keep the .gz as raw. **Traps:** quarterly
  futures (2014-17) sit 1-4% off spot → never a spot mid; perpetuals match spot 2018-22 (hourly return corr 0.99+, gap 2-15 bp,
  hunt `bitmex_vs_spot.csv`); contracts priced in XBT (ETHXBT, ETHZ17 ...) need the same-hour XBT mid to convert. Worked example
  `p13_bitmex_check.py` (reduces and deletes raw — don't copy that part).
- **Tardis.dev free tier** — V only. `https://datasets.tardis.dev/v1/{exchange}/{quotes|trades|book_snapshot_5}/YYYY/MM/01/{SYM}.csv.gz`
  — **first day of each month only**; Binance spot from 2019-03-30. Binance spot bookTicker carries no exchange stamp →
  `timestamp` is Tardis receipt time (µs UTC). Free tier has a transfer cap: on 429 sleep `retryAfterSeconds`. Worked example
  `p8_quotes.py` (deletes raw — don't copy).
- **Binance USD-M bookTicker** — V. In the Binance archive (above), ~2023-05 → 2024-03 only.

### Crypto trade prints (inputs / validators — never a cost)
- **Binance REST klines** — `https://data-api.binance.vision/api/v3/klines?symbol=&interval=&startTime=&limit=1000` (`api.binance.com`
  and futures REST are geo-blocked (HTTP 451) from cloud hosts). Prefer the monthly archive (with `.CHECKSUM`) for history; REST only
  for the current month. Kline column 9 = taker-BUY base volume.
- **Bitstamp** — `https://www.bitstamp.net/api/v2/ohlc/{pair}/?step=&limit=1000&start=<unix s>`. BTC/USD from 2011-08 (seen). Stamps
  unix s, bar open. **Trap:** 2011-13 has zero-volume flat bars — zero-gap rate near 1.0 there (vendor-synthetic pattern), flag them.
- **Coinbase Exchange** — `https://api.exchange.coinbase.com/products/{BASE-USD}/candles?granularity=&start=&end=` — max 300 candles
  per call, newest first, **columns `[time, low, high, open, close, volume]` (low BEFORE high)**. BTC 2015-07, ETH 2016-05, LTC
  2016-08, BCH 2017-12, XRP 2019-02, ADA/DOGE/DOT/SOL 2021 (seen). **Traps:** walk backwards; empty windows = before listing OR a
  delisting gap (XRP 2021-01 → 2023-07), so stop only after a long empty run; no BNB.
- **Kraken** — not used before. REST `https://api.kraken.com/0/public/Trades?pair=&since=<ns cursor>` pages the full trade history;
  `OHLC` returns only the last 720 bars (unverified) — history must be built from trades or Kraken's downloadable OHLCVT/trade
  files (unverified). Pair names are legacy (`XXBTZUSD`). Role V for 2013-16 BTC/ETH/LTC.
- **Upbit** — `https://api.upbit.com/v1/candles/minutes/60?market=KRW-{BASE}&count=200&to=` (cursor walk backwards). KRW-quoted:
  any premium needs an hourly USDKRW, which no free source here has (daily only). Use `candle_date_time_utc`, never `_kst`.

### Crypto derivatives stats
- **Binance USD-M archive** (`fundingRate`, `metrics`, `premiumIndexKlines`, `klines`) — see the Binance section. `metrics` 5-min from
  ~2020-09 (seen); `create_time` is a STRING in some symbols' files — parse explicitly.
- **Binance options BVOLIndex** — `data.binance.vision/data/option/daily/BVOLIndex/{BTCBVOLUSDT|ETHBVOLUSDT}/` per-second rows,
  `calc_time` in mixed units (ms / µs — detect by magnitude). Big: keep the zips raw, resample in the clean copy. Worked example
  `p2b_bvol.py`.
- **Deribit** — `https://www.deribit.com/api/v2/public/get_volatility_index_data?currency=&start_timestamp=&end_timestamp=&resolution=3600`
  (DVOL, BTC/ETH, from 2021-03) and `.../get_funding_rate_history?instrument_name={BTC|ETH}-PERPETUAL&start_timestamp=&end_timestamp=`
  (from 2019-05; `interest_1h` / `interest_8h` are FRACTIONS; stamp = hour END). Stamps ms UTC. Page by time window (row cap per
  call — unverified size).
- **Hyperliquid** — dropped for REAL-04 (history starts 2023).

### On-chain, DeFi, attention — vendor-processed (rubric C1: state knowability, backfill, vintages)
- **Coin Metrics community** — `https://community-api.coinmetrics.io/v4/catalog-v2/asset-metrics?assets=` then
  `/timeseries/asset-metrics?assets=&metrics=<≤10>&frequency=1d&page_size=10000&next_page_token=`; throttle (~0.7 s). Daily stamp
  = the day's aggregate, knowable after day end (~00-02 UTC next day). **No vintages; exchange-flow metrics rest on address labels
  revised backwards → NOT point-in-time.**
- **blockchain.com charts** — `https://api.blockchain.info/charts/{chart}?timespan=all&format=json`. Long spans may come back
  down-sampled (unverified) — compare point count to days. No vintages.
- **mempool.space** — `https://mempool.space/api/v1/mining/{blocks/fee-rates/all|hashrate/all|difficulty-adjustments/all}`. Unix s;
  fee rates per block GROUP (not per day); difficulty every 2016 blocks (date predictable ahead).
- **DefiLlama** — `https://api.llama.fi/...` (`v2/historicalChainTvl/{chain}`, `overview/{dexs|fees}`, `hacks`) and
  `https://stablecoins.llama.fi/...`. Daily, unix s. **BACKFILLED** (protocols added with history, bugs fixed in place), no
  vintages → conditioning only, never as-of evidence.
- **GDELT DOC 2.0** — `https://api.gdeltproject.org/api/v2/doc/doc?query=&mode={timelinevolraw|timelinetone}&format=json&startdatetime=&enddatetime=`.
  Resolution depends on the span requested — request fixed windows so every row has the same bin. Throttle (≈ 1 call / 5 s,
  unverified). Depth ~2017 (unverified).
- **Hacker News (Algolia)** — `https://hn.algolia.com/api/v1/search_by_date?query=&tags=story&numericFilters=created_at_i>A,created_at_i<B`
  — ≤ 1000 hits per query: window by time until each window is under the cap.
- **SEC EDGAR full-text search** — `https://efts.sec.gov/LATEST/search-index?q=&dateRange=custom&startdt=&enddt=`; User-Agent with
  contact. Counts by FILING date; after-17:30-ET acceptance rule as in the EDGAR section.
- **alternative.me Fear & Greed** — `https://api.alternative.me/fng/?limit=0&format=json`. Daily from 2018-02 (seen). Partly built
  from price → a weak, partly circular input. Revision policy unknown.
- **Wikimedia pageviews** — `https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/{article}/daily/{YYYYMMDD}/{YYYYMMDD}`.
  From 2015-07, UTC day. `user` excludes only KNOWN bots.
- **GFZ Kp** — `https://kp.gfz-potsdam.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt` (fixed-width text, keep the file raw). Recent
  values are preliminary and later replaced by definitive ones (flag column, unverified) → lag to definitive or flag.

### Macro (replacing Yahoo)
- **NY Fed** — `https://markets.newyorkfed.org/api/rates/{secured/sofr|unsecured/effr}/search.json?startDate=&endDate=`; reverse repo
  `/api/rp/reverserepo/propositions/search.json`; SOMA `/api/soma/summary.json`. A rate stamped day D is published the NEXT
  business morning (~08:00 ET) → knowable D+1. SOFR from 2018-04.
- **US Treasury** — par yield curve CSVs `home.treasury.gov/resource-center/data-chart-center/interest-rates/` (1990 →; real 2003 →),
  end-of-day; Daily Treasury Statement (TGA) `api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/accounting/dts/...`,
  published the next business day → knowable D+1; auctions `.../accounting/od/auctions_query`.
- **ECB SDW** — `https://data-api.ecb.europa.eu/service/data/FM/B.U2.EUR.4F.KR.DFR.LEV` (deposit rate; step function, ffill PIT-correct).
- **CFTC TFF** — Socrata `https://publicreporting.cftc.gov/resource/gpe5-46if.json` (Traders in Financial Futures; CME BTC from
  2017-12, ETH 2021). As-of Tuesday, published Friday 15:30 ET → stamp by PUBLICATION.
- **FOMC calendar** — scrape `federalreserve.gov/monetarypolicy/fomccalendars.htm` + `fomchistorical{YYYY}.htm`. Statement 14:00 ET;
  include unscheduled meetings (2020-03).
- **Yahoo replacement map:** VIX / VIX3M / VVIX → CBOE CSV (above); US yields (^IRX ^FVX ^TNX ^TYX) → Treasury curve; FX (EURUSD,
  JPY, CNY, KRW, TRY, ARS, NGN) and dollar index → ALFRED/FRED H.10 daily rates and broad dollar index (noon NY, not an exchange
  close); S&P 500 / Nasdaq-100 / Russell levels → FRED where long enough, else ETF prints; ETFs and equities (SPY QQQ TLT HYG LQD
  GLD SMH ARKK GBTC BITO IBIT COIN MSTR MARA RIOT CLSK HOOD NVDA) → Alpaca SIP (table below; key needed; confirm SIP not IEX);
  gold / oil / silver / copper / gas futures → Dukascopy CFDs (XAU, XAG, WTI/Brent) as V, or dropped; CME BTC=F / ETH=F → Databento
  (paid credit) or dropped; ^MOVE → dropped (ICE, no free source).

## Free sources not yet used (recipes to firm up on first use)
| source | role | get | traps |
|---|---|---|---|
| TrueFX (Integral) | V (FX) | monthly tick CSVs, free account | ms GMT, no volume, no metals (unverified) |
| OANDA v20 | V (FX) | free demo key; candles `price=BA` | dealer quotes; bars ≥ 5 s; daily on 17:00 NY |
| 2nd MT5 broker demo (IC Markets / Pepperstone) | V | same recipe as FTMO MT5 | own server clock — measure; spreads broker-specific |
| Databento ($125 credit) | P (CME futures) | API / batch, `dbn` | OHLCV stamped bar START; bars ≠ settlement (`statistics`); bars only when trades occur |
| NinjaTrader Market Replay | V (futures) | built-in download / export | ~1 yr; bid/ask stamps can be simulated |
| Tardis free samples | V (crypto) | sample links per dataset (paid plans from $350/mo, quarterly) | samples only |
| Bybit / OKX dumps | V (crypto) | public.bybit.com; OKX REST | OKX ~3 months |
| Alpaca free | P (US equities) | **now used — see the Alpaca section above** | free OPTIONS feed is "indicative" — fails |
| IEX HIST | V (US equities) | free pcap | IEX quote ≠ NBBO |
| Alpha Vantage | V (US equities) | free key, 25 calls/day | `adjusted=false`; rate limit returns JSON "Note", not an error |
| DoltHub options | V | free EOD from 2019 | snapshot time unknown |
| Philly Fed real-time set, BLS CES vintage files | P (macro) | free downloads | vintages by date; BLS release calendar `.ics` for 08:30 ET |
| EIA API v2 | P (energy, own first-print archive) | free key, 5,000 rows/request | API = revised values; store ACTUAL release time; EIA spot = Refinitiv assessments |
| FINRA short interest | P | free files | stamp by publication (~7-8 business days after settlement) |

## Never
QuantConnect (ToS bans extraction "by any means"), TradingView (display-only licence), London Strategic
Edge (unnamed upstream, data errors in its issue tracker), HistData (fixed EST, no DST), FXCM candles
(indicative), Stooq (dead), shared copies of paid data (redistribution).
