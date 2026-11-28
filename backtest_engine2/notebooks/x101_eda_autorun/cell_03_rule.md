# cell_03 — pre-committed decision rule

**Written BEFORE cell_03.py was written or run. Never edited after seeing the result.**

**This supersedes cell_02's COST half only.** `cell_02.py` / `cell_02_rule.md` stay on disk untouched
as the superseded attempt. The **return half of cell_02 stands and is re-used, not re-decided** —
its numbers are cited below and criteria (a), (c) and (d) are **not re-run as decisions**.

---

## Sub-claim under test

**C1b** (unchanged text, from `cell_02_rule.md`) — *The forward-return side and the cost side of this
hunt exist on the **same** 14,633 hours that C1 licensed. Every price column's identity (trade print /
bid / ask / mid / indicative) and its knowability time are stated before any return or any cost is
computed on it.*

The decomposition (C1..C19, fixed in ATTEMPTS row 2) is **unchanged**. This is a re-run of one cell,
not a re-decomposition, so the skill-14c decomposition floor is not re-walked here.

## Why cell_02's cost half is being redone

`cell_02` answered the cost half by hand-rolling Abdi-Ranaldo inside the cell and running it on
**hourly crypto bars**. Three defects, all mine:

1. **PROTOCOL §7 violation.** The engine already ships the estimator —
   `backtest.costs.spread_source.estimate(...)` — alongside `from_bidask` and the `RealizedSpread`
   cost model. Re-implementing an engine primitive forks the methodology even when the arithmetic
   is right.
2. **`skills/04-costs.md` §4b was not read.** It is the authority on spread and it says the ESTIMATED
   route is *"daily only — there is no accurate intraday spread estimate"*, and that **real quotes are
   available for crypto**. cell_02 took the estimated route, at hourly, on crypto. The skill predicts
   that failure in advance; cell_02b then measured it (38.52% positive, 99.78% of the rest exact
   clipped zeros, survivors at 599x the one-tick floor).
3. **§4b marks the measured-vs-estimated choice MANDATORY and it was taken silently.** It is surfaced
   in full below.

**What cell_02 got right and is KEPT:** the three declared construction defects in
`btc_hist_halfspread_hourly.parquet` — (i) `spread_source.py:58` stamps `eta.shift(-1)` at `t`, a
one-bar forward lookahead; (ii) `x059_hist_spread.py:45-47` scales the whole history by a median of
the file's last 365 days, which run to 2026, so every TRAIN value carries a post-TRAIN multiplier;
(iii) its docstring targets **FTMO's BTCUSD CFD**, not Binance perp. That file remains **declared
unusable as this hunt's cost input**, on construction grounds, and cell_03 does not open it.

---

## MANDATORY DECISION (skills/04-costs.md §4b) — measured vs estimated half-spread

The instrument is **Binance BTCUSDT perpetual futures**, hourly, TRAIN 2017-08-18 -> 2023-03-19.

| route | engine call | pros | cons **as they actually apply here** |
|---|---|---|---|
| **1. MEASURED** | `spread_source.from_bidask(bid, ask)` | Exact, true point-in-time; captures real vol flares and venue stress — the thing a constant cannot. §4b says crypto **has** real quotes, so this is the route the skill points at. | **No BTC bid/ask on disk intersects TRAIN.** The only BTC quote file is `ftmo_btcusd_1m_clockfixed.parquet`, span 2025-08-14 -> 2026-08-20 (logged, metadata only) — wholly post-TRAIN; `ftmo_crypto_1s/` is 2025-08 -> 2026-08, likewise. Getting TRAIN quotes is a **download**: Dukascopy BTCUSD (~2,000 day-files x BID+ASK; a retail **CFD** feed measured **3-7x wider than FTMO** on US500 per #029f/g, so a *conservative proxy* and never a measurement of Binance; and the banked decoder must be used — a prior ad-hoc decode was broken), or Binance's own `bookTicker` archive (right venue, official, free, but a very large fetch). Neither is a single-cell job. |
| **2. ESTIMATED** | `spread_source.estimate(high, low, close, open_, method=...)` | Runs off the OHLC already on disk; no feed needed. | §4b: **daily only**, *"there is no accurate intraday spread estimate"*. This hunt is hourly. cell_02/02b already ran it at hourly and measured the predicted failure. Re-running a known-failed method on the same bars would be a second look at the same question with no new information. |

### The call I am taking, and why

**Neither, for the operative number — and I state that as a third position §4b's table does not
cover, rather than pretending it is one of the two.**

The reason is that on a **perpetual future**, the half-spread is not the cost that decides anything.
Two legs dominate it and **neither is an estimate — both are published schedules**:

- the **Binance USD-M perpetual taker fee**, a fee schedule, ~4-5 bp per side; and
- the **funding rate**, published every 8 hours, exact, and **on disk covering TRAIN in full**
  (`btcusdt_funding_8h.parquet`, 2020-01-01 -> 2026-07-31; sliced at read).

The repo has already seen this shape: `alpha_log_provided.md` line 320 decomposes the FTMO BTC CFD
round trip as **commission 55% / swap 44% / spread 1%**.

So cell_03 **brackets** the spread from TRAIN data instead of estimating it, and lets the bracket
decide whether the missing quote feed is on C1b's critical path at all:

- **lower bound** — one tick. The full spread cannot be tighter than the price grid.
- **upper bound** — for each hour, over its 60 one-minute bars, keep minutes with `n_buy >= K` **and**
  `n_sell >= K` (both sides of the book demonstrably traded, so the minute's `high` is at or above
  some ask and its `low` at or below some bid, hence `high - low >= spread` at some instant in that
  minute); take `min(high - low)` across those minutes. That is a genuine upper bound on the
  **tightest** spread prevailing in the hour.

**Limitation stated in advance, not after:** this bounds the hour's spread *floor*. A spread flare
inside an hour is **not** bounded by it. That residual is exactly what a measured quote feed would
resolve, and it is why the Dukascopy / `bookTicker` pull stays on the record as the follow-up even
if this cell clears.

If the bracket is second-order against the fee, the absent quote feed cannot change the cost order of
magnitude and C1b's cost half is answerable without it. If it is not second-order, C1b is
**INCONCLUSIVE until that data is pulled** — and that is a legitimate answer, pre-committed here.

---

## Engine primitives — used, and one declared gap

Used, not re-implemented: `backtest.costs.Commission`, `Spread`, `CompositeCostModel`,
`spread_source.from_bidask` / `.estimate` (referenced for the fork; `from_bidask` is *shown to be
unsatisfiable* on TRAIN rather than substituted for).

**Declared gap — funding.** The engine's carry primitive is `backtest.costs.Swap(swap_long,
swap_short, trading_days)`: signed, per-side, annual %/yr, and **constant in time**. Perp funding is
signed and per-side (the right shape) but **time-varying** (the wrong shape). Per the runner's
standing rule, the three options are:

1. **use the closest existing primitive** — `Swap` at the TRAIN-median annualised funding rate, and
   report the full time-variation alongside so the loss from constancy is visible;
2. **extend separately** — a time-varying funding `CostModel`; a Stage-3 engine job, not EDA;
3. **drop the funding leg** — not acceptable: it is ~44% of the round trip on the CFD analogue.

**I take (1).** C1b asks whether a cost *exists* on these hours, not how to charge it bar-by-bar; the
bar-by-bar representation is Stage 3's problem and option (2) is named there.

---

## Data-hygiene declaration — from provenance, before any value is used

| column | what it IS | knowable at |
|---|---|---|
| `binance_btcusdt_1m/*.parquet` `open/high/low/close` | **Trade prints.** Binance BTCUSDT **perpetual** 1-min klines. `close` = last executed trade in the minute; `high`/`low` = extreme executed trades. **Not quotes, not a mid.** | end of the minute |
| same file `n`, `n_buy`, `n_sell` | executed trade counts, split by taker aggressor side | end of the minute |
| `btcusdt_metrics_5m.parquet` `count_long_short_ratio`, `sum_toptrader_long_short_ratio` | exchange-published positioning ratios; stamp = END of the window it describes (convention fixed in `cell_01_rule.md`) | at the stamp; predictive use lags one full 5-min bar |
| `btcusdt_funding_8h.parquet` `funding` | **The realised 8-hourly funding rate** settled by Binance on BTCUSDT perp. A published settlement, not an estimate. Fraction of notional, paid by longs to shorts when positive. | **at the stamp, not before.** The rate is settled at the stamp; a predicted rate ticks intrabar. PIT-safe use therefore takes the **previous** settled rate as the forecast — both are reported. |
| **Binance USD-M perp taker fee** | a **published fee schedule**, not data and not an estimate. Entered as a **band, 4-5 bp per side** (~4 bp for most of TRAIN, ~5 bp later). Cross-checked against the repo's own prior use, `cell_19_costs_crypto.py:7` `Commission(bps=5)  # ~5 bp/side (Binance VIP-ish)`. | known in advance, for every hour, by construction |
| `ftmo_btcusd_1m_clockfixed.parquet` `bid/ask/mid` | real broker quotes — **but 2025-08-14 -> 2026-08-20, wholly POST-TRAIN.** | **not opened.** Only its metadata date range is read, to settle the fork. |
| `btc_hist_halfspread_hourly.parquet` | the shipped artifact; three construction defects above. | **not opened by cell_03 at all.** |

**There is still no mid on disk for Binance perp inside TRAIN.** Returns therefore remain on trade
prints, both legs from the same series — cell_02's criterion (d) Roll check already sized that
substitution (no bounce detectable at 1-min or hourly, `autocov >= 0`; 5.407 bp at 5-min) and that
result is **re-used, not re-decided**.

## Return side — RE-USED from cell_02, cited, not recomputed as a decision

- entry print at `T+00:05` present on **99.83%** of the 14,633 hours
- `H = 1h` forward return complete inside TRAIN on **99.76%**
- `H = 24h` on **99.49%**; in-TRAIN venue gaps cost 34-50 h at every horizon, the TRAIN bound 1-24 h
- Roll embedded half-spread: **no bounce detectable at 1-min or 1-hour** (autocovariance >= 0);
  5.407 bp at 5-min

cell_03 re-derives forward returns **only to get the return SCALE for the cost-sanity comparison**,
and prints the coverage table as a reproduction check. **That is not a re-decision** — criteria (a),
(c) and (d) are settled by cell_02 and carry over as-is.

---

## Parameters — swept, reported in full, none selected

| parameter | values tried | how the headline is formed |
|---|---|---|
| busy-minute threshold `K` | **5, 10, 25, 50, 100** (`n_buy >= K` **and** `n_sell >= K`) | **MAX across the grid** — the most conservative bound. A fixed aggregation stated in advance, **not a selection**, so no PIT rule is owed. Every K's number is printed. |
| horizon `H` (hours) | **1, 2, 3, 4, 6, 8, 12, 24** | census grid, as cell_02. **None is selected.** Every horizon's number is printed. |
| taker fee | **4 and 5 bp per side** | **both endpoints carried through as a band.** No single value chosen. |
| aggregation of the per-hour spread bound across hours | median / p90 / **p99** | **p99 fixed in advance** as the criterion input (worst 1% of hours drive it); median and p90 printed as context. |

**No parameter in this cell is chosen by looking at an outcome, so no point-in-time selection
mechanism is owed.** If any of the above turns out to need selecting, that is C4's job and C4 carries
its own PIT rule.

---

## Tests, named, with their source

1. **Cost-side coverage / gap census** — skill-14c Step-2 menu row *"Outliers exist beyond
   `data_clamp`" -> gap detection, flag-count summaries*, used as its existence twin (14c
   decomposition-floor row 1, *Existence*). Counted on exactly C1's 14,633 hours, per leg: fee,
   funding, spread bound. Losses split into *in-TRAIN gap* vs *lost-to-split at the right edge*.
2. **Measured-route availability audit** — **off-menu.** Which claim does it test? §4b's assertion
   that *"real quotes are available for crypto"*, against **our** disk and **our** window. Every BTC
   bid/ask file is listed with its date range and its intersection with TRAIN. This is the evidence
   the mandatory fork is decided on, so it must be a computed fact, not an assertion.
3. **Tick-size / busy-minute spread bracket** — **off-menu.** Which claim does it test? Whether the
   *un-measured* half-spread can move the cost order of magnitude. If it cannot, C1b's cost half is
   answerable from published schedules alone; if it can, C1b is blocked on a data pull.
4. **Funding census and magnitude** — the exact published leg, coverage on C1's hours and cost in bp
   per horizon, both realised (ex-post) and lag-1 (PIT-safe).
5. **Cost sanity** (runner's standing rule) — round-trip cost against the forward-return standard
   deviation at every censused horizon. Context for the hurdle, **not** an edge claim: no edge has
   been estimated yet (that is C4).

---

## Decision rule — the COST half of C1b

Let `N = 14,633`, C1's usable BTC hours. Let `FEE_RT_LO = 2 x 4 = 8 bp` (the *lower* end of the
round-trip taker-fee band — using the low end makes the spread comparison **harder** to pass).

I will consider C1b:

- **SUPPORTED** if ALL of:
  - **(e) fee leg** — a published per-side taker fee is defined on **100%** of the `N` hours by
    construction (no data dependency). *Definitional; recorded, not discriminating.*
  - **(f) funding leg** — **>= 95%** of the `N` hours have every 8-hourly funding stamp that their
    24 h hold crosses present in the TRAIN-sliced funding file. Hours whose 24 h exit crosses the
    TRAIN bound are counted **separately** as lost-to-split and are **not** failures.
  - **(g) spread leg** — the conservative round-trip spread bound
    (`2 x max_over_K( p99_over_hours( per-hour min busy-minute range / 2 ) )`) is
    **<= 20% of `FEE_RT_LO`**, i.e. **<= 1.6 bp round trip**, AND that bound is computable on
    **>= 95%** of the `N` hours.

- **REFUTED** if ANY of:
  - **(f')** funding coverage **< 60%** of `N`; OR
  - **(g')** the round-trip spread bound is **>= 100% of `FEE_RT_LO`** (i.e. **>= 8 bp**) — spread is
    first-order **and** unmeasured, so the cost side genuinely does not exist on these hours; OR
  - **(g'')** the spread bound is computable on **< 60%** of `N`.

- **INCONCLUSIVE** otherwise — and specifically if the round-trip spread bound lands in
  **(1.6 bp, 8 bp)**, i.e. between 20% and 100% of `FEE_RT_LO`. In that band the missing quote feed
  is genuinely on the critical path, and the honest answer is that **C1b cannot be settled until
  Dukascopy BTCUSD or Binance `bookTicker` is pulled** — not that it passes and not that it fails.

**Net C1b verdict** = the cost half above **combined with** cell_02's return half, which already
cleared (a) 99.83% / 99.76%, (c) 0.34% in-TRAIN gap loss at 24 h, (d) no bounce at hourly. So the
net verdict is decided by (e)/(f)/(g) alone.

---

## What I expect

I expect **(e)** and **(f)** to clear trivially — a fee schedule is defined everywhere by
construction, and the funding file has 7,212 stamps over 2,404 days, which is exactly 3/day with no
holes, so its coverage of C1's 2020-09 -> 2023-03 span should be ~100%.

**(g)** is the one that decides this cell. My prior: BTCUSDT perp has a 0.1 USDT tick, so one tick at
a $30k price is **0.033 bp** full spread, and this is among the deepest books in crypto — I expect
the busy-minute bound to land within a small multiple of one tick, giving a round-trip spread of
order **0.1 bp against an 8 bp fee, roughly 1%**. If that is what happens, the finding worth stating
is the *negative* one: **cell_02 spent its entire cost budget estimating a quantity that is ~1% of
the cost**, while the 99% — the fee schedule and the funding — needed no estimator at all and one of
them was sitting on disk unread. That is the real defect, and it is larger than the PROTOCOL §7
violation that prompted this re-run.

What would genuinely surprise me is the bound coming back **wide** — tens of bp. That would mean
either the tick inference is wrong, or busy minutes on this venue routinely span a wide book, and in
either case the right answer is INCONCLUSIVE and a quote pull, not a cleverer estimator.

I am **least** sure about the funding *magnitude*, not its coverage. At a typical 0.01% per 8 h,
funding is ~1 bp per stamp and a 24 h hold crosses three — **~3 bp, comparable to a single side of
the taker fee**. If that lands, funding is not a rounding error on this hunt and any later cost gate
that omits it is wrong by roughly a third. That is a finding this cell should surface even though
C1b's verdict does not turn on it.
