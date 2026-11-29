# cell_02 — pre-committed decision rule

**Written BEFORE cell_02.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**C1b** — *The forward-return side and the cost side of this hunt exist on the **same** 14,633 hours
that C1 licensed. Every price column's identity (trade print / bid / ask / mid / indicative) and its
knowability time are stated before any return is computed on it.*

## Why it matters to the hypothesis

C1 licensed a sample: 14,633 usable BTC hourly bars. Every number after C1 — the IC, the era split,
the cost gate, the quantile shape — is computed on the intersection of C1's hours with *whatever
hours the price file and the cost file happen to cover*. That intersection is silently smaller and
differently selected, and nothing announces it, because the numbers still print. If the intersection
is a small or era-skewed slice of C1's hours, then C1's verdict does not transfer and every
downstream cell is measuring something C1 never authorised. This cell makes the intersection
explicit before it can be assumed.

The second half is the hygiene gate. `finding-alphas/data-hygiene.md` is explicit: returns come from
the **mid**, never from one side of the book, and spread is a separate, time-varying cost. Before a
single return is computed here I must be able to write the provenance sentence — *"these prices are
[type] from [venue], timestamped [when], knowable at [when]"* — for every column. If I cannot, this
data is not ready to compute a return on, and the hunt stops here regardless of C1.

## Data-hygiene declaration — pre-committed, made from file provenance, not from values

Written from the schemas and the builder source (`x059_hist_spread.py`,
`backtest/costs/spread_source.py`), logged in ACCESS_LOG as `02-pre` schema-only probes.

| column | what it IS | knowable at |
|---|---|---|
| `binance_btcusdt_1m/*.parquet` `open/high/low/close` | **Trade prints.** Binance BTCUSDT perpetual-futures 1-minute klines. `close` = last executed trade in the minute; `high`/`low` = extreme executed trades. **Not quotes. Not a mid.** | end of the minute |
| same file `vol`,`quote`,`n`,`buy_vol`,`sell_vol`,`n_buy`,`n_sell` | executed volume / trade counts / taker-side split | end of the minute |
| `btcusdt_metrics_5m.parquet` `count_long_short_ratio`, `sum_toptrader_long_short_ratio` | exchange-published positioning ratios; stamp treated as the END of the window it describes (convention fixed in `cell_01_rule.md`) | at the stamp; **predictive use lags one full 5-min bar** |
| `btc_hist_halfspread_hourly.parquet` `half_bp` | **An estimate, not a measurement, and not of this venue.** Abdi-Ranaldo (2017) run on Binance hourly OHLC with a 168-bar rolling window, then multiplied by a single constant chosen so the file's LAST 12 MONTHS match a 0.1325 bp round-trip measured on **FTMO's BTCUSD CFD**. | **NOT knowable at its stamp — see below** |

**There is no mid on disk for Binance BTCUSDT perp.** No bid file, no ask file; `data_hygiene.load_mid_panel` cannot be
satisfied and would (correctly) raise. Data-hygiene's "returns come from the MID" therefore cannot be
obeyed literally in this hunt. The only available stand-in is the **trade print**, which the hygiene
table rates as fit for *"intraday with bounce awareness"* — and standing rule 5 says an unknown or
one-sided series must get a **Roll check** to size the embedded spread *before* fine-scale patterns
on it are trusted. That check is part of this cell, and criterion (d) below is where it bites.

**Three defects declared in the shipped cost file, on construction grounds, before any of its
numbers are seen:**

1. **One-bar forward lookahead by construction.** `spread_source._abdi_ranaldo` computes
   `x_t = 4(c_t − eta_t)(c_t − eta_{t+1})` — the `eta.shift(-1)` term means the value stamped at
   hour `t` uses hour `t+1`'s high and low. Its rolling mean inherits this.
2. **A full-sample scale constant.** `x059_hist_spread.py` divides by the median of the series' last
   365 days *of the whole file*, which runs well past 2023-03-19. Every TRAIN value in that file
   carries a multiplier estimated on post-TRAIN data. This is a level-only leak, but it is a leak.
3. **Wrong venue.** After that scaling the series estimates **FTMO's CFD** spread. This hunt trades
   Binance BTCUSDT perp. The two are not the same cost.

**Pre-committed consequence:** `btc_hist_halfspread_hourly.parquet` is **declared unusable as the
cost input for this hunt**, on those three grounds, *regardless of what its coverage or its values
turn out to be*. It is read in this cell for its **coverage census and a level ratio only**, so the
size of the discrepancy is on the record rather than discovered later. The operative cost series for
C9 and everything after is instead:

> **PIT-clean Binance half-spread**: Abdi-Ranaldo on **TRAIN-only** 1m→1h Binance BTCUSDT bars,
> 168-hour trailing window, **unscaled** (so it estimates Binance, the venue actually traded), and
> **lagged by 1 hour** so the `eta.shift(-1)` term cannot reach past the stamp. Warm-up bars are
> read from before 2020-09-01 (backwards in time — inside TRAIN, no split risk).

## Alignment and horizon conventions pre-committed here

- **Entry price** for a metrics stamp `T` is the 1-min **close at `T + 00:05`** — the operational
  reading of `cell_01_rule.md`'s one-5-min-bar lag. The signal is knowable at `T`; the first price
  that could act on it is the close of the following 5-min interval.
- **Exit price** at horizon `H` is the 1-min **close at `T + 00:05 + H`**.
- **Forward return** `r_{T,H} = log(P_{T+5m+H}) − log(P_{T+5m})`, on trade prints, both legs from the
  same series. Never one leg from one side of a book and the other from another.
- **Horizons censused**: `H ∈ {1, 2, 3, 4, 6, 8, 12, 24}` hours — "the next few hours" of the claim,
  bracketed either side.
- **TRAIN bound binds the exit.** `T + 00:05 + H` must be `<= 2023-03-19 23:59`. An hour whose exit
  would land past the bound is **not** read; it is counted as *lost-to-split*, reported separately
  from *lost-to-data-gap*. Reaching past the bound to complete a forward return would be a breach,
  so the right edge of TRAIN simply has no long-horizon observations, and that is the correct answer,
  not a defect to work around.

## Parameters

**No parameter is swept or selected in this cell.** The horizon set is a census grid: coverage is
reported at every one of the eight horizons and **none is chosen**, so there is no headline number
picked from a comparison and no point-in-time selection rule is owed here. The horizon that the hunt
actually uses is selected in C4, which will carry its own PIT rule. The 168-hour spread window and
the 1-hour knowability lag are fixed above from the estimator's own construction, not chosen by
looking at an outcome.

## Tests, named, with their source

1. **Coverage / gap census** — skill-14c Step-2 menu row *"Outliers exist beyond `data_clamp`" →
   gap detection, flag-count summaries*, applied here as its existence twin (14c decomposition-floor
   row 1, *Existence — does the input exist, vary, and have enough usable coverage in our window?*).
   Counts on exactly C1's 14,633 usable hours: entry price present; exit price present at each of
   the eight horizons; PIT-clean half-spread present; shipped `half_bp` present. Losses split into
   *in-TRAIN price gap* vs *lost-to-split at the right edge*, and broken out by C1's four usable
   blocks so an era-skewed loss is visible.
2. **Roll (1984) effective-spread estimator** — `data_hygiene.roll_effective_spread`, i.e.
   `c = sqrt(−cov(Δp_t, Δp_{t−1}))`. **Off the Step-2 menu, so: which claim does it test?** It tests
   whether *trade prints can stand in for the mid we do not have* — data-hygiene standing rule 5. If
   the bounce embedded in hourly trade-print closes is the same size as the returns being predicted,
   then every downstream IC is partly Roll's artifact and the hunt has no clean return side. Run at
   1-min, 5-min, 1-hour sampling so the decay of the bounce with sampling interval is visible.
3. **Level ratio, PIT-clean Binance estimate vs the shipped FTMO-scaled file** — descriptive, one
   number, to size defect (2)+(3) above. Not a decision criterion.

## Decision rule

Let `N = 14,633`, C1's usable BTC hours.

I will consider C1b:

- **SUPPORTED** if ALL of:
  - (a) **>= 95%** of the `N` hours have a valid entry price at `T + 00:05`, AND at the shortest
    horizon `H = 1h` **>= 95%** also have a valid exit price inside TRAIN;
  - (b) **>= 95%** of the `N` hours carry a PIT-clean Binance half-spread value;
  - (c) at the longest horizon `H = 24h`, hours lost to **in-TRAIN price gaps** are **< 1%** of `N`
    (hours lost at the right TRAIN edge are counted separately and are expected, not a failure);
  - (d) the Roll-embedded half-spread on **hourly** trade-print closes is **< 5 bp** — small against
    the tens-of-bp scale of an hourly BTC move, so hourly returns on prints are not mostly bounce.

- **REFUTED** if ANY of:
  - (a) **< 60%** of the `N` hours have a valid entry price, OR
  - (b) **< 60%** carry a PIT-clean half-spread, OR
  - (c) at `H = 24h`, **> 20%** of `N` is lost to **in-TRAIN price gaps**, OR
  - (d) the Roll-embedded half-spread on hourly closes is **>= 25 bp** — bounce comparable to the
    whole hourly return scale, meaning there is no clean return side to test the claim on.

- **INCONCLUSIVE** if any criterion lands between its supported and refuted band without tripping a
  refuted trigger (e.g. 60-95% entry-price coverage, or Roll hourly half-spread in [5, 25) bp).

## What I expect

I expect (a) and (b) to clear easily: Binance klines are continuous and the metrics gap is in the
*metrics*, not the prices, so C1's holes should cost no forward returns at all. I expect the only
real attrition to be at the **right TRAIN edge** — at `H = 24h`, roughly one day of hours at the end
of the 2022-12 → 2023-03 block, on the order of 24 hours out of 14,633, i.e. ~0.2%. If that is what
happens, the interesting statement is the negative one: the surviving sample is essentially all of
C1's, and the loss is one contiguous slice at the very end of the last block — which is a mild era
skew that C19 should be told about but is far too small to matter here.

The thing I am least sure of is (d). BTC perp at 1-minute sampling is a market where bounce is
genuinely visible, and I would not be surprised to see a Roll estimate of several bp at 1-min. What
matters is whether it has decayed by hourly sampling. If it has not — if hourly closes still carry a
double-digit-bp bounce — then the honest reading is that the whole hunt is being run on a return
series whose short-horizon structure is partly quote mechanics, and C4's IC would be suspect before
it is computed. That is the outcome that would actually hurt, and it is why (d) is in the rule.
