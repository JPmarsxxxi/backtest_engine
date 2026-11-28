# cell_04 — pre-committed decision rule

**Written BEFORE cell_04.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**C19** — *The usable hours are not a biased sample of market states created by the archive blackout.*

Falsifiable by: distribution of realised vol, |return| and trend sign in **usable** vs **unusable**
TRAIN hours.

## Why it matters to the hypothesis

The blackout is not random. C1 showed the top-trader leg is blank for essentially all of 2022, and
the metrics archive does not begin until 2020-09 — so the 14,633 usable hours are concentrated in
2020-09→2022-01 (11,667 bars) and 2022-12→2023-03 (2,289 bars), straddling but largely excluding the
only bear market in the window. If those hours differ systematically in volatility or trend
direction from the hours the archive does not cover, then **every pooled number downstream is
silently conditioned on a defect that is correlated with regime**, and C6's era test inherits the
confound: its "eras" are not a partition of TRAIN, they are a partition of whatever the archive
happened to record.

Nothing about the mechanism dies if C19 fails. What dies is the *generality* of every later number —
C4's pooled IC would be an IC conditional on a market state, not an IC on BTC hourly bars. C19's job
is to say what the sample is conditioned on, so C4 and C6 are forced to say it too.

## The three sets compared (fixed here, before running)

The comparison must not confuse two different kinds of "unusable", because they carry different
confounds:

| set | definition | what it is |
|---|---|---|
| **U** | hours in C1's usable index (both legs present and > 0), with price present | the sample every later cell actually uses |
| **B** | hours on the hourly grid inside **2020-09-01 → 2023-03-19** (the archive era), price present, **not** in U | the BLACKOUT — the archive existed and did not record these hours |
| **P** | hours inside **2017-08-18 → 2020-08-31**, price present | PRE-ARCHIVE — not a blackout, an epoch that predates the dataset |

**PRIMARY comparison: U vs B.** This is the blackout confound proper, and both sides sit inside one
contiguous 2.5-year window on one instrument, so an instrument or venue change cannot explain a
difference.

**SECONDARY comparison: U vs (B ∪ P)** — "all TRAIN hours the hunt does not see". Reported because
generality claims are about TRAIN, not about the archive era. It carries the instrument caveat
below and **cannot on its own trigger the REFUTED branch**; it can only widen the narrative.

## What the price columns ARE (data-hygiene / PROTOCOL §6)

| column | what it is | knowable at |
|---|---|---|
| `binance_btcusdt_1m/*.parquet` `open/high/low/close` | **Trade prints.** 1-minute klines from Binance for BTCUSDT. `close` = last executed trade in the minute; `high`/`low` = extreme executed trades. **Not quotes. Not a mid.** | end of the minute |
| `ts` | kline OPEN time (asserted in-cell: first row of a day == 00:00, last == 23:59) | end of that minute |
| `btcusdt_metrics_5m` `count_long_short_ratio`, `sum_toptrader_long_short_ratio` | exchange-published positioning ratios, stamp treated as END of the window (convention fixed in `cell_01_rule.md`) | at the stamp |

**Mid is not available and the engine primitive for it refuses to run.** `data_hygiene.load_mid_panel`
requires `btcusdt_bid_1m.parquet` + `btcusdt_ask_1m.parquet` on disk and raises when either is
missing; cell_03 established that **zero BTC bid/ask sources intersect TRAIN**. So every return and
every volatility number in this cell is computed on **trade prints**, which alternate between the
bid and the ask side and therefore carry Roll (1984) bounce. Stated consequence, pre-committed:
bounce inflates the *level* of realised vol on both sides of the comparison by the same estimator,
so it biases the level and **not the U-vs-B contrast**, which is the only thing this cell decides on.
No return in this cell is computed on one side of a book, because no book side exists to compute on.

**Instrument-identity caveat, surfaced not resolved.** A metadata-only probe (logged) found this
archive's first day-file is **2017-08-17 with 1,440 rows on 2018-06-01** — Binance USDT-M BTCUSDT
*perpetual* did not list until 2019-09-08, so the early era of this archive **cannot be the perp**
and is almost certainly BTCUSDT **spot** (2017-08-17 is spot's first kline, to the day). Earlier
cells in this run labelled the file "perp"; that label is unverified for the pre-2019-09 era. This
touches only set **P**. The primary U-vs-B comparison is unaffected. A **stitch diagnostic** (daily
median trade count `n` and daily volume around 2019-09-08 ± 30d) is run as a **caveat check that
cannot change C19's verdict**, pre-declared here, exactly as cell_02b's tick check was.

## Metrics compared (fixed here)

Per hour `h`, all from the 1-min klines:

1. **Realised vol** — standard deviation of the within-hour 1-min log returns, in bp. Contemporaneous
   with `h` by construction: C19 asks *which market states the usable hours occupy*, and a state is
   contemporaneous. This is a **descriptive comparison, never a predictor**, so contemporaneity is
   not lookahead. The lagged twin (hour `h−1`'s vol) is reported alongside so that nothing in the
   comparison rests on within-hour information.
2. **|hourly return|** — `|log(close_h / close_{h−1})|` in bp. Same reasoning. Requires hour `h−1`
   present.
3. **Trend sign** — `sign(close_{h−1} − close_{h−1−L})`, i.e. built **entirely from closes at or
   before the start of hour `h`**. This is a regime variable and is lagged, per the no-lookahead
   rule. Hours without `L+1` hours of history are dropped from the trend test and counted.

**Validity filter, fixed a priori, not swept:** an hour needs **≥ 30 of its 60 minutes present** for
a vol estimate (an sd on fewer than 30 returns is noise). Hours failing it are counted and excluded
from the vol comparison only.

## Parameters

**One grid: the trend lookback `L ∈ {6, 24, 72, 168, 720}` hours.** Everything else (the vol
estimator, the return definition, the 30-minute validity floor, the set boundaries, the split bound)
is fixed above by definition, before running, and none is chosen by looking at an outcome.

Per the runner's parameter rule, all four items:

1. **The full sweep is reported** — every `L`, its `share_long(U)`, `share_long(B)`, `share_long(P)`,
   and the gap in pp. No row is hidden and no row is a headline on its own.
2. **A point-in-time selection mechanism is NOT constructible here, and I say so plainly.** A PIT
   rule picks a parameter using only past data *in order to use it forward*. Nothing forward is being
   used: `L` does not enter a signal, a position, or a return in this cell — it only labels which
   trend regime an hour sat in for a descriptive census. There is no objective function for a
   selector to expand-window over, so any "PIT rule" I wrote would be theatre.
3. Consequently there is **no chosen-value series** to show.
4. Consequently there is **no headline number from a selected `L`.** The decision input is instead a
   **pre-committed aggregation over the whole grid — the worst case, `max_L |Δ share_long|`** — which
   is conservative (it can only make C19 easier to refute) and involves no selection on outcome.

## Tests, and where they come from

**Skill 14c Step-2 menu row, cited verbatim:** *"Distribution differs between groups → KS test,
Mann-Whitney, Welch's t"*. That is exactly this claim's type — two groups of hours, one distribution
per group, per metric.

- **Mann-Whitney U** (`scipy.stats.mannwhitneyu`) on realised vol and on |hourly return|, U vs B and
  U vs (B∪P). The **effect size is the decision input**, not the p-value: probability of superiority
  `A = U / (n_U · n_other)`, and Cliff's delta `= 2A − 1`.
- **Two-sample KS** (`scipy.stats.ks_2samp`) on the same pairs — reported as shape context.
- **Welch's t** (`scipy.stats.ttest_ind(equal_var=False)`) on `log(vol)` — reported as context.
- **Two-proportion comparison of trend-long share** across the `L` grid. This is the one **off-menu**
  tool: the menu row above assumes a continuous variable and trend sign is binary, so the same
  "distribution differs between groups" claim is tested with a normal-approximation two-proportion z
  plus the raw percentage-point gap, which is the effect size that matters.
- **Calendar composition census** — share of each set by year — as the descriptive backing for
  whatever the effect sizes say. Not a test, not a decision input.

**p-values are explicitly NOT the decision input.** `n_U ≈ 14.6k` and `n_B ≈ 7k`, so KS and
Mann-Whitney will reject at machine precision on differences far too small to matter. Deciding on
p-values here would guarantee a REFUTED verdict regardless of the data, which is why the rule below
is written entirely in effect sizes.

## Decision rule

Evaluated on the **PRIMARY** comparison (U vs B).

I will consider C19:

- **SUPPORTED** (the usable hours are *not* a biased sample) if **ALL** of:
  - (a) `|A_vol − 0.5| ≤ 0.05`, AND
  - (b) `|A_absret − 0.5| ≤ 0.05`, AND
  - (c) `max over L of |share_long(U) − share_long(B)| ≤ 5 pp`.

- **REFUTED** (the usable hours ARE a biased sample) if **ANY** of:
  - (a) `|A_vol − 0.5| ≥ 0.10`, OR
  - (b) `|A_absret − 0.5| ≥ 0.10`, OR
  - (c) `max over L of |share_long(U) − share_long(B)| ≥ 10 pp`.

- **INCONCLUSIVE** if the numbers land between the two bands on every criterion without tripping a
  REFUTED trigger (e.g. every `|A − 0.5|` in `(0.05, 0.10)` and the trend gap in `(5, 10)` pp).

`|A − 0.5| = 0.10` is Cliff's delta `0.20` — the conventional small/medium boundary, and the point at
which a randomly chosen usable hour beats a randomly chosen blackout hour 60:40. A 10 pp swing in
the share of up-trending hours is likewise the point where a "BTC hourly" statement stops being one.

## Consequence, pre-committed before the result is known

Whichever branch fires, this cell writes the sentence that C4 and C6 must carry:

- **If SUPPORTED** — C4 may state its IC as an IC on BTC hourly bars, and C6's eras are a fair read
  of TRAIN within the archive era.
- **If REFUTED** — C4's pooled IC must be stated as *"IC conditional on the market states the metrics
  archive happened to record"*, and C6's era test must be read knowing its era boundaries are
  **coverage boundaries, not regime boundaries**: the missing era is not a period where the effect
  was weak, it is a period that was never measured, and no decay/no-decay reading of C6 can
  distinguish those two.
- Either way, **C19 does not kill anything.** Finding a difference tells us what the sample is
  conditioned on. It is a scope statement, not a verdict on the mechanism.

## What I expect

I expect REFUTED, on criterion (c) first. 2022 is the only bear market in TRAIN and is almost
entirely blackout, so the up-trend share of U should exceed that of B by well more than 10 pp at the
longer lookbacks. Vol is less obvious: 2022's bear was high-vol, but so was 2021's bull top, and
2020-09→2020-12 was calm — the two could partly cancel, so I would not be surprised to see
`|A_vol − 0.5|` land in the inconclusive band while trend sign refutes outright. If instead
everything lands inside the supported band, that is the genuinely good news: the blackout would then
be closer to missing-at-random than the calendar suggests.

## Engine primitives — the gap, stated

- `data_hygiene.load_mid_panel` is the engine's primitive for prices, and it **raises by design**
  when both quote sides are not on disk. BTC has no TRAIN quote sides (cell_03). Options were:
  (1) use the closest existing primitive — the per-day kline glob idiom used by `x099` cell_01/02/03,
  `x043*`, `x044`, `x046`-`x063` and by cell_02/cell_03 of this run; (2) extend `data_hygiene` with a
  kline loader; (3) drop the sub-claim. **Option (1) is taken** — the same code path as every prior
  cell in this run, so C19's price panel is the panel the rest of the run already uses.
- There is **no engine primitive for two-group distribution comparison**. Skill 14c's own tool list
  names `scipy.stats` as the sanctioned library for exactly this ("KS, Mann-Whitney, t-tests"), so
  scipy is used directly and nothing is hand-rolled.
