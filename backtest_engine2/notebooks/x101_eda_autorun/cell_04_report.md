### Step 1b — EDA: sub-claim C19 (cell 04)

**What this step will do:**
- Read `skills/14c-eda.md` (done), `data-hygiene.md` PROTOCOL §6, and audit `data_hygiene.py` for a usable engine primitive before writing any loader.
- Log every load to `ACCESS_LOG.md` before it happens, including metadata-only probes.
- Write `cell_04_rule.md` — sub-claim C19, the named test (14c menu row *"Distribution differs between groups → KS test, Mann-Whitney, Welch's t"*), the effect-size decision rule with all three branches, and the parameter statement — **before `cell_04.py` exists**.
- Build the hourly TRAIN panel from `data/binance_btcusdt_1m/` and partition it into three sets: **U** = C1's 14,633 usable hours, **B** = archive-era blackout hours (2020-09-01 → 2023-03-19, price present, metrics missing), **P** = pre-archive TRAIN hours (2017-08-18 → 2020-08-31).
- Compare U against B (primary) and against B∪P (secondary) on realised vol, |hourly return| and lagged trend sign; report probability-of-superiority effect sizes, not p-values, as the decision input.
- Report the trend-lookback grid in full with no value selected, and state plainly whether a point-in-time selection rule is constructible.
- Append the attempt to `ATTEMPTS.md`; end the cell with a `cellplot` figure; save the full report to `cell_04_report.md`.

**Inputs it needs:** `data/btcusdt_metrics_5m.parquet` (TRAIN slice, to rebuild C1's usable-hour index); `data/binance_btcusdt_1m/*.parquet` day-files selected by filename inside TRAIN; `skills/14c-eda.md`; `data_hygiene.py`; prior rule files for the fixed definitions.

**What it will produce:** a verdict on C19 against the pre-committed rule, the three-way partition census, effect sizes per metric, the full trend-lookback sweep, one saved plot, and an explicit written consequence for C4 and C6.

---

## Verdict

**C19 is REFUTED.** The usable hours *are* a biased sample of market states. Two of the three
pre-committed criteria trip the refute line; the third lands in the middle band.

| criterion (pre-committed in `cell_04_rule.md`) | value | supported ≤ | refuted ≥ | reading |
|---|---|---|---|---|
| (a) `\|A_vol − 0.5\|` | **0.1091** | 0.05 | 0.10 | **REFUTES** |
| (b) `\|A_absret − 0.5\|` | 0.0535 | 0.05 | 0.10 | middle band |
| (c) `max_L \|share_long(U) − share_long(B)\|` | **25.78 pp** (at L = 720 h) | 5 pp | 10 pp | **REFUTES** |

`A` is the Mann-Whitney probability of superiority — the chance a randomly drawn usable hour exceeds
a randomly drawn blackout hour. `A = 0.6091` on volatility means 61:39, not 50:50.

**This kills nothing.** C19 was never a test of the mechanism. It is a scope statement, and the scope
statement is now mandatory for C4 and C6.

## Files written

- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_04_rule.md` (written before `cell_04.py` existed)
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_04.py`
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\plots\cell_04_c19_usable_hours_are_a_conditioned_sample.png`
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\ACCESS_LOG.md` (4 pre-rows + 2 load rows)
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\ATTEMPTS.md` (rows 8 and 9)
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\x101_eda_autorun.ipynb` (now 5 cells)

## The partition

48,960 hours on the TRAIN hourly grid; 48,830 (99.73%) carry a price print.

| set | hours | share | span |
|---|---|---|---|
| **U** — usable (C1's index, price present) | 14,613 | 29.85% | 2020-09-01 00:00 → 2023-03-19 23:00 |
| **B** — archive-era blackout | 7,687 | 15.70% | 2021-01-20 01:00 → 2022-12-14 14:00 |
| **P** — pre-archive | 26,530 | 54.19% | 2017-08-18 00:00 → 2020-08-31 23:00 |

20 of C1's 14,633 hours have no price print and are excluded from U (consistent with cell_02's
99.83% entry coverage). Of B's 7,687 hours, only **12 have no archive row at all** — the other
**7,675 have a row with a missing or non-positive leg.** The blackout is a *column* failure, not a
file failure: the archive kept writing rows through 2022 and left the top-trader field empty.

Hours by calendar year:

| year | U (usable) | B (blackout) | P (pre-archive) |
|---|---|---|---|
| 2017 | 0 | 0 | 3,257 |
| 2018 | 0 | 0 | 8,698 |
| 2019 | 0 | 0 | 8,731 |
| 2020 | 2,922 | 0 | 5,844 |
| 2021 | 8,701 | 45 | 0 |
| 2022 | 1,118 | 7,642 | 0 |
| 2023 | 1,872 | 0 | 0 |

**99.41% of all blackout hours fall in 2022** — TRAIN's only bear market. **59.5% of usable hours
fall in 2021** — TRAIN's blow-off top. The archive did not sample TRAIN; it split it into a bull
half it recorded and a bear half it did not.

## Continuous metrics — the numbers

Effect size decides. p-values are printed and are meaningless at this n, which is why the rule file
excluded them as decision inputs before the run.

| comparison | metric | n_x | n_y | median x | median y | ratio | **A** | Cliff's δ | KS D | MW p |
|---|---|---|---|---|---|---|---|---|---|---|
| **PRIMARY U vs B** | realised vol (bp/h) | 14,610 | 7,687 | 7.80 | 6.21 | 1.254× | **0.6091** | +0.2182 | 0.1690 | 1.65e-158 |
| **PRIMARY U vs B** | \|hourly return\| (bp) | 14,604 | 7,687 | 33.10 | 26.54 | 1.247× | 0.5535 | +0.1070 | 0.0887 | 1.70e-39 |
| SECONDARY U vs B∪P | realised vol (bp/h) | 14,610 | 34,044 | 7.80 | 6.96 | 1.121× | 0.5276 | +0.0552 | 0.0933 | 3.88e-22 |
| SECONDARY U vs B∪P | \|hourly return\| (bp) | 14,604 | 34,197 | 33.10 | 28.28 | 1.170× | 0.5305 | +0.0610 | 0.0576 | 1.26e-26 |

Welch's t on `log(vol)`, primary: **t = +24.94, p = 6.80e-135** (context, not a decision input).

**Lagged twin:** using the *previous* hour's vol instead of the hour's own gives **A = 0.6089**
against 0.6091. Contemporaneity is not doing the work, so nothing in the verdict rests on
within-hour information.

**The primary/secondary split is itself informative.** Against the blackout specifically the usable
hours are clearly the higher-vol ones (A = 0.609). Against *all* of TRAIN the gap nearly vanishes
(A = 0.528), because the 2017-2020 pre-archive era was volatile too and pulls the comparison back.
So the vol bias is not "the archive recorded the exciting bits of crypto history" — it is
specifically "the archive recorded 2021 and not 2022".

## Trend sign — the FULL sweep, none selected

Trend at hour `h` = `sign(close_{h−1} − close_{h−1−L})`, built entirely from closes at or before the
start of the hour. Lagged, per the no-lookahead rule.

| L (h) | n_U | n_B | n_P | long U | long B | long P | **gap U−B (pp)** | gap U−(B∪P) (pp) | z (U vs B) |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 14,584 | 7,687 | 26,434 | 0.5172 | 0.4984 | 0.5224 | **+1.88** | +0.03 | +2.7 |
| 24 | 14,584 | 7,687 | 26,385 | 0.5430 | 0.4735 | 0.5238 | **+6.95** | +3.05 | +9.9 |
| 72 | 14,584 | 7,687 | 26,328 | 0.5632 | 0.4649 | 0.5303 | **+9.83** | +4.77 | +14.0 |
| 168 | 14,584 | 7,687 | 26,232 | 0.5712 | 0.4465 | 0.5340 | **+12.47** | +5.70 | +17.7 |
| 720 | 14,584 | 7,687 | 25,688 | 0.6039 | 0.3460 | 0.5355 | **+25.78** | +11.20 | +36.6 |

**Parameter reporting, all four items required by the runner rule:**

1. **Full sweep** — above, every `L`, every set, no row hidden.
2. **Point-in-time selection mechanism — NOT constructible, and I say so plainly rather than
   inventing one.** A PIT rule picks a parameter from past data *in order to use it forward*.
   Nothing forward is used here: `L` never enters a signal, a position or a return; it only labels
   which trend regime an hour sat in for a descriptive census. There is no objective function for a
   selector to expand-window over, so any PIT rule I wrote would be theatre.
3. Consequently **no chosen-value series** exists to show.
4. Consequently **no headline number is taken from a single `L`.** The decision input is the
   pre-committed aggregation over the whole grid — `max_L |gap|` — which is conservative (it can only
   make C19 easier to refute) and involves no selection on outcome.

**The shape of the sweep is the most useful thing in this cell.** The gap is monotone in `L` and
essentially absent at the short end: at 6 hours the usable and blackout hours are almost equally
likely to be in an uptrend (+1.88 pp, z = +2.7 on n ≈ 22k — statistically visible, practically
nothing). The bias lives entirely in the **slow** regime — which month or quarter an hour sits in —
not in the short-run market microstate. Meanwhile set **P** is flat near 52-54% long at every `L`,
i.e. the full TRAIN window is roughly balanced at long lookbacks, and the archive cut it into a
60%-long half (U) and a 35%-long half (B) almost perfectly.

## Pre-declared caveat check — instrument identity (cannot change the verdict)

A metadata-only probe found this archive's first day-file is **2017-08-17** with a full **1,440 rows
on 2018-06-01**. Binance USDT-M BTCUSDT **perpetual did not list until 2019-09-08**, so the early era
of this file cannot be the perp; 2017-08-17 is Binance BTCUSDT **spot's** first kline, to the day.
Around the perp listing date the archive shows **no discontinuity**: daily base volume 34,015 →
31,016 (ratio 0.912) and daily trade count 293,728 → 270,278 (ratio 0.920) across 30 days either
side. It is one continuous series, and that series predates the perp.

**Conclusion: `data/binance_btcusdt_1m/` is BTCUSDT SPOT, not perp.** Set P is therefore comparable
to U and B in *instrument*; it differs in *epoch*, which is the point of the comparison. As
pre-declared, this cannot and does not change C19's verdict.

**Carried forward, not chased in this run:** `cell_02_rule.md` and `cell_03_rule.md` both describe
this file as "Binance BTCUSDT **perpetual** 1-min klines". That label is wrong on the evidence above.
It does not disturb cell_03's verdict (REFUTED on a spread bracket, and the bracket is built from
this same file either way), but it does mean cell_03 priced a **perp funding leg** against a **spot
price archive** — two different instruments. Whoever picks up the cost side next should check
whether a perp price series exists on disk (`binance_btcusdt_monthly/` is the obvious candidate)
before the funding leg is used with these prices.

## Data hygiene (PROTOCOL §6)

- `open/high/low/close` in `binance_btcusdt_1m/*.parquet` are **trade prints** — the last/extreme
  executed trades of the minute. **Not quotes, not a mid.** Knowable at the end of the minute.
  `ts` is the kline **open** time, asserted in-cell (2018-06-01 runs 00:00 → 23:59).
- **Mid is unavailable and the engine primitive refuses to run.** `data_hygiene.load_mid_panel`
  raises by design when both quote sides are not on disk, and cell_03 established that **zero BTC
  bid/ask sources intersect TRAIN**. Every vol and return number here is therefore computed on trade
  prints, which alternate between bid and ask and carry Roll (1984) bounce.
  **Stated consequence, pre-committed in the rule file:** bounce inflates the *level* of realised vol
  on both sides of the comparison by the same estimator, so it biases the level and **not the U-vs-B
  contrast**, which is the only thing this cell decides on. No return in this cell is computed on one
  side of a book, because no book side exists to compute on.
- Positioning-ratio stamps are treated as the END of their window, per `cell_01_rule.md`. In this
  cell the ratios are used only to partition hours — no value of either leg enters a statistic.

## Engine primitives — the gap, stated (not taken silently)

`data_hygiene.load_mid_panel` is the engine's price primitive and it cannot run here. The three
options were: (1) use the closest existing primitive — the per-day kline glob idiom used by `x099`
cell_01/02/03, `x043*`, `x044`, `x046`–`x063` and by cell_02/cell_03 of this run; (2) extend
`data_hygiene` with a kline loader; (3) drop the sub-claim. **Option (1) was taken** and declared in
the rule file before running, so C19's price panel is the panel the rest of the run already uses.

There is **no engine primitive for two-group distribution comparison**; skill 14c's own tool list
names `scipy.stats` as the sanctioned library for exactly this, so scipy is called directly and
nothing is hand-rolled.

## Cost sanity

Not applicable to this cell and not asserted. C19 tests sample composition, not an edge, so there is
no claimed edge to compare against the round trip. The cost side of this hunt is where cell_03 left
it: fee 8-10 bp RT published, funding 3 bp median per 24 h hold, spread bracketed only to
[0.0028, 17.26] bp and therefore unresolved.

## Decay-first gate

C19 is a coverage census, not an effect, so there is no effect to read era by era — and reading
"eras" here would be circular, since C19's whole finding is that the era boundaries and the coverage
boundaries are the same object. The era structure is instead reported directly, unpooled, as the
year table above, and it is what refutes the claim.

## Consequence for C4 and C6 — pre-committed before the result was known

The REFUTED branch of `cell_04_rule.md` fires. Its text, now binding:

- **C4** must state its pooled IC as *"an IC conditional on the market states the metrics archive
  happened to record"* — not as an IC on BTC hourly bars. Concretely: the sample is 1.25× the
  volatility of the hours it excludes and, on a 30-day lookback, 60% up-trending against the
  blackout's 35%.
- **C6's era test must be read knowing its era boundaries are coverage boundaries, not regime
  boundaries.** The missing era is not a period where the effect was weak — it is a period that was
  never measured, and no decay/no-decay reading of C6 can distinguish those two. In particular C6
  cannot run a bull-vs-bear split on this data, because the bear market is the blackout.
- **A narrower, more useful consequence from the sweep's shape:** the bias is concentrated at long
  lookbacks and is nearly absent at 6 hours (+1.88 pp). A signal whose own autocorrelation is short
  — which the retail-vs-top-trader gap plausibly is — is *less* exposed to this confound than the
  720 h number suggests. But any signal that is even partly a slow trend proxy is fully exposed.
  C2's impostor test (is the gap secretly trailing return or volatility?) is now load-bearing, not
  optional: it is what decides which of those two worlds C4's IC lives in.

## Hypothesis update (running status — the full Step-1b update cell comes after the last sub-claim)

| sub-claim | verdict | evidence |
|---|---|---|
| C1 — gap is well-defined, non-degenerate, enough TRAIN coverage | **SUPPORTED** | 14,633 usable BTC hourly bars; legs Spearman +0.269 |
| C1b — the cost side can be established on this venue in TRAIN | **REFUTED** | 0 BTC bid/ask sources intersect TRAIN; spread bracketed only to [0.0028, 17.26] bp, straddling the 8 bp fee |
| C1b-i — the shortfall is estimator degeneration, not missing bars | **SUPPORTED** | 99.78% of non-positive hours are exact clipped zeros on full windows |
| **C19 — usable hours are not a state-biased sample** | **REFUTED** | vol A = 0.6091; trend-sign gap up to +25.78 pp; 99.41% of blackout hours are 2022 |

**Net status so far: (b) narrowed, not (c) refuted.** The mechanism itself is still untested — C9
onward. What has narrowed is the *claimable scope*: any effect this hunt finds is measured on a
high-vol, predominantly up-trending sample, over a window whose cost side cannot be priced from
on-disk TRAIN data.

## Observations not part of the hypothesis (candidates for future hunts — not chased here)

1. **The blackout is a column failure, not a file failure.** 7,675 of 7,687 blackout hours have an
   archive row with an empty top-trader field. Whatever broke was the top-trader feed specifically,
   which suggests the retail leg alone is available across a much longer TRAIN window than the gap
   is — a different, wider-sample hunt.
2. **`binance_btcusdt_1m/` is spot, not perp.** It changes what the funding leg attaches to and is
   worth resolving before any cost work continues.
3. **Set P's trend-long share is flat at ~52-54% across every lookback from 6 h to 720 h**, while U
   and B fan out sharply. A window that is directionally balanced at *all* timescales is an unusual
   property and might be a useful sample-construction target in its own right.

## What passed and what failed my expectation

I wrote in the rule file that I expected REFUTED on criterion (c) first, and that vol might land in
the inconclusive band because 2021's blow-off and 2022's bear could partly cancel. **(c) refuted as
expected, and far harder than expected** — I guessed "well more than 10 pp" and got 25.78. **Vol did
not behave as I guessed**: it refuted outright at 0.1091 rather than landing in the middle band. The
cancellation I predicted does exist, but it shows up in the *secondary* comparison (A = 0.528 against
all of TRAIN) rather than the primary one. What I did not anticipate at all is the monotonicity of
the trend gap in `L` and its near-absence at 6 hours, which is the finding in this cell most likely
to matter downstream.

**A decision I would have asked a human about, made alone and stated:** whether "unusable" should
mean the archive-era blackout only, or the whole of TRAIN outside the usable index. I split it into
both and made the archive-era blackout the primary comparison, because only that one holds instrument
and venue fixed on both sides — a whole-TRAIN comparison would have confounded the blackout with an
epoch. I would have asked: *"is the question 'what did the blackout do to my sample' or 'how general
is a statement made on this sample' — because those need different control sets?"* I answered both,
and let only the first one drive the verdict.

**HALT.** C19 done, cell 04 only. C9 not started.
