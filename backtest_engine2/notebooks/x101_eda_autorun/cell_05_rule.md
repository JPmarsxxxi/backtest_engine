# cell_05 — PRE-COMMITTED RULE (written before cell_05.py existed; never edited after the result)

## What this is

**Not a sub-claim from the C1..C19 decomposition.** A **data-provenance probe** on a load-bearing
premise of this whole run: that the 2022 top-trader blackout is a defect **in Binance's archive**
rather than a defect **in our own puller / banked file**.

## The question, stated so it can come out either way

> For the 5-min stamps inside the believed 2022 blackout, does Binance's public daily `metrics`
> archive **itself** ship `sum_toptrader_long_short_ratio` / `count_toptrader_long_short_ratio`
> empty — or does the archive carry values that `data/btcusdt_metrics_5m.parquet` has lost?

Why the answer matters (sizing the care, not steering it): if **source**, nothing changes — C19's
refutation stands, the usable sample stays 2021-heavy, C6's era test stays two-point. If **puller**,
C19's premise dissolves, the usable window roughly doubles and regains the 2022 bear market, C1's
coverage numbers are wrong, and several completed cells must be re-run. **I have no prior between
the two and am pre-committing the triggers before any raw byte is fetched.**

What is already known and is *not* re-litigated here: cell_04 found 7,687 blackout hours of which
only **12** have no archive row at all — **7,675 have a row present with the top-trader field empty
or non-positive**. A file that keeps writing rows while one column goes blank is equally consistent
with a genuine source defect and with a parsing / column-mapping bug. That ambiguity is exactly what
this cell resolves, by going to the source.

## Test, named, and where it comes from

**Test: a matched per-day non-null coverage census of the RAW SOURCE archive against the BANKED
parquet, joined on `create_time`, with fixed positive-control days outside the blackout.**

Provenance in skill `14c-eda.md`:
- **Step-1 decomposition floor, row 1 — "Existence: does the input exist, vary, and have enough
  usable coverage in our window? — catches degenerate columns, duplicate columns, *coverage holes*."**
  This probe asks which side of the pipe the coverage hole is on.
- **Step-2 menu row "Outliers exist beyond `data_clamp`" → *gap detection; flag-count summaries*** —
  the menu's coverage/flag-census tools, applied to two copies of the same series.

The comparison is off the predictive menu because the claim is not predictive. One sentence on what
it tests: **it tests whether two readings of the same instrument-venue-column-timestamp disagree** —
source vs banked — which is the only evidence that can separate "the archive is empty" from "our
copy of the archive is empty".

Supporting, non-deciding: a verbatim dump of the raw CSV **header line and first data lines** for one
blackout day and one control day, and the raw header compared across all probe days — because a
column-mapping bug shows up as a header that differs from the one `pull_metrics` assumes.

## Data hygiene, stated on arrival (PROTOCOL §6 / `data-hygiene.md`)

**Instrument and venue:** Binance **USD-M (`um`) FUTURES**, symbol **BTCUSDT**, the **perpetual**.
This is a *different instrument* from the `data/binance_btcusdt_1m/` klines, which cell_04 showed are
one continuous **SPOT** series across TRAIN. Source: `https://data.binance.vision/data/futures/um/
daily/metrics/BTCUSDT/BTCUSDT-metrics-YYYY-MM-DD.zip` — Binance's own public archive, free, no key,
no credential, no paywall, documented public endpoint.

**What each column IS, and when it was knowable** (none of these is a price; no bid/ask/mid question
arises, and no return is computed anywhere in this cell):

| column | what it IS | knowable at |
|---|---|---|
| `create_time` | the 5-min snapshot stamp, UTC | itself |
| `symbol` | contract identifier (BTCUSDT perp) | — |
| `sum_open_interest` | open interest, base units, a **snapshot level** | `create_time` |
| `sum_open_interest_value` | the same in quote (USDT) | `create_time` |
| `count_long_short_ratio` | **accounts** long / accounts short, ALL accounts — a snapshot ratio | `create_time` |
| `count_toptrader_long_short_ratio` | accounts long / short among **top traders** by margin balance | `create_time` |
| `sum_toptrader_long_short_ratio` | **position value** long / short among top traders | `create_time` |
| `sum_taker_long_short_vol_ratio` | taker buy volume / taker sell volume **over the interval ending at the stamp** | `create_time` (interval-aggregated, backward-looking) |

Binance publishes these with a short lag but stamps them at the snapshot instant; every one is
backward-looking or contemporaneous, so nothing here can leak. The banked parquet additionally holds
`o,h,l,c,v,n,tbv` from the futures 5-min klines — **trade prints**, not quotes — which this cell does
not read.

**TRAIN only.** Every probe day is inside 2017-08-18 → 2023-03-19. Nothing on or after 2023-03-20 is
requested, downloaded, parsed, plotted or counted. The latest day this cell touches is **2023-03-15**.

## Fetch scope, sized BEFORE pulling (instruction: state the number)

Daily `metrics` zips only. One day = 288 rows x ~130 B ≈ 37 KB CSV, ≈ 6-10 KB zipped. The probe grid
is **at most 31 day-files ⇒ ≈ 0.3 MB over the wire, ≈ 1.2 MB decompressed, well under one minute**
with 8 threads. Nothing is spooled to `data/`; raw CSVs are held in memory and only a small per-day
count table is written into the notebook folder. This is three orders of magnitude below the ~2 GB /
~20 min stop-and-report limit, so no halt is expected. **If the realised download exceeds 50 MB or
5 minutes, the cell stops and reports the scope instead of continuing.**

Engine primitives: `_pull_binance_metrics.py` is the banked puller for this exact archive and its
`_csv(url)` helper is the thing under audit, so the cell **imports and calls the banked helper** for
the "as the puller sees it" reading, and separately reads the same bytes **raw** (`urllib` →
`zipfile` → text) for the "as the archive actually ships it" reading. Two readings of one download.
No new puller is written — nothing is missing that would justify one.

## The probe grid — fixed here, before looking

1. **Selected blackout days (rule, not hand-pick).** From `data/btcusdt_metrics_5m.parquet`,
   restricted to **2022-04-01 .. 2022-09-30** (the "densest part, mid-2022" named in the assignment),
   compute per calendar day: rows present, and rows with `sum_toptrader_long_short_ratio` finite
   and > 0. **Eligible** = rows_present ≥ 280 **and** zero rows with a positive value (fully blank in
   our file). Take the **two eligible days with the most rows present**, earliest date breaking ties.
   If fewer than two eligible days exist in that window, widen to all of 2022 by the identical rule
   and say so in the report.
2. **Control days, fixed, no selection: 2021-06-15 and 2023-01-15.** Both inside TRAIN, one either
   side of the believed blackout. Their job is to prove my *reader* works — without them, "empty" is
   unfalsifiable.
3. **Monthly census, fixed grid, every row reported: the 15th of each month 2021-01 .. 2023-03**
   (27 days). Gives the source-side extent of the blackout rather than one point. **No value of this
   grid is "selected"; there is no best day and no headline chosen from it.**

Parameters: this cell sweeps **no signal parameter**. The grid above is a census, fully reported;
`rows_present ≥ 280` and the ≤0.05 / ≥0.50 / ≥0.95 shares below are decision thresholds fixed here
before the data is seen, not tuned values. **No PIT selection rule is needed or claimed**, because
nothing here enters a signal, a position or a return — it decides which of two files is broken.

## Quantities

For a probe day D:
- **s(D)** = share of **raw source** rows on D where `sum_toptrader_long_short_ratio` parses to a
  finite number **> 0**.
- **p(D)** = share of **parquet** rows on D where the same field is finite **> 0**.
- **m(D)** = share of raw source `create_time` stamps on D that also appear in the parquet (row
  retention through the banked merge).
- **x(D)** = count of stamps on D where the **source has a positive value and the parquet does not**.
  This is the puller-loss counter.

Same four computed for `count_toptrader_long_short_ratio` and `sum_taker_long_short_vol_ratio` and
reported, but **the verdict is decided on `sum_toptrader_long_short_ratio`**, named here so the
decision cannot drift to whichever column reads best.

## DECISION RULE — pre-committed, four branches

**(A) SOURCE DEFECT — the blackout is real in Binance's archive.** Declared iff:
- s ≤ 0.05 on **both** selected blackout days; **and**
- s ≥ 0.95 on **both** control days (proof the reader is not the thing that is empty); **and**
- x(D) ≤ 1% of the day's rows on both selected blackout days (our file lost nothing the source had).

⇒ Nothing in this run changes. C19's refutation stands, C1's coverage numbers stand, C6 stays crippled.

**(B) PULLER DEFECT — our file lost what the archive ships.** Declared iff:
- on **any** probe day (selected, control, or monthly grid) **s(D) ≥ 0.50 while p(D) ≤ 0.05**.

⇒ Then the cell must also name the mechanism from the evidence it already has — raw header names or
column order differing across days, dtype/`read_csv` coercion, `drop_duplicates`/inner-merge row
loss — and report C1/C19/C6 as needing re-running. Naming the mechanism is required output, but the
verdict does not wait on it.

**(C) SOURCE DEFECT, NARROWER THAN BELIEVED.** Declared iff (A)'s first two conditions hold, but the
monthly grid shows **≥ 1 probe day inside 2022 with s ≥ 0.95 AND p ≥ 0.95** — source and our file
both carrying data inside the supposed blackout year. The blackout is genuine but does not span
"~all of 2022"; the report must state the realised source-side extent month by month.

**(D) INCONCLUSIVE.** Declared if any of:
- **either control day** comes back s ≤ 0.05 (my reading of the source is what is empty); **or**
- a selected blackout day fails to download after 3 attempts and no substitute eligible day
  downloads either; **or**
- s on the selected blackout days lands in **(0.05, 0.50)** — partial, neither branch clean.

**Reported alongside, never deciding:** if **m(D) < 0.95** on any probe day, the banked merge is
dropping rows the archive has. That is a *separate* defect from the blank-column question and is
written up as such — it cannot, on its own, move the verdict between (A), (B), (C) and (D).

## What dies if this comes back (B)

Not a sub-claim — a premise. C19 (sample-conditioning) loses its subject, C1's 14,633-usable-hour
census is understated, C6's era test stops being two-point. Those re-runs are **explicitly out of
scope for this invocation**: this cell decides whether they are needed and then halts.

## Explorer discipline

Whatever the verdict, the refuted side is recorded plainly with the number that refuted it, the
tracker's existing claim is quoted as written and marked confirmed or contradicted, and no failed
statement is rewritten into a passing one. Anything else noticed on the way is logged as a candidate
for a future hunt, not chased here.
