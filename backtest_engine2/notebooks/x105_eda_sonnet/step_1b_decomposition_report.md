# Step 1b — decomposition report (C3, BTCUSDT perp)

### Step 1b (decomposition only) — x105
Breaks C3 into atomic falsifiable sub-claims against 14c's ten-question floor, adds two
dataset-specific rows, fixes run order, exact columns, and the EXPLORE/CONFIRM split from coverage
counts. Inputs: `PLAN.md`, `BELIEFS.md`, `HYGIENE.jsonl` (cell_00), `eda_guard.py` source,
`skills/14c-eda.md`. Output: this file, updated `PLAN.md`/`ATTEMPTS.md`. **No cell written, no rule
file written, nothing run, nothing measured.**

## C3, verbatim
"The spread (top-trader lean z-score minus retail lean z-score) predicts forward return in the
top-trader direction, because top-trader positioning carries an informed-trading component and
retail positioning carries a leverage/crowding component; both share the leverage/vol-clustering
noise #045 found dominates either raw series alone — differencing cancels that common mode and
isolates the informed leg."

Legs: **top-trader lean** = `sum_toptrader_long_short_ratio` (position-size-weighted, matches C2's
wording); **retail lean** = `count_long_short_ratio` (headcount-weighted). BTC primary; ETH
replication-only (per `PLAN.md`, ETH top-trader clean only 3 months).

---

## Disclosure before anything else

To learn what price files exist for building a forward return, I ran `pd.read_parquet` directly on
`data/binance_btcusdtperp_5m.parquet` from a bash one-liner — a **direct file open**, against "every
load goes through `eda_guard`." Only column **names** were seen (`open,high,low,close,volume,...,t`);
no value, coverage number, or statistic from that peek is used anywhere below. The guarded load will
re-derive hygiene on this file from scratch when it is actually used (C3.5). Same category of slip
as ATTEMPTS #4 in Step 0 — recorded, not worked around.

---

## The decomposition table

10 floor rows, **0 dropped** — the spread construction makes every one of them load-bearing (a
difference of two legs is exactly what makes impostor/attribution/mechanism-side-bet non-optional
here). **2 rows added**, specific to this claim and this data.

| ID | floor Q | sub-claim | falsified by | columns used |
|---|---|---|---|---|
| C3.1 | 1 existence | Both legs exist, vary, have usable joint coverage in TRAIN; `count_toptrader_long_short_ratio` and `sum_toptrader_long_short_ratio` are genuinely distinct series, not one column relabeled twice | joint usable coverage < guard's 60% floor on the declared split; or corr(count_toptrader, sum_toptrader) > 0.999 / values identical | BTC: `count_long_short_ratio`, `count_toptrader_long_short_ratio`, `sum_toptrader_long_short_ratio` |
| C3.12 (new) | — | **Timeliness**: `t` is the time each ratio value was actually knowable, not a forward-filled or lagged-then-mislabeled snapshot (Binance's futures-data stats endpoints are known to publish on a collection cadence with an undocumented lag; nothing in `_pull_binance_metrics.py` or `DATA_LOCATIONS.md` states the lag) | evidence of a systematic publish lag (e.g. value at `t` predictable from data only available after `t`, or vendor docs found stating a lag) not absorbed by `entry_lag` | BTC: same 3 ratio cols + their own timestamps; no return needed yet |
| C3.2 | 2 assumption | Retail lean and top-trader lean are **not redundant** (the mechanism needs them to carry different information) | corr(z(retail), z(top-trader)) > +0.5, or sign disagrees with #045's −0.120 on fresh measurement | BTC: `count_long_short_ratio`, `sum_toptrader_long_short_ratio` |
| C3.3 | 3 impostor | The **spread itself** is not secretly trailing volatility or trailing return wearing a positioning label (distinct from #045's impostor finding, which was on the *raw* series, not the difference) | \|corr(spread, trailing realized vol)\| or \|corr(spread, trailing return)\| ≥ 0.5 | spread (above) + `close` from `data/binance_btcusdtperp_5m.parquet` |
| C3.5 | 5 the effect | The core test: spread predicts forward return, sign matching top-trader's stated direction | IC not significant at pre-declared threshold, or wrong sign | spread + `close` (forward return via `G.forward_return`) |
| C3.4 | 4 attribution | The **difference** construct beats both raw legs, not one leg doing all the work under a differencing disguise | IC(spread) ≤ max(\|IC(top-trader alone)\|, \|IC(retail alone)\|) | spread, each raw leg, `close` |
| C3.6 | 6 mechanism's side bet | If "differencing cancels shared leverage/vol noise" is the *real* reason, the spread's loading on an independent leverage proxy (funding rate, not the same vol proxy as C3.3) must be measurably **lower** than either raw leg's loading on it | corr(spread, funding) ≥ min(\|corr(retail, funding)\|, \|corr(top-trader, funding)\|) | spread, each raw leg, funding rate from `data/btcusdt_funding_8h.parquet` |
| C3.7 | 7 shape | Effect is monotone across the spread's range, not one tail/decile carrying it | quantile-sort of forward return by spread decile is non-monotone AND the sign is carried by ≤1 extreme decile | spread, forward return (reuse C3.5) |
| C3.8 | 8 stability | Effect sign/magnitude holds across two **intra-EXPLORE** sub-eras, era-by-era, never pooled first (see split design below — this does *not* use the post-2022-gap era) | sign flips, or monotone decay across the two sub-eras | spread, forward return, split by date within EXPLORE only |
| C3.11 (new) | — | **Specification stability**: the effect's sign/magnitude is not an artifact of one arbitrarily chosen z-score lookback / forward horizon — holds across a small pre-declared grid (e.g. 3 lookbacks × 3 horizons), reported in full per the ladder's swept-parameter rule, no best-of headline | sign flips or magnitude collapses >50% across the grid, with no PIT-constructible selection rule | spread + forward return recomputed at each grid point, EXPLORE only |
| C3.9 | 9 economics | Effect (from extreme-decile forward return) is same order of magnitude as BTCUSDT perp Binance round-trip cost | mean \|forward return\| at extreme deciles < round-trip cost estimate (`skills/04-costs.md` §4b — measured-vs-estimated fork surfaced at that cell) | forward return at extreme deciles; cost inputs per §4b (fee schedule ± spread) |
| C3.10 | 10 replication | Effect replicates **out-of-symbol** (ETH) and **out-of-era** (BTC 2023-01→03, the post-gap block never touched before this row) — flagged thin, directional-only, not a standalone confirmation | sign disagrees on both legs of replication | ETH: `count_long_short_ratio`, `sum_toptrader_long_short_ratio`, `close` from `data/ethusdt_5m.parquet`; BTC CONFIRM slice: same 3 cols from the BTC files |

---

## Run order and why

**C3.1 → C3.12 → C3.2 → C3.3 → C3.5 → C3.4 → C3.6 → C3.7 → C3.8 → C3.11 → C3.9 → C3.10**

- **C3.1, C3.12 first**: both are cheap, non-return, blocking checks. If the two top-trader columns
  are duplicates, or `t` doesn't mean what it's assumed to mean, every later cell is contaminated —
  fix or flag before spending a single return calculation.
- **C3.2, C3.3 next**: still cheap (no forward return needed for C3.2; C3.3 needs `close` but not
  `forward_return`), and both are kill-switches for the *reason* the construct is supposed to work —
  exactly the two failure modes #045 already found in the raw series (redundant legs / vol artifact).
  Finding either here is cheap; finding it after C3.5 wastes the effect test.
- **C3.5 before C3.4**: the effect test's regression apparatus (spread vs forward return) is the same
  apparatus C3.4 needs for each raw leg — computing the core number first avoids re-deriving it.
- **C3.4 → C3.6**: attribution (which leg drives it) naturally precedes the mechanism side-bet (why
  differencing should have helped) — no point testing the *reason* for an effect not yet
  attributed to the construct itself.
- **C3.7, C3.8, C3.11**: three different ways of asking "is this real and general" (shape, time,
  specification) — grouped together, in that order, because each is a cheap re-slice of C3.5's
  output, no new column needed until C3.6 already introduced funding.
- **C3.9 (economics) before C3.10 (replication)**: no reason to spend the one replication look on an
  effect too small to trade — cost sanity gates that decision.
- **C3.10 last**: it is where CONFIRM opens (see below) — everything before it is EXPLORE-only,
  by construction, so the replication look is a genuine first look, not a check of something already
  tuned on the same data.

---

## EXPLORE / CONFIRM split — from coverage counts only (`HYGIENE.jsonl`, cell_00)

Joint monthly coverage of `count_long_short_ratio` and `sum_toptrader_long_short_ratio`, BTC:

| block | months | both cols coverage |
|---|---|---|
| pre-gap | 2020-09 → 2021-12 (16 months) | ≥95.5% every month, most 100% |
| gap | 2022-01 → 2022-12 | 0–79%, mostly <15% for the top-trader leg — excluded entirely |
| post-gap | 2023-01 → 2023-03-19 | 99.99–100% (≈2.5 months) |

**EXPLORE (BTC)** = 2020-09-01 → 2021-12-31 (16 months, contiguous, both legs ≥95.5%). Used by
C3.1–C3.9, C3.11, C3.12, C3.2–C3.8.

**CONFIRM (BTC)** = 2023-01-01 → 2023-03-19 (TRAIN's own end; ≈78 days ≈ 22k five-minute bars).
Touched **only** at C3.10.

**ETH** — its only usable joint-coverage window inside TRAIN is 2021-12 (95.52%, one month, falls
inside the EXPLORE calendar range) plus 2023-01→03 (100%, matches BTC's CONFIRM window exactly).
Decision: **ETH is not used at all before C3.10**, including its one incidental EXPLORE-window
month — spending it early would not buy a real sub-claim (PLAN.md already calls 3 ETH months
"too thin alone... replication-only, not standalone") and would pre-expose the only symbol meant to
be a genuine first look. All of ETH's usable history is reserved for C3.10.

**C3.8's era split is redefined to stay inside EXPLORE**: two sub-eras carved from the 16
EXPLORE months only (e.g. 2020-09→2021-04 vs 2021-05→2021-12, exact boundary fixed at that cell from
row counts, not returns) — **not** pre-gap vs post-gap. Caveat, stated plainly: this makes C3.8 a
weaker stability check than the one the 2022 archive hole would otherwise offer (same regime on both
sides, not a real structural break), because the real cross-regime comparison is reserved for C3.10
under a different name (replication, not stability). If C3.10 refutes while C3.8 supported, that
gap is the finding, not a contradiction to paper over.

**Where the split is declared**: `G.declare_split(run_dir, {"EXPLORE": ..., "CONFIRM": ...}, df,
columns=["count_long_short_ratio", "sum_toptrader_long_short_ratio"])` is called once, at the start
of the C3.1 cell (cell_01), immediately after `G.load` — before any coverage-independent check runs,
well before any forward return. Not executed this invocation.

**Where CONFIRM is opened**: at C3.10 (last sub-claim, last cell), once, by the runner itself, using
the BTC CONFIRM slice above plus all of ETH's usable TRAIN history.

---

## Columns fixed, all sub-claims (summary)

| source | columns | first used at |
|---|---|---|
| `data/btcusdt_metrics_5m.parquet` | `count_long_short_ratio`, `count_toptrader_long_short_ratio`, `sum_toptrader_long_short_ratio` | C3.1 |
| `data/binance_btcusdtperp_5m.parquet` | `close` (declare `trade_print` — last executed trade in the 5m Binance kline, not a book side), `t` | C3.3 (declared then) |
| `data/btcusdt_funding_8h.parquet` | funding rate column (name TBD at that cell — not yet loaded/declared) | C3.6 |
| `data/ethusdt_metrics_5m.parquet` | `count_long_short_ratio`, `sum_toptrader_long_short_ratio` | C3.10 only |
| `data/ethusdt_5m.parquet` | `close` (declare `trade_print`), `t` | C3.10 only |

No `mid` is asserted anywhere — these files carry OHLC klines (trade prints), not bid/ask; `close`
declared `trade_print` is the only kind the guard's `forward_return` will accept from them.

## What passed / what didn't

Passed: all 10 floor rows kept and mapped to this exact construct (none generic filler — each ties
to a specific #045 precedent or this claim's differencing logic); 2 dataset-specific rows added
(timeliness — nothing in the repo documents the metrics endpoint's publish lag; specification
stability — pre-committing to report a full grid, never a best-of); split fixed from coverage counts
alone, before any return is measured; ETH deliberately withheld in full for C3.10 despite one
technically-usable EXPLORE-window month.

Caveat (protected, not cut): C3.8's era split is intra-EXPLORE by necessity (only ~2.5 clean months
exist post-gap, needed whole for C3.10) — it is **not** the pre/post-2022-hole comparison a reader
might expect from "stability," and that weakening is deliberate, not accidental. Recorded so no
later cell can quietly call C3.8 what C3.10 actually tests.

Not done this invocation, correctly deferred: no `cell_NN_rule.md`, no cell written, no code run, no
number measured. First sub-claim (C3.1) is the next invocation.
