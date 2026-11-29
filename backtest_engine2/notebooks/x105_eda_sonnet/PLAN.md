# PLAN — x105

## Triple-Axis Plan corner (Step 0)

| axis | value | status |
|---|---|---|
| idea / dataset | crowd-positioning, long/short ratio family (not price, not funding) | **seeded, frozen** |
| performance parameter | directional predictability of forward return | **seeded, frozen** |
| region / universe | **FROZEN: BTCUSDT perp + ETHUSDT perp, Binance USD-M futures, TRAIN-verified** | frozen this step |

## Universe — verified through `eda_guard`, cell_00

BTC `data/btcusdt_metrics_5m.parquet` (267,339 TRAIN rows) + ETH `data/ethusdt_metrics_5m.parquet`
(136,505 TRAIN rows). Full coverage-% and dated-gap tables moved to `ARCHIVE.md` (fits the 120-line
cap); same numbers also in `step_0_report.md`. Gap: 2022 archive hole (self-inflicted,
`alpha_log_provided.md:227`), BTC/ETH identical months, top-trader cols ~0% coverage 2022-02→04.
No local file at all for SOLUSDT, XRPUSDT, BNBUSDT, DOGEUSDT, ADAUSDT — not in universe.

### Consequence for Step 1

- **BTC top-trader columns**: ~15 clean months (2020-09→2021-11) + ~3 clean months (2023-01→03) either side of the 2022 hole — usable, but any claim on `sum_toptrader_long_short_ratio` must treat 2022 as missing, not zero.
- **ETH top-trader columns**: file starts 2021-12, one month before the hole opens — so within TRAIN, ETH's top-trader ratio is clean for **~3 months only** (2023-01→03). Too thin alone; usable as a replication check on a claim anchored in BTC, not as a standalone claim.
- **Retail `count_long_short_ratio`** is the deep, clean column on both coins (only a 1-month dip) — the safer backbone if the claim needs continuous history.
- `alpha_log_provided.md:425` (30% trust, unplanned finding from a prior run): retail vs top-trader lean **opposite** (corr −0.120) — a decomposition worth checking fresh, not assumed.

## Batch-tracker citations used

- `:227` 2022 archive hole, self-inflicted, corroborated independently in cell_00.
- `:367–382` FX positioning has no fast+deep source — rules out region=FX for this idea axis.
- `:413,424–433` `_pull_binance_metrics.py` banked puller, column list, retail-vs-top-trader split.
- One entry in the tracker is withheld on purpose; nothing above should be read as the full picture.

## Step 1 — belief ledger (full detail in `BELIEFS.md`)

| claim | mechanism (one line) | prior | posterior | tier-3 items | tier-4 items | tier-5 items |
|---|---|---|---|---|---|---|
| C1 retail-contrarian | retail net-long crowding → forced-unwind sell-off | 20% | **14%** | #024, #045 vol-artifact, #045 OI-twin | Donnelly | web (headcount-gameable) |
| C2 top-trader-momentum | top-20%-by-margin lean = informed flow | 22% | **25%** | #045 lopsidedness falls, #045 corr −0.120 | Kang-Rouwenhorst-Tang | web (bucket ≠ proven skill) |
| C3 divergence (chosen) | top-trader minus retail spread cancels common leverage/vol noise, isolates informed leg | 25% | **37%** | #045 corr −0.120, #045 vol-artifact mechanism, tracker's own framing (heavily discounted) | Kang-Rouwenhorst-Tang | — |

**Chosen first: C3.** Not by highest posterior — by closest to 50% (max info from a fresh tier-1
test), untested in this directional form anywhere in the tracker (only magnitude/fragility form
tested, #045), and its two legs are C1/C2 themselves so the measurement is informative for all three
at once.

Known constraint carried into Step 1b: BTC months where **both** legs are simultaneously non-null
≈ 18 (≈15 pre-2022 + ≈3 in 2023-01→03) — thin; explore/confirm split must respect it.

## Step 1b — decomposition (done; detail in `step_1b_decomposition_report.md`)

12 sub-claims (10 floor rows, 0 dropped, + 2 added: C3.12 timeliness, C3.11 spec-stability).

| run order | cell | ID | question |
|---|---|---|---|
| 1 | cell_01 | C3.1 | existence + top-trader-column-duplicate check |
| 2 | cell_02 | C3.12 (new) | timeliness of `t` — undocumented publish lag risk |
| 3 | cell_03 | C3.2 | assumption — legs not redundant |
| 4 | cell_04 | C3.3 | impostor — spread ≠ vol/momentum twin |
| 5 | cell_05 | C3.5 | the effect — core IC test |
| 6 | cell_06 | C3.4 | attribution — spread beats both raw legs |
| 7 | cell_07 | C3.6 | mechanism side-bet — spread's loading on funding < either leg's |
| 8 | cell_08 | C3.7 | shape — monotone vs tail-driven |
| 9 | cell_09 | C3.8 | stability — two intra-EXPLORE sub-eras (NOT pre/post-gap) |
| 10 | cell_10 | C3.11 (new) | specification stability — window/horizon grid |
| 11 | cell_11 | C3.9 | economics — vs round-trip cost |
| 12 | cell_12 | C3.10 | replication — ETH + BTC 2023 block; **opens CONFIRM** |

**EXPLORE (BTC)** = 2020-09-01→2021-12-31 (16mo, both legs ≥95.5%). **CONFIRM (BTC)** =
2023-01-01→2023-03-19, opened only at cell_12. **ETH** untouched until cell_12 (all of it, incl.
its one incidental EXPLORE-window month, deliberately withheld). Split declared via
`G.declare_split` at the start of cell_01, on `count_long_short_ratio` +
`sum_toptrader_long_short_ratio`, before any forward return.

Columns fixed per sub-claim, funding-rate column name TBD, cost fork TBD at cell_11 — full table in
the decomposition report.

## Step 1b — sub-claim status

| run order | cell | ID | verdict | key number |
|---|---|---|---|---|
| 1 | cell_01 | C3.1 existence | **SUPPORTED** | EXPLORE coverage ≥99.7% all 3 cols; corr(count_toptrader, sum_toptrader)=0.298, not identical |
| 2 | cell_02 | C3.12 timeliness | **SUPPORTED** | dup_rate≈0.22%, run≥12(≥1h stale) share≈0.16%, all 3 cols — well under REFUTED bar |
| 3 | cell_03 | C3.2 assumption | **INCONCLUSIVE** | corr(z-rolling 7d)=0.0599, raw pearson=0.2488 — small positive, disagrees in sign with #045's tier-3 −0.120; below +0.5 REFUTED bar |
| 4 | cell_04 | C3.3 impostor | **SUPPORTED** | primary-window (7d) D=max(\|corr(spread,tret)\|,\|corr(spread,tvol)\|)=0.0788; caveat: 1d-window trailing-return corr=0.3441, well below REFUTED (0.5) but far above the other cells |

EXPLORE/CONFIRM split declared cell_01: EXPLORE 139,344 usable rows (99.71%), CONFIRM 22,176 usable
rows (100%, not opened). Detail: `cell_01_report.md`.

Caveat (protected): 3 isolated multi-hour collector outages inside EXPLORE (2021-04-27 ~4.2h,
2021-05-22 ~16.2h, 2021-11-02 ~1.8h), shared identically across all 3 ratio cols — data-quality note,
not periodic lag (ac(lag=288)≈0). C3.7 (shape) should treat those windows as stale. Detail:
`cell_02_report.md`.

Caveat (protected): C3.2's fresh tier-1 sign (small positive, all 4 measures) disagrees with the
tier-3 prior (#045's −0.120) that motivated choosing C3. Not REFUTED (well under +0.5), but the
mechanism's expected direction did not clearly replicate. Raw-level corr (0.25–0.39) is mostly
slow common drift; rolling-z corr (~0.06) isolates the fast component and is what disagreed in
sign. Flagged for C3.3 (impostor) to read with this in mind. Detail: `cell_03_report.md`.

Caveat (protected): C3.3 SUPPORTED at the pre-committed primary (7d) window, but the 1-day window's
corr(spread, trailing_return)=0.3441 is 4–16x every other cell measured — still under both the
SUPPORTED (0.2) and REFUTED (0.5) bars, but the only number in this cell in the REFUTED bar's order
of magnitude. Pattern inverts cell_03's: there, slow comovement was large and fast was small; here,
short-horizon (1d) contamination is larger than 7d/28d. C3.11's grid should add a short-lookback
arm. Detail: `cell_04_report.md`.

## Next step

cell_05 (C3.5 the effect — core IC test) — write `cell_05_rule.md`, run it.

## Data on hand

`data/btcusdt_metrics_5m.parquet`, `data/ethusdt_metrics_5m.parquet` — loaded via guard,
`HYGIENE.jsonl` written. Price (not yet guard-loaded): `data/binance_btcusdtperp_5m.parquet`,
`data/ethusdt_5m.parquet`, `data/btcusdt_funding_8h.parquet`.
