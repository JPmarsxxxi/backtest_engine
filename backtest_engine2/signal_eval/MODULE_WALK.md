# Module walk - what each engine module becomes for price-free signal evaluation

Working file for the `/spec` interview. One module per turn; every verdict is the user's call, recorded with the date.
Feeds `SPEC.md` ("Files & interfaces", "Key decisions & tradeoffs"). Brief: `BUILD_BRIEF.md`.

Verdicts: **KEEP** as is - **TRANSLATE** same job, price-free form - **DROP** no price-free meaning - **ARG** becomes an argument.

## Decisions so far

| # | Decision | Called | Date |
|---|---|---|---|
| D1 | New `SignalPanel` class with the same point-in-time discipline as `DataPanel`; `DataPanel` stays untouched (its spine is prices). With prices passed, a normal `DataPanel` is built for the hand-off. | user: yes | 2026-11-03 |
| D2 | Deflation: **deflated score** replaces DSR and is mandatory. Closed-form luck level from `expected_max_sr(K, var)` (var = variance of one IC mean, from the effective sample) plus `effective_k` on the IC series per trial; the block sign-flip null is the cross-check. Named "deflated score", never "DSR". `dsr()` itself (Sharpe-based) is not reused. Reuse of `expected_max_sr` read from the skill doc, not yet run on IC. | user: yes | 2026-11-03 |
| D3 | Shuffled-signal tripwire in every results cell (signal shuffled within each date; IC must come out near 0; a large value means leakage or a bug). Replaces the gross mid-to-mid tripwire. | user: yes | 2026-11-03 |
| D4 | Monte Carlo is KEPT, in score form (see below). It is not dropped in V1. | user (correction) | 2026-11-03 |

| D5 | Layout: wide date x asset frames, as `DataPanel` does (splitters, registry, hygiene work unchanged). One frame per signal; frames load by name on demand, never all 1,040 Numerai features at once (~48 MB per float32 frame at 14,254 stocks x 835 Fridays). | user: yes | 2026-11-03 |
| D6 | Fit mode IS in scope (no V1/V2 split: build everything needed now, fix in later versions). `SignalView` exposes only answers already resolved by t (rows dated <= t - horizon - answer_start_offset), for fitting inside TRAIN and VAL windows. Scoring each row's signal against its own answer happens in the score engine, outside the view. **TEST guard (hard):** sealed blocks are declared on the panel; any fit, score or view call that touches a sealed date raises, unless the human supplies a one-time unlock tied to a frozen spec's hash. No statistic on sealed dates is ever computed inside the tool otherwise. | user: yes, provided it never touches TEST | 2026-11-03 |
| D7 | `as_of(t)` with a date not in the panel is an ERROR; `allow_snap=False` default (the engine snaps silently). | user: yes | 2026-11-03 |
| D8 | Optional `quality` mask (bool date x asset) marks cells to treat separately (e.g. the dummy-value filler era); every report shows results with and without masked cells automatically. | user: yes | 2026-11-03 |

| D9 | Scope: no V1/V2 cut. IN: score evaluation, fit mode (covers a combiner of baseline + add-on signals), deflated score, score-form Monte Carlo, tripwire, registry, optional `prices` with hand-off. OUT (separate projects): portfolio construction and P&L (existing price engine; hand-off builds weights via `PrecomputedAlpha`), ticker-to-price matching, live submission. BUILD_BRIEF "Scope" section rewritten. | user: yes to all three | 2026-11-03 |

| D10 | Guard design: NO default bounds (the old defaults were Bitcoin's and silently returned the wrong years). Slices and sealed blocks come from a declared SPLITS file whose sha256 is recorded in the hygiene log. Every load / fit / score / view request must fall inside one declared slice; a request touching a sealed block raises. | user: yes | 2026-11-03 |
| D11 | Opening a sealed block: only a script run by the human creates `SEALED_UNLOCK.json` (carries the frozen spec's sha256). Guard calls take an `unlock=` argument, but it is only a POINTER to that file: valid only if it matches the file, usable once, then the file is marked spent. A bare token that anyone could type is not accepted. (Rationale: `_SEALED_HOLDOUT.md` records that a prior seal "was spent without anyone deciding to spend it"; prose seals fail.) | user: "both" -> both, in the pointer form above | 2026-11-03 |
| D12 | Census: `coverage` and `declare_split` count a row as usable only if signal and answer are present AND not constant / filler; coverage also reports the share of dates where a signal is constant across stocks and the share of the modal value. | user: yes | 2026-11-03 |
| D13 | New module `signal_eval/signal_hygiene.py` holds the price-free helpers (constant share, value set, duplicates, gaps, shuffled-signal tripwire). `data_hygiene.py` stays untouched (prices path). | user: yes | 2026-11-03 |

| D14 | Contract: `Signal.generate_scores(view, t)` returns a score per stock; NaN stays NaN and the stock is excluded from that date's IC (the engine's "NaN -> 0 weight" fill would inject a fake neutral score). Ineligible stocks get NaN. A wrong index raises (never a silent zero). Insufficient data returns all-NaN with a logged reason. Ties: average ranks, stated in the spec. | user: yes | 2026-11-03 |
| D15 | `sign` (+1/-1) is a required argument of any frozen `Signal`, declared before looking, and part of the spec hash. | user: yes | 2026-11-03 |
| D16 | Refit policy: once per fold by default; optional `refit_every`, allowed only inside TRAIN and VAL; a fit or refit touching a sealed block always raises. | user: yes | 2026-11-03 |
| D17 | `PrecomputedSignal(frame, spec_sha256)` built in (analogue of `PrecomputedAlpha`); the registry hashes by the sha. | user: yes | 2026-11-03 |
| D18 | Scoring dates: every panel date by default, with the effective sample reported; optional `step` argument (e.g. every 12th Friday) for non-overlapping answers. | user: yes | 2026-11-03 |

## Module 1: `PROTOCOL.md` and `skills/00-overview.md`

### PROTOCOL.md

| Rule | Verdict | Price-free form |
|---|---|---|
| s1 cell loop, s2 announcement, s4 one cell per turn, s7 gaps, s9 what not to do, s10 opener | KEEP | Unchanged. |
| s3 mismatches: data fields, universe, bias risks | KEEP | Universe still matters (tickers vanish and return). Bias risks add: overlapping answers, dummy-value early era, country as a confounder. |
| s3 PIT / lag | TRANSLATE | When the signal was knowable versus when the answer window starts. ARG `answer_start_offset` (no default). |
| s3 rebalance frequency | TRANSLATE | The panel's date grid. ARG `freq`. |
| s3 splitter | KEEP | Blocks with purge and embargo; embargo derived from the horizon. ARG `horizon` (no default). |
| s3 risk constructs | DROP, except neutralising | Neutralising against country or the baseline stays. ARG `neutralise_against`. |
| s3 cost model | DROP | Returns only on the price hand-off. |
| s3 metrics (21 P&L fields) | TRANSLATE | Score report: per-date IC mean, spread and t (adjusted for overlap); extra score over the baseline; top-minus-bottom-third spread of the answer; signal turnover as rank autocorrelation; share of positive dates. |
| s3 MC scope | TRANSLATE (D4) | Synthetic (signal, answer) panels with a planted effect. Three jobs: (1) power / minimum detectable effect per block; (2) a validator gate: recover a planted IC, stay quiet at the stated false-alarm rate on a zero-IC panel; (3) probes, deterministic panels each isolating one property: zero effect, planted effect, overlapping answers, country confounder, constant dummy-value block, deliberate leak. The engine's `PermutationGenerator` (documented for lookahead-leak detection) is the model for D3. |
| s3 selection | TRANSLATE (D2) | Deflated score. |
| s5 validation | TRANSLATE | "Sharpe within +-5" becomes "IC within +-0.2 and enough stocks per date"; shape and NaN checks KEEP. |
| s5.1 cell plot | KEEP + new rule | Plus: both axes labelled in plain words with units, a title stating the finding, a legend, one sentence on how to read it (user rule, 2026-11-03). |
| s6 no lookahead | TRANSLATE | The signal at date t uses only data up to t, never the answer window. |
| s6 survivorship, no in-sample optimisation, state | KEEP | Frozen specs; sweeps are separate registered trials. |
| s6 warmup | TRANSLATE | The first valid date is when the baseline (and any trailing input) exists. |
| s6 costs mandatory | DROP / FLIP | Price-free = no cost by construction; the rule returns with prices. |
| s6 one-sided quotes (data hygiene) | TRANSLATE | The data cell states what signal, answer and baseline columns ARE and when each was knowable. |
| s6 gross mid-to-mid tripwire | TRANSLATE (D3) | Shuffled-signal tripwire. |
| s8 ten stages | TRANSLATE | Setup+load, signal definition, score, optional neutralise, blocks, report, deflated score, registry stay. Costs dropped. Monte Carlo becomes the score-form stage above. |

### skills/00-overview.md

| Item | Verdict | Price-free form |
|---|---|---|
| Pipeline diagram | TRANSLATE | signal + answer (+ baseline, group) -> `SignalPanel` -> `SignalView` at t -> score engine -> `ScoreResult` -> score report; blocks with embargo; deflated score; registry. Optional `prices` -> `DataPanel` -> existing engine. |
| `data` package | TRANSLATE (D1) | New `SignalPanel` / `SignalView`; `DataPanel` untouched. |
| `strategy` package | TRANSLATE | A `Signal` contract; V1 takes a precomputed column (a frozen spec's output). A class with `compute(view, t)` can come later. |
| `risk`, `costs` | DROP | Neutralising moves to its own step. |
| `engine` | TRANSLATE | A score engine; `ScoreResult` replaces `BacktestResult`. |
| `splitters`, `registry` | KEEP | Reused, driven by horizon and block ARGs. |
| `metrics` | TRANSLATE | Score report replaces `MetricsReport`. |
| `selection` | TRANSLATE (D2) | `expected_max_sr`, `effective_k`, Sidak and Bonferroni reused. |
| `simulation` | TRANSLATE (D4) | Score-form generators, validator, probes. |
| Invariant: DataView only | KEEP | `SignalView` exposes only data knowable at t. |
| Invariant: state on self, clone per fold | KEEP | |
| Invariant: rebalance_frequency required | TRANSLATE | `freq` required. |
| Invariant: costs orthogonal | DROP | |
| Invariant: BacktestResult canonical | TRANSLATE | `ScoreResult`. |
| Invariant: survivorship is the panel's job | KEEP | |
| Invariant: no-cost forbidden | FLIP | No cost by construction. |
| Glossary | EXTEND | Add: IC, extra score, block, effective sample, deflated score, one-shot years, shuffled-signal tripwire. |

## Module 2: `skills/01-data.md`

| Part | Verdict | SignalPanel form |
|---|---|---|
| `DataPanel(prices, volume, features, universe, specs, check_outliers)`; prices is the required spine | TRANSLATE | `SignalPanel(signal, answer, baseline=None, group=None, universe=None, specs=None, quality=None, sealed=None, horizon, freq, answer_start_offset, answer_kind, check_outliers=True)`. `signal` and `answer` required. `signal` may be a dict name -> frame (K signals tested). |
| Validation: DatetimeIndex, increasing, no duplicates, identical index and columns across fields | KEEP | Same strictness; mismatch is an error, never a silent reindex. |
| `FieldSpec(lag, missing, max_staleness, fill_value)` | KEEP + extend | Adds `role` in {signal, answer, baseline, group}. Signal missing policy defaults to "drop" (ffill of a signal manufactures stale signals). |
| Lag mode PIT | KEEP | For signal and baseline. The answer follows D6. |
| `DataView` (prices, volume, assets, feature) | TRANSLATE | `signal(name)`, `baseline`, `group`, `assets` at t, and `answer_resolved()` (D6). No `prices` unless passed. |
| `as_of(t)` silent snap | TRANSLATE (D7) | Error by default. |
| Universe: implicit (signal present at t) or explicit bool frame | KEEP | Survivorship is surfaced to the user, never fixed silently. |
| Outlier check (MAD of returns) | TRANSLATE | (1) value-set check on the answer (Numerai: {0, .25, .5, .75, 1}); (2) robust outlier scan on continuous signals; (3) flag any date where a signal is constant across stocks (IC undefined; the Numerai filler era appeared this way). Never silenced without asking the user. |
| Mismatch table | KEEP / TRANSLATE | Vintaged data: lag mode, ask. Sector/region limits become `group` (neutralise + per-group report). Discrete shares and intraday drop out (`freq` is an argument). Multiple sources with different indexes: strict identical index, ask how to align. |
| Minimal load cell and checklist | TRANSLATE | Prints: Friday count, stocks per date (min/median/max), date range, NaN share, answer value set, horizon and embargo echoed, filler share, any constant-signal dates, sealed blocks declared. |
| `DATA_SOURCES.md` pointer | KEEP | Each column states what it IS and when it was knowable. |

## Module 3: `eda_guard.py`, `finding-alphas/data-hygiene.md`, `data_hygiene.py`

### eda_guard.py

| Piece | Verdict | Price-free form |
|---|---|---|
| `load()` declaration (instrument, venue, time_col, columns {name: kind}); facts derived from the bytes | KEEP | `read_only_used` also KEEP, default for wide files. |
| `KINDS` | TRANSLATE | Add `signal`, `answer`, `baseline`, `group`, `key`, `mask`; price kinds stay for the prices path. |
| Rule 1 declared columns must exist; rule 2 used columns must be declared | KEEP | |
| Rule 3 "mid" needs bid and ask | prices path | |
| Rule 4 nothing past the TRAIN bound; Bitcoin default bounds | TRANSLATE + FIX | D10: no defaults; declared SPLITS; sealed blocks raise; D11 unlock. |
| Rule 5 forward return only on trade_print / mid | prices path | A supplied answer requires `horizon` and `answer_start_offset` declared. |
| Rule 6 split needs a coverage census; `declare_split`; `coverage()` | KEEP + stricter | D12. |
| `forward_return()` | prices path only | |
| Logs (`HYGIENE.jsonl`, `ACCESS_LOG.md`) | KEEP + extend | Adds stocks per date (min/median/max), duplicate (stock, date) count, answer value set, constant-date count, gap counts, sealed-touch attempts. |
| "What it cannot enforce" | KEEP + extend | Cannot know when an answer window starts; cannot verify ticker identity; cannot verify a feature was point-in-time. |

### data-hygiene.md

| Rule | Verdict | Price-free form |
|---|---|---|
| Price identity; four price types | prices path | New twin for signal/answer columns: raw, rank-bucketed (global / within-date / within-group), vendor-obfuscated, or filled. Each column gets the one-sentence provenance line. |
| 1 both sides, 5 Roll, 6 limit orders, 13 session open/close | DROP (prices path keeps them) | |
| 2 tripwire | TRANSLATE | D3 shuffled-signal tripwire. |
| 3 clock-anchored signals | TRANSLATE | Calendar-anchored artefacts: IC by calendar month and year. |
| 4 point-in-time | KEEP | Every column states when it was knowable. |
| 7 time bars | TRANSLATE | `freq` argument. |
| 8 timezone | TRANSLATE | Declare what `date` means; verify every date sits on the declared grid. |
| 9 gaps stay missing | KEEP | Also never fill a signal across a stock's gap. |
| 10 duplicates | KEEP | Exact and same (stock, date) with different values; state combine rule; log count. |
| 11 impossible deleted, suspicious flagged | TRANSLATE | Impossible: answer outside its value set, signal outside declared range. Outliers shown at >= 2 thresholds. |
| 12 don't pool feeds | TRANSLATE | Don't pool countries or eras without a before/after check. |
| 14 counts + with/without sensitivity | KEEP | = D8 quality mask. |
| NEW from the Numerai run | ADD | (a) non-null is not real: constant/dummy detection; (b) id continuity (gaps, multi-country ids) reported, not assumed; (c) each column states its normalisation basis; (d) overlapping answers shrink the effective sample. |

### data_hygiene.py

`load_mid_panel`, `roll_effective_spread`, `gross_tripwire`, `spread_by_hour`: unchanged, prices path only (D13).

## Module 4: `skills/02-strategy.md` -> `Signal`

| Part | Verdict | Price-free form |
|---|---|---|
| Contract `generate_weights(data, t)` -> weights | TRANSLATE | `generate_scores(view, t)` -> score per stock; only ranks matter (D14). |
| `rebalance_frequency` (strings, pandas alias, callable) | DROP, replaced | No rebalancing; scores on every panel date; panel `freq` is the grid; optional `step` (D18). |
| Execution flow, `state` dict, `apply_risk`, `risk` | DROP | No equity or drawdown. Neutralising is a separate engine step (module 16). |
| Engine zeroes ineligible assets, fills NaN with 0 | TRANSLATE | NaN stays NaN, never 0 (D14). |
| Return-value rules | TRANSLATE | Subset fine; wrong index raises; insufficient data -> all-NaN with reason (D14). |
| `required_data()` validated against the panel | KEEP | Against `SignalPanel` fields. |
| `__repr__`, hyperparameters in `__init__` | KEEP + extend | Frozen signals also carry the spec sha256 (D17); `sign` in the spec (D15). |
| `fit(data)` once per run, view at last train date | TRANSLATE | View shows only answers resolved by then (D6); fit window inside declared TRAIN/VAL; sealed touch raises (D10, D16). |
| "ML retraining during the backtest" | TRANSLATE | Once per fold; optional `refit_every` in TRAIN/VAL only (D16). |
| "EOD prices to size, enter next-day open" | TRANSLATE | `answer_start_offset` argument. |
| `generate_weights_batch` | TRANSLATE | `generate_scores_batch` for Monte Carlo power and validator runs. |
| Stateful strategies / deepcopy per fold | KEEP | No module-level globals. |
| Stop-loss, exits, discrete shares, dollar returns, previous fills | DROP | |
| Minimal cell and checklist | TRANSLATE | Prints repr, share of stocks scored per date, not-constant check, sign, fit window, no sealed date touched. |
| What NOT to do | KEEP | Private attributes, hyperparameters in `__init__`, define and run in separate turns. |

## Module 5: `skills/03-risk.md`, `04-costs.md`, `05-engine-single-path.md` -> `ScoreEngine` / `ScoreResult`

Decisions D19-D23 (approved 2026-11-03):
- D19: `ScoreResult` has no price-side fields at all (equity, returns, weights, positions, trades, costs, unfilled, pnl, gross_pnl are absent, not zero).
- D20: windows are named blocks from the declared SPLITS; `run(blocks=...)`; no start/end/test_dates; conflicting window arguments raise.
- D21: costs, risk and liquidity exist only on the `prices` hand-off; the price engine owns them there (costs mandatory per PROTOCOL 6).
- D22: no automatic warmup; each signal declares `min_history` in its spec; earlier dates are NaN with a reason; report shows share of dates and stocks scored.
- D23: `report()` is a separate step from `run()`, every axis labelled; the shuffled-signal tripwire result prints in the run cell.

### 03-risk
| Part | Verdict | Price-free form |
|---|---|---|
| RiskConfig, order, drawdown sign, custom apply_risk | DROP | Position sizes have no meaning for a score. |
| Sector / beta neutralising | MOVES | `neutralise_against` argument, walked in module 16. |
| "No kill switch" | KEEP as principle | Scoring never stops early or drops a bad block; every block reported. |
| "Defaults are not zero, surface them" | KEEP as principle | Arguments have no defaults. |

### 04-costs
| Part | Verdict | Price-free form |
|---|---|---|
| Commission, Spread, RealizedSpread, MarketImpact, ShortBorrow, CompositeCostModel, LiquidityCap, volume needs | DROP | Cost row absent, not zero (Rule 1). |
| "Costs mandatory, no gross-first run" | KEEP, prices path only | Enforced by the price engine on hand-off. |
| Mandatory measured-vs-estimated question | TRANSLATE | Never silently default: `answer_kind`, `horizon`, `answer_start_offset`. |

### 05-engine-single-path
| Part | Verdict | Price-free form |
|---|---|---|
| `Engine(...)` constructor | TRANSLATE | `ScoreEngine(panel, signal)`; checks: required fields, SPLITS sha matches, sealed declared, horizon/embargo/sign present; capital and liquidity dropped. |
| `run(start,end,train_dates,test_dates)` | TRANSLATE | `run(blocks=...)` (D20). |
| Per-bar loop (mark to market, cash, rebalance, trades) | DROP | |
| Per-date loop | NEW | view with answer_resolved only -> scores -> quality mask -> rank IC and extra score over baseline -> shuffled tripwire. |
| BacktestResult fields, pnl, gross_pnl | DROP | D19. |
| BacktestResult / metadata | TRANSLATE | ScoreResult: per-date table, per-block table, scores frame (feeds PrecomputedSignal), metadata (start, end, n_dates, n_scored_dates, fit_windows, spec_sha256, splits_sha256, guard access log, fixed "no prices, no costs" line). |
| `summary()` 2x2 | TRANSLATE | `report()`: cumulative IC, rolling IC, IC by block with intervals, rank-autocorrelation curve; labelled axes (D23). |
| Warmup | TRANSLATE | D22. |
| Compounding, log returns, proposed vs realized weights | DROP | |
| Multiple runs need deflation | KEEP | Every run is a registry trial, counted in the deflated score. |
| "Don't recompute returns" | KEEP | Never recompute IC outside the result. |
| "+10000% means lookahead" | TRANSLATE | Shuffled-signal tripwire (D3): shuffled must score about 0 or the run is flagged. |
| Minimal cell and checklist | TRANSLATE | Dates scored, share of stocks scored, mean IC per block, tripwire result, "no sealed date touched". |

## Module 6: `skills/06-splitters.md`, `07-multipath.md` -> splitters and `run_folds`

Decisions D24-D28 (approved 2026-11-03):
- D24 (S): purge and embargo are derived, not chosen. Purge in panel dates = dates covered by `answer_start_offset + horizon`, both sides of every test segment. A smaller purge raises (leak); a larger one is allowed. Embargo after a segment is an explicit number of dates; no percentage form.
- D25 (T): three splitters. `BlockSplit` (named blocks from SPLITS, no fit, no paths) for plain scoring; `WalkForward` (inclusive `train_end`, no `train_pct`) and `CombinatorialPurgedCV` (no defaults) for fit mode only. Groups are built only over non-sealed TRAIN/VAL dates.
- D26 (U): every check runs at construction, before any fold is dispatched: required fields, SPLITS sha, sealed exclusion, purge >= derived minimum, `sign`/`horizon`/`embargo` present. Worker access logs are merged back; sequential fallback on worker error kept.
- D27 (V): `FoldResult` = per-split score tables, `path_scores` (stitched per-date IC per path), splitter, spec hash, n_splits, n_paths; no equity. `n_paths` (not `n_splits`) feeds the deflated score. Effective sample is computed per contiguous segment, never across a gap. Aggregates (mean/std/min/max across paths): mean IC, overlap-adjusted t, hit rate, extra score, top-minus-bottom spread, rank autocorrelation.
- D28 (W): splitter type, parameters and SPLITS sha go into the spec hash; mixing splitters in one trial family is flagged in the registry.

### 06-splitters
| Part | Verdict | Price-free form |
|---|---|---|
| Splitter ABC (4 methods) | KEEP | `assemble_paths` stitches per-date scores. |
| WalkForward | TRANSLATE | `train_end` inclusive kept; `train_pct` dropped; fit mode only. |
| CPCV (defaults 6/2/0/0.01) | TRANSLATE | Fit mode; all arguments required; embargo in dates. |
| Plain scoring, no fit | NEW | `BlockSplit` (D25). |
| Purge/embargo in bars | TRANSLATE | D24. |
| Groups over whole timeline | TRANSLATE | Non-sealed dates only (D25). |
| Splits vs paths | KEEP | n_paths feeds effective K. |
| Constructor checks | KEEP + extend | SPLITS sha, sealed exclusion. |
| sklearn TimeSeriesSplit / KFold | DROP | Does not cut out training dates whose answers overlap the test period. |
| Don't switch splitter mid-family | KEEP | D28. |

### 07-multipath
| Part | Verdict | Price-free form |
|---|---|---|
| MultiPathEngine(costs, liquidity, capital, cash_rate, borrow_rate) | TRANSLATE | `ScoreEngine.run_folds(panel, signal, splitter)`; money arguments dropped. |
| Late errors inside workers | TRANSLATE | D26. |
| Instance deepcopy vs factory | KEEP | Fresh signal per fold; prototype never mutated. |
| run(dates, n_jobs), joblib, sequential fallback | KEEP | Access logs merged. |
| Fit at train[-1] | TRANSLATE | View with answer_resolved only (D6). |
| Per-segment runs | TRANSLATE | Kept for per-segment effective sample (D27). |
| MultiPathResult | TRANSLATE | FoldResult (D27). |
| aggregate_metrics (15 x 4) | TRANSLATE | Price-free metrics only (D27). |
| summary() | TRANSLATE | `report()`: per-path cumulative IC overlay, histogram of per-path mean IC, labelled axes. |
| "Path is a reconstruction, not a held portfolio" | KEEP | One line in the report. |
| Don't use multipath for a single path | KEEP | Plain scoring uses `run`. |

## Module 7: `skills/08-metrics.md`, `09-selection.md` -> score report and deflated score

Decisions D29-D33 (approved 2026-11-03):
- D29 (X): the report card has fixed fields: mean score, overlap-adjusted error band (Newey-West), t-stat, hit rate (share of dates with score above 0), effective sample, extra score over the baseline, top-vs-bottom-third spread, rank autocorrelation. Nothing else is computed.
- D30 (Y): "is it real" = probability the true mean score is above a bar written before looking; error uses the effective sample, never the raw date count. `prob_above(bar)` re-tests another bar without recomputing.
- D31 (Z): replaces MinTRL: report the smallest extra score the dates in hand can reliably detect, and how many dates the bar would need (`dates_needed(bar)`).
- D32 (AA): deflated score reuses `expected_max_sr` on the estimator variance; acceptance test before trust: many random signals through it, about 5% flagged at 95%; K=1 must equal the D30 probability exactly. Fix before use if not.
- D33 (AB): every distinct spec counts as a trial (flipped sign, different mask, different neutralisation); `effective_k` merges by correlation of per-date score series, threshold a required argument. Closes the K-undercount judge finding from Numerai run 1.

### 08-metrics
| Part | Verdict | Price-free form |
|---|---|---|
| Return, CAGR, vol, PnL, costs, gross PnL, turnover (money), margin | DROP | Absent, not zero (Rule 1). |
| Sharpe, Sortino, Calmar, modified Sharpe, VaR/cVaR, drawdown, time under water | DROP | Equity-curve measures. |
| Information ratio, beta vs benchmark | DROP | Baseline handled by extra score; with prices the price engine does it. |
| `ann_factor`, `rf` | DROP | Overlap factor (horizon / step) replaces it. |
| Hit rate | KEEP | D29. |
| Sharpe SE with skew/kurtosis term and CI | TRANSLATE | Newey-West mean score band and t-stat. |
| PSR | TRANSLATE | D30. |
| MinTRL | TRANSLATE | D31. |
| psr_at / min_trl_at | KEEP | `prob_above(bar)`, `dates_needed(bar)`; bar declared before looking. |
| Calendar-year breakdown | KEEP | Per-year score table. |
| NaN is information, never 0 | KEEP | |
| plot_sharpe_distribution | TRANSLATE | Mean score with confidence band, labelled axes. |
| n_obs | KEEP + extend | Dates and effective independent count (Rule 3). |
| Each report is a registry trial | KEEP | |

### 09-selection
| Part | Verdict | Price-free form |
|---|---|---|
| dsr(returns, K, sr_variance) | TRANSLATE | Deflated score (D32). |
| expected_max_sr (False Strategy Theorem) | KEEP | Reuse needs the D32 proof. |
| K=1 equals PSR vs zero | KEEP | Acceptance test; deflated score printed at K=1 too. |
| sr_variance per-bar | TRANSLATE | Per-date variance of the estimator, units stated; fit-mode paths may supply the empirical variance. |
| effective_k | TRANSLATE | D33. |
| Sidak, Bonferroni | KEEP | Sanity checks on the overlap-adjusted p-value. |
| CPCV paths are not K | KEEP | |
| Bootstrap DSR, FDR, DSR vs non-zero bar | DROP | Sign-flip null (D2) is the cross-check. |
| rf inside DSR | DROP | Moot. |
| Don't change K mid-comparison; DSR is a probability not a flag | KEEP | |
| K source: registry first | KEEP | |

## Module 8: `skills/10-simulation.md`, `11-registry.md` -> score-form Monte Carlo and trial registry

Data check (2026-11-03, EXPLORE window only, 1.59M rows, 354 Fridays): the answer columns (`target`, `target_raw_return_60`, `target_factor_neutral_60`, `target_jupiter_60`) are five buckets with shares 5/20/50/20/5% every Friday; skew 0.000, excess kurtosis 0.125 on every Friday; bounded 0..1. The 22 decimal features have excess kurtosis -0.25..+0.33, values within about +-3.9.

Decisions D34-D38 (approved 2026-11-03):
- D34 (AC): fake-data makers: shuffled (leak null), pure noise (outputs the real bucket shape by ranking a hidden normal into 5/20/50/20/5% per date; optional Sobol; Antithetic allowed), group-factor (country effect plus noise, loadings from the real panel; replaces Multivariate), block-resampled real answers (blocks >= one horizon; keeps overlap), window replay (random windows of real signal and answer from non-sealed dates; sanity baseline, not a null), planted (known strength) with optional shock-date adapter (strength cut to 0 or flipped for a short run of dates; replaces JumpOverlay). Dropped: GARCH (no changing dispersion in the answers; returns only if a raw-return answer is added), Lambert-W (cannot change a rank score; returns only if a raw-value score is added).
- D35 (AD): power: planted strengths declared in advance; output is the share detected by the D30 rule at each strength and the smallest reliably detected effect; run stops when the error on that share is below a target declared in the spec (adaptive).
- D36 (AE): validator gate compares fake with real on answer shape (bucket shares checked exactly), overlap pattern across Fridays, stocks per date, group mix; thresholds written in the SPEC before any run, no defaults; a failing generator may run but its output is marked untrusted.
- D37 (AF): probes become self-tests of the tool, acceptance tests in the SPEC, all must pass before a real result is trusted: pure noise (about 0), planted (strength recovered), leak (signal built from the future answer must be flagged), overlap (t-stat not inflated), duplicate of baseline (extra score about 0), country-only (removed by neutralising), tied answers (average ranks used; written as an explicit rule for answers too). Fingerprint, FingerprintCache and select_generators dropped.
- D38 (AG): registry keeps SQLite index plus one parquet per trial (per-date score series), atomic write, no delete. Columns: spec hash (D17, includes sign), splitter identity (D28), SPLITS sha, data sha (from eda_guard load hashes), mean score, t-stat, effective sample, tripwire result, sealed-guard log hash, family, committed/exploratory flag, rule-file path and sha. Same spec on same data re-run is the same trial; any change is a new trial. K counts exploratory trials too, shown separately as committed and exploratory (reverses the engine rule that exploratory trials are excluded from K). The "causal graph image" becomes the pre-written rule file (the 14c decision rules written before running). `deflated_for(trial_id)` floors K at 1.

### 10-simulation
| Part | Verdict | Price-free form |
|---|---|---|
| PathGenerator ABC, same seed same data, shared random numbers | KEEP | Generators produce synthetic panels (D34). |
| Permutation | TRANSLATE | Shuffled signal within date (leak null; D3 tripwire as full null distribution). |
| Gaussian | TRANSLATE | Pure-noise maker with real bucket shape. |
| Sobol-Gaussian | KEEP, optional | Power-of-2 run counts. |
| Antithetic | KEEP | Noise and planted makers only; never block-resampled. |
| Multivariate, Sobol-Multivariate | TRANSLATE | Group-factor maker. |
| JumpOverlay | TRANSLATE | Shock-date adapter. |
| HistoricalReplay | TRANSLATE | Window replay (non-sealed dates only). |
| BlockBootstrap | TRANSLATE | Blocks >= horizon. |
| Planted | NEW | Known strength. |
| GARCH | DROP | See D34. |
| LambertW | DROP | See D34. |
| GeneratorValidator | TRANSLATE | D36. |
| Probe, ProbeBattery | TRANSLATE | D37. |
| fingerprint, FingerprintCache, select_generators | DROP | Generator set is fixed. |
| MonteCarloEngine: per-generator seed isolation, parallel with sequential debug | KEEP | Scores instead of weights and PnL. |
| run_until_converged | KEEP | D35. |
| run_batch | KEEP | `generate_scores_batch` (D14); no cost caveat. |
| PathTensorCache | KEEP | Caches synthetic panels keyed by generator config. |
| panel_from_returns | TRANSLATE | Builds a SignalPanel from arrays. |
| MonteCarloResult, 76-key aggregate, sensitivity_table | TRANSLATE | D29 metrics per generator with 5/50/95% quantiles. |
| Always include permutation and Gaussian | KEEP | |
| Negative on permutation means a leak | TRANSLATE | Shuffled score not about 0 stops the run. |

### 11-registry
| Part | Verdict | Price-free form |
|---|---|---|
| SQLite plus parquet, atomic write | KEEP | Parquet holds per-date score series. |
| Columns strategy_hash, sharpe, psr, max_drawdown | TRANSLATE | D38 columns. |
| strategy_hash and stable repr | KEEP | Spec sha256 with sign (D15, D17). |
| dataset_id_for(panel) | TRANSLATE | From eda_guard load hashes. |
| log, run, list, get, returns, returns_df | KEEP | Same shapes. |
| k(count/effective), dsr_for with K floor 1 | KEEP | `deflated_for` (D32). |
| Causal graph required else exploratory | TRANSLATE | Pre-written rule file path and sha. |
| Exploratory excluded from K | CHANGE | Counted, shown separately (D38). |
| No delete; never delete to lower K | KEEP | |
| Don't mix families across procedures | KEEP | D28. |
| Don't log a NaN result | KEEP | |

## Module 9: `skills/12-alpha-overview.md`, `13-universe.md`, `14-frequency.md`

Decisions D39-D41 (approved 2026-11-03):
- D39 (AH): the whole front half of the alpha pipeline stays in the same order (universe, frequency, clamp, EDA, signal construction, ts_transform, rank, neutralise, turnover_control, decay); rank still runs before neutralise. Only the judge changes: `ScoreEngine` replaces the price engine. Scores are never labelled tradable (Rule 2); the money verdict comes only from the price engine on hand-off.
- D40 (AI): universe = "which stocks get scored each date", a mask built from a declared column (top N of a size or liquidity column per date, ties kept, or a `group` filter; with `prices` passed the engine's dollar-volume version runs). Applies to the answer too, never uses future information. Every universe choice counts as a trial in K (D33). Effective breadth per date reported. Distinct from the D8 quality mask (data-reason exclusions).
- D41 (AJ): the date grid (`freq`) is declared. Coarsening only by stepping (D18); answers are never averaged or resampled. Features may carry a declared per-field `lag` in dates. The time shift is applied once; a pipeline shift plus a field lag raises. No default delay; `answer_start_offset` 0 (answer window starting on the feature date) needs explicit acknowledgement (Rule 5). Tick, intraday and `sum` aggregation are dropped.

### 12-alpha-overview
| Part | Verdict | Price-free form |
|---|---|---|
| Two on-ramps (spec flow, alpha pipeline) | KEEP | Pipeline is the front end; ScoreEngine is the judge. |
| 9-stage order | KEEP | D39. |
| run() + quick_test() per module | KEEP | |
| Raw alpha vectors are dollars to hold | TRANSLATE | Stages pass scores; only ordering matters. |
| Costs mandatory, DSR mandatory, evaluate is a quick filter | TRANSLATE | Deflated score mandatory (D32); score never labelled tradable; money verdict from the price engine only. |
| One stage per cell, no run-all | KEEP | |
| Winners loop | TRANSLATE | Walked in module 22; saved file is the score series. |
| Cite or don't claim | KEEP | |

### 13-universe
| Part | Verdict | Price-free form |
|---|---|---|
| Top-N by 30-bar dollar volume | TRANSLATE | Top-N per date of a declared column (market_cap_factor, adv_20d_factor, impact_cost_factor exist in Numerai); engine version when prices passed. |
| Categorical filters from static metadata | TRANSLATE | `group` column, per date. |
| Ties at rank N kept | KEEP | |
| min_periods=1 early-bar rule | DROP | No rolling window. |
| Survivorship is the panel's job | KEEP | Census (D12). |
| Thin names destroy alpha through cost | DROP | No costs; breadth reported. |
| Mask plugs into DataPanel(universe=) | TRANSLATE | SignalPanel, and masks the answer. |
| Checks: shape, no empty dates, no out-of-group names | KEEP | |
| Don't rank by share volume | TRANSLATE | Don't rank by an undeclared column. |

### 14-frequency
| Part | Verdict | Price-free form |
|---|---|---|
| tick, intraday | DROP | |
| daily/weekly/monthly resample, agg last/sum | TRANSLATE | D41. |
| delay 0/1 shift | TRANSLATE | `answer_start_offset` and per-field `lag`, no defaults. |
| FieldSpec(lag), don't double-apply PIT | KEEP | Raises on double shift. |
| delay-0 lookahead | TRANSLATE | Explicit acknowledgement. |
| Checks: leading NaN, row count, no future in bar t | KEEP | Plus leak self-test (D37). |

## Module 10: `skills/14b-data-clamp.md`, `14c-eda.md`

Decisions D42-D44 (approved 2026-11-03):
- D42 (AK): clamp stays as an optional step with two directions: along time per stock (rolling `mu +- k*sd`, `trailing=True` stays the default so an outlier cannot widen its own band) and across stocks per date (new, for raw-value panels). `k` and `window` are required arguments, no defaults. Never applied to the answer. Clipped values are flagged, never dropped; the clipped count goes into the census (D12). On Numerai it should read 0 (features are bounded ranks), and that is itself a check.
- D43 (AL): EDA method kept: claims before code; decision rule (supported / refuted / inconclusive criteria) written to a hashed rule file (D38) before running, and the engine refuses a verdict without it. Anything that predicts the answer, even a single feature, is a signal: it goes through `ScoreEngine` and counts in K, not through an EDA cell. EDA runs only on the EXPLORE window. A parameter that EDA picked cites the cell that picked it (`chosen_from` in the spec). `signal_eval` provides scoring, not a generic EDA module.
- D44 (AM): the ten-question decomposition floor stays and every report states which questions were answered. Question 9 (economics) prints "UNTESTED: needs prices" in every price-free report. Time-series tools (ADF, Hurst, cointegration, OU, ARCH, regime switching) stay as free library tools in EDA cells, not part of the module. "Run on returns not levels" becomes "compare within each date, never raw levels pooled across dates". "Never diagnose one side of the book" dropped.

### 14b-data-clamp
| Part | Verdict | Price-free form |
|---|---|---|
| Rolling clip along time per asset | KEEP, optional | No-op on Numerai (bounded ranks). |
| trailing=True default | KEEP | |
| Same clip across stocks within a date | NEW | Raw-value panels. |
| k=5, window=24 defaults | CHANGE | Required arguments. |
| Applies to prices, volume, returns | TRANSLATE | Feature fields only; never the answer. |
| Clip, don't drop rows | KEEP | Flagged. |
| Corporate actions are the fetch's job | KEEP | |
| Contrast with turnover_control clamp | KEEP | |
| Checks: shape, warm-up, no new NaNs | KEEP | Plus clipped count in census. |
| MAD instead of std | DROP | |

### 14c-eda
| Part | Verdict | Price-free form |
|---|---|---|
| Hypothesis-driven, not exhaustive-by-default | KEEP | |
| Step 1 decomposition into sub-claims | KEEP | |
| Ten-question floor | TRANSLATE | Nine map directly; question 9 untested (D44). |
| Step 2 time-series tool table | KEEP as library tools | |
| Claim types that carry over | KEEP | IC at several horizons, quantile sorts, group differences, stability, monotone in Y. |
| Run on returns, not levels | TRANSLATE | Within each date. |
| Never diagnose one side of the book | DROP | |
| Step 3 one cell per sub-claim, rule before running | KEEP | Hashed rule file (D43). |
| Step 4 hypothesis-update cell, leads not chased | KEEP | REPORT belief table. |
| Exhaustive within the hypothesis | KEEP | |
| Validating signal output after construction | KEEP | Line between EDA and scoring (D43). |
| Backtesting a 1-line signal is not EDA | TRANSLATE | ScoreEngine, a trial. |
| No generic eda.py | KEEP | |
| Parameters EDA touched cite the cell | KEEP | `chosen_from`. |
| Ask before heavy dependency | KEEP | |

## Module 11: `skills/15-signal-construction.md`, `15b-ts-transform.md`, `16-neutralisation.md`, `17-rank.md`

Decisions D45-D48 (approved 2026-11-03):
- D45 (AN): four ways to build a signal: a named feature, a feature's change over a lookback (in panel dates), a composite (sign-aligned average of named features, signs frozen from EXPLORE), or a custom function. `mean_reversion` and `momentum` (log returns) only when `prices` is passed. `fn` receives the date view, never the whole frame. "+" means predicts a higher answer, with `sign` frozen (D15). A vectorised whole-table version is allowed only if it passes the truncation test: recompute with data cut at random dates; any difference in scores up to the cut raises.
- D46 (AO): own-history transforms zscore, rank, scale, quantile (gaussian/uniform/cauchy) all stay; window `d` counted in panel dates, trailing only, `d >= 2`; a window with gaps needs a declared minimum count of valid dates (`min_obs`), else NaN; `d` is required and counts as a trial in K; zero-std or flat window gives NaN.
- D47 (AP): neutralising keeps group demeaning (market, group column per date, per-date buckets via `bucket(field, n)`) and adds regression neutralising against declared panel columns, same date only (no lookahead). `proportion` is a required argument (1.0 = fully neutralised). A missing group label raises (exclusion is explicit via the D8 quality mask). `neutralise_against` (removed from the signal) stays separate from `baseline` (extra score measured over a model); both are reported when both are set. Order: rank first, then neutralise. Checks: group sums about 0; for regression, the residual's correlation with each neutralising column about 0.
- D48 (AQ): rank keeps winsor+scale to [-1,+1] per date with `low_pct` and `high_pct` as required arguments (no 5/95 default), and adds `ordinal` (average ranks scaled to [-1,+1]) and `gauss_rank`. The report shows the share of values pinned at +-1 per date (tail ties change the score). An all-tied date has undefined IC (NaN, not scored), not 0. `N_t == 0` gives NaN, `N_t == 1` gives 0; `low_pct >= high_pct` raises.

### 15-signal-construction
| Part | Verdict | Price-free form |
|---|---|---|
| mean_reversion, momentum | KEEP, prices only | D45. |
| fundamental (field change over lookback) | KEEP | Any feature field, lookback in panel dates. |
| custom fn | KEEP | Main path; receives the date view. |
| Feature-based constructors | NEW | Named feature, composite. |
| "+ means long" | TRANSLATE | Predicts a higher answer; `sign` frozen. |
| "Don't peek ahead" | TRANSLATE | Structural plus truncation test. |
| Warm-up NaN rows | KEEP | `min_history` (D22). |
| Log returns only | KEEP | Price types only. |

### 15b-ts-transform
| Part | Verdict | Price-free form |
|---|---|---|
| zscore, rank, scale, quantile | KEEP | D46. |
| First d-1 rows NaN, d >= 2 | KEEP | |
| Zero-std or flat window gives NaN | KEEP | |
| Gaps from stocks that vanish and return | NEW | `min_obs`. |
| Which axis, own history or peers | KEEP | Asked in the announcement. |
| Don't standardise over a window longer than the edge lives | KEEP | |

### 16-neutralisation
| Part | Verdict | Price-free form |
|---|---|---|
| market | KEEP | |
| Static column | TRANSLATE | `group` column, per date. |
| labels / bucket | KEEP | |
| Continuous-factor regression | NEW | Panel columns, same date (D47). |
| Missing group label raises | KEEP | |
| Single-asset groups become 0 | KEEP | |
| Order rank then neutralise | KEEP | |
| Checks: group sums about 0 | KEEP | Plus residual orthogonality for regression. |

### 17-rank
| Part | Verdict | Price-free form |
|---|---|---|
| Winsor + scale to [-1,+1] per date | KEEP | |
| Defaults 5/95 | CHANGE | Required arguments. |
| Ordinal rank | NEW, option | Average ranks. |
| Gaussian rank | NEW, option | |
| N_t 0 / 1 / all-tied | TRANSLATE | All-tied date not scored (D48). |
| Order before neutralise; low_pct >= high_pct raises | KEEP | |

## Module 12: `skills/19-decay.md`, `20-evaluate.md`

Decisions D49-D51 (approved 2026-11-03):
- D49 (AR): decay keeps `sma`, `linear`, `ema` (span `lambda = 2/(window+1)`); `window` is required, in panel dates, trailing only, counts as a trial in K; gaps use the D46 `min_obs` rule. The effect is measured as rank autocorrelation before and after (D29), not money turnover. New diagnostic: staleness curve (score of the signal as it was k dates ago against today's answer, EXPLORE only) to pick the window. The D47 neutrality checks run on the final signal, because averaging past scores can break neutrality. Order after turnover control is pending `17b`/`18`.
- D50 (AS): `evaluate.run` is not reimplemented. Without `prices`, `ScoreEngine` is the judge and no P&L figure exists (Rule 1). With `prices`, the score runs first, then the hand-off passes through to both modes (`pdf` quick scorecard and `engine` MetricsReport) unchanged. `book_size`, `cost_bps` (non-zero, stated, from real quotes) and `ann_factor` (252 vs 365) are required arguments, no defaults. Rebalance step and holding period are explicit; a mismatch with the answer horizon is flagged, and the effective sample for daily P&L is reported separately from the 60-day answer overlap. Result labelled "quick score, not verdict"; the money verdict needs the full price engine path (module 23).
- D51 (AT): the hand-off cuts the price window to non-sealed dates; a sealed date in the prices raises, with the same one-time human unlock as D11. A supplied answer and price-derived forward returns are never mixed; if both exist their agreement is reported.

### 19-decay
| Part | Verdict | Price-free form |
|---|---|---|
| sma, linear, ema with one window | KEEP | D49. |
| Gaps | NEW | `min_obs`. |
| "Lower turnover" as purpose | TRANSLATE | Rank autocorrelation before and after. |
| Window longer than the real horizon decays the edge | KEEP | |
| Order after turnover control | KEEP | Pending `17b`/`18`. |
| Don't mix flavours across compared alphas | KEEP | |
| Checks | TRANSLATE | Autocorrelation higher, same NaN rule, same sign. |
| Staleness curve | NEW | EXPLORE only. |
| Neutrality after averaging | NEW | Checks on the final signal. |

### 20-evaluate
| Part | Verdict | Price-free form |
|---|---|---|
| evaluate.run(...) | KEEP, prices only | Hand-off, not reimplemented. |
| Without prices | REPLACED | ScoreEngine; no P&L. |
| pdf mode quick scorecard | KEEP, passes through | The small first backtest. |
| engine mode | KEEP, passes through | |
| Positions scaled to gross book | KEEP | Price side builds them. |
| pnl = pos[t-1] * ret[t] | KEEP | Checked on hand-off. |
| cost_bps | KEEP | Required, non-zero. |
| ann_factor | KEEP | Required. |
| Quick score, not verdict | KEEP | Label (D50). |
| No zero-cost headline | KEEP | |
| Hand-off alignment | NEW | Explicit rebalance step and holding period (D50). |

## Module 13: `skills/21-correlation.md`, `22-winners.md`

Decisions D52-D53 (approved 2026-11-03):
- D52 (AU): three price-free comparisons: score correlation (per-date rank correlation of two signals' scores on common stocks over the last `d` dates), change correlation (date-to-date score changes), IC-series correlation (pearson, temporal recent-weighted cosine, sign agreement, block-mean). The IC-series correlation is printed next to its by-chance level from the shuffled maker (unrelated signals face the same answers). Correlation to the baseline model is always reported when a baseline is declared. Thresholds are written in the spec before looking, no defaults (the book's 0.7 / 0.3 are for P&L). The tool prints numbers against the declared thresholds and never prints REJECT / KEEP / BORDERLINE; the user decides. An empty pool prints "uniqueness untested: no pool", not a pass. The pool is the curated `winners/` folder only; the registry's K uses all trials (different job). Dates and stocks are aligned before correlating.
- D53 (AV): promotion only on the user's explicit say. Winner folder `<date>_<slug>` (no overwrite): `notebook.ipynb`, `alpha_card.md`, `scores.parquet` (the frozen signal frame with its spec hash), `ic_series.parquet`; `pnl.parquet` and `positions.parquet` only if the hand-off ran. The card carries: idea, universe, frequency (`answer_start_offset`, `horizon`), signal, rank/neutralise, decay, data and SPLITS hashes, the D29 report card with effective sample, deflated score and K, tripwire and self-test status, the fixed "no prices, no costs: not evidence a strategy makes money" line, economics "UNTESTED: needs prices", correlation to the pool at promotion, and TEST status ("sealed", or "unlocked on date X by unlock Y"). Promotion never opens TEST and never submits anything.

### 21-correlation
| Part | Verdict | Price-free form |
|---|---|---|
| pearson | TRANSLATE | IC-series correlation. |
| temporal | KEEP | Same, on IC series. |
| weekly | TRANSLATE | Block-mean correlation. |
| sign | TRANSLATE | IC sign agreement per date. |
| position | TRANSLATE | Score correlation. |
| trading | TRANSLATE | Score-change correlation. |
| Outputs max_corr, t_corr, avg_score, pairwise, histogram | KEEP | |
| Thresholds 0.7 / 0.3 | CHANGE | Declared in the spec. |
| REJECT / KEEP / BORDERLINE | DROP | Numbers only. |
| Empty pool auto-passes | CHANGE | "untested". |
| Pool is winners only | KEEP | |
| Align before correlating | KEEP | |
| Baseline correlation | NEW | Always when baseline declared. |
| Null level for IC-series correlation | NEW | From shuffled maker. |

### 22-winners
| Part | Verdict | Price-free form |
|---|---|---|
| Never auto-promote | KEEP | |
| Folder per winner, no overwrite | KEEP | |
| notebook.ipynb, alpha_card.md | KEEP | |
| pnl.parquet, positions.parquet | TRANSLATE | scores.parquet, ic_series.parquet; P&L only if hand-off ran. |
| Pool correlation uses engine's real series | KEEP | Hand-off winners. |
| Card recipe fields | KEEP | Delay becomes answer_start_offset and horizon. |
| Card metrics net of cost | TRANSLATE | D29 report card with deflated score and K. |
| No zero-cost metrics | TRANSLATE | Fixed no-prices line. |
| Card correlation to pool | KEEP | |
| Card engine verdict | TRANSLATE | Deflated score, K, economics untested. |
| Card TEST status | NEW | |
| Re-loadable via load_pool | KEEP | |

## Module 14: `skills/17b-cost-aware-construction.md`, `18-turnover-control.md`, `23-engine-onramp.md`

Decisions D54-D56 (approved 2026-11-03):
- D54 (AW): `17b` drops out (QP, Garleanu-Pedersen, MPC, swap vector: all need covariance, swap and a solver). Not reimplemented. On the hand-off the weights come from a simple declared rule, or the user passes a weights frame built with the existing optimizer. No cost-blind optimizer is offered; the hand-off uses one cost object. "Slow-decay signals weighted more" is kept only as a pointer to the staleness curve (D49).
- D55 (AX): turnover control keeps `clamp` (across dates on the signal, `k` and `window` required, D42), `hump` (sticky signal) and `trade_when(trigger, exit)` (exit wins on the same date; NaN means not scored that date) as signal-shaping options. `ema` and `linear` are the same functions as `decay`: one implementation, turnover-control names kept as aliases. The effect is reported as rank-autocorrelation gain against score (IC) lost, each variant a trial in K. Held (stale) scores: the share per date is reported. `trigger` and `exit` frames must pass the truncation test (D45). Order: turnover control, then decay (resolves D49).
- D56 (AY): the hand-off bridge: scores to weights by an explicit rule (centre, then gross-normalise; all-positive scores are flagged as a long-only book and need an explicit choice); `PrecomputedAlpha(weights)` carries the spec sha256 (D17); `execution_delay` and `rebalance_frequency` are explicit and matched to the panel grid and `step` (weekly scores into a daily engine need a declared hold between dates); a pipeline delay plus a field lag raises (D41); `CompositeCostModel` is required (PROTOCOL 6, from real quotes); price columns must match the panel's stocks exactly and dates must match, or it raises (no silent fill; ticker-to-price matching stays out of scope, D9); sealed dates are excluded from `MultiPathEngine` (D51); the P&L-side deflation uses the shared registry K (every score-mode trial counts too) and is labelled separately from the score-mode deflated score. The money verdict comes only from this path.

### 17b-cost-aware-construction
| Part | Verdict | Price-free form |
|---|---|---|
| cost_aware QP, garleanu_pedersen, MPC fusion, Swap vector | DROP | D54. |
| One Swap object for optimizer and engine | KEEP, hand-off only | One cost object. |
| Cost-blind optimization can hurt | KEEP, hand-off only | Not offered. |
| Slow-decay signals weighted more | KEEP as pointer | Staleness curve. |

### 18-turnover-control
| Part | Verdict | Price-free form |
|---|---|---|
| Purpose: trading cost | TRANSLATE | Autocorrelation gain vs IC lost. |
| clamp | KEEP | D42 arguments. |
| hump | KEEP | Sticky signal. |
| trade_when | KEEP | NaN is not scored. |
| ema, linear | MERGED | Aliases of decay. |
| Stacked methods add lag | KEEP | Each variant a trial. |
| Order | KEEP | Turnover control then decay. |
| Checks | TRANSLATE | hump and trade_when behaviours. |
| Held values go stale | NEW | Share reported. |
| trigger and exit frames | NEW | Truncation test. |

### 23-engine-onramp
| Part | Verdict | Price-free form |
|---|---|---|
| Signal to weights, gross 1 | KEEP, hand-off | Explicit rule. |
| All-positive scores | NEW | Flagged. |
| PrecomputedAlpha | KEEP | Carries spec sha. |
| rebalance_frequency | TRANSLATE | Explicit, matched to grid. |
| Delay upstream, lag 0 | KEEP | execution_delay explicit; double shift raises. |
| CompositeCostModel mandatory | KEEP | Required. |
| Engine, summary, MultiPathEngine, dsr with K | KEEP | Shared registry K, labelled separately. |
| Prices must line up | NEW | Exact match or raises. |
| Sealed dates | KEEP | Excluded. |
| Quick score is not the verdict; don't under-count K | KEEP | |

## Change log after the walk

Decision D57 (user's call, 2026-11-04, after the A.4 finding in BUILD_LOG): the overlap-adjusted t is kept as printed (mean, se, t, n_eff do not change). Two things are added beside it, for the score and for the extra score:
- `t_bar`: the two-sided 5 percent bar for |t| from the fixed-b null. The null is simulated: iid normal series with the same date positions (same contiguous segments), the same lag and the same Bartlett estimator, 20000 draws. Bigger bar than 1.96 when the sample is short. `p_fixed_b` is the two-sided p-value of the observed t against that null.
- `p_signflip`: two-sided p-value from sign-flipping whole blocks of `nw_lag` dates (the engine's own required `seed`), 2000 draws.
Both are numbers against a threshold written here (5 percent), not verdicts (D52). Whether they agree is printed. The A.4 persistent-signal test is re-run on the fixed-b and sign-flip rates; whatever those rates are is written up, and no tolerance is changed.

Decision D58 (user's call, 2026-11-04, after the A.4 diagnosis in BUILD_LOG): for now the error estimate is left as it is (option 3). Every score report carries a fixed note that for a slow, persistent signal the printed t is about 1.3 times too big and the p-values (plain, fixed-b, sign-flip) should be read as roughly double. No number changes. FUTURE BUILD (not scheduled): take the bar from a simulated null that matches the signal's own rank autocorrelation instead of iid noise, so the persistence bias is corrected where it arises; success test = the persistent-signal null rate in A.4b lands in 5 +/- 1 percent (the two strict xfails in tests/test_stage3.py flip to pass and are then removed). Diagnosis numbers: BUILD_LOG 2026-11-04 "A.4 diagnosis".

Decision D59 (user's call, 2026-11-05: "Improve the fake data and investigate shuffled results", after the Numerai base-model run where the noise maker missed the validator on overlap (C1 0.0526 vs 0.05) and stocks per date (C3 12.2 vs 10 percent), and the group maker missed overlap by 0.25):
- The fake answer's week-to-week overlap is no longer fixed to a flat window. Makers `pure_noise`, `planted`, `baseline_duplicate`, `group_factor` take a required `answer_weights` (length = horizon): the hidden answer on a date is the weighted sum of the next `horizon` noise pieces. Equal weights give exactly the old maker (same numbers, same seeds). `fit_answer_weights(real_answer, horizon)` fits the weights to the real answers' overlap pattern at lags 1..horizon-1 (exact mapping from hidden correlation to bucketed rank correlation, then least squares). Fitted on non-sealed dates only, by the caller.
- The group maker's country effect now moves through time with the same window (it was fresh every date), so the group fake overlaps like the real answers. This changes A6's fake data.
- backtest-routine sizes the fake data per block (that block's dates, median stocks per date, signal persistence and fitted weights) and runs the validator, self-tests and power per block. The noise maker is trusted only if it passes in every block. No tolerance changed.
- Block-resampled null: investigated, not changed (BUILD_LOG 2026-11-05 "Block-resampled null on Numerai"). Any change waits for the user's call.

Decision D60 (user's call, 2026-11-07: "yh go with fix b, do the test correction too", after self-test A5 failed on the n-eda-numerai TEST block: a noisy copy of the baseline showed extra +0.0015, 2.4 standard errors, and the same sign in all 7 earlier blocks):
- Cause (BUILD_LOG 2026-11-07 "A5 bias"): the extra score was the partial correlation of the ranks given the baseline's rank, which removes only a straight line in the baseline's rank. The rank-space link between a signal and the baseline is curved, and the curved part leaked into the extra. Simulated with true extra 0: +0.0043 (copy, normal noise), +0.0040 (fat-tailed), -0.0025 (curved answer link); either sign.
- Change: the extra score is now the correlation of the signal's rank and the answer's rank after both have a piecewise-linear function of the baseline's rank removed (least squares per date, intercept, slope and hinges at the 9 interior tenths of the baseline's rank scaled to 0-1: 10 pieces). The 10 is fixed here and never tuned to a result. Same in the plain and the clean (quality-masked) extra. Simulated, the same worlds give +0.0009, +0.0007, +0.0002 (each within 1.2 standard errors of 0); a signal with real skill of its own scores 0.1775 against 0.1773 before.
- Acceptance: A5 passes on the n-eda-numerai TEST-sized fake data; a test pins that a noisy copy of a baseline scores about 0 extra and that an independent signal's extra is unchanged in expectation.
- Every extra number from before D60 is superseded. backtest-routine reruns are recorded in its SPEC (D-Q14), including a labelled method correction on the already-opened n-eda-numerai TEST block (user's call, same message).

## Arguments collected so far (no defaults unless stated)

`horizon`, `answer_start_offset`, `freq`, `embargo` (derived from horizon, overridable), `neutralise_against`, `baseline` (optional),
`group` (optional), `prices` (optional; see BUILD_BRIEF "Optional prices"), `answer_kind` (supplied column or derived from prices,
declared once), `quality` (optional mask), `sealed` (blocks that fit/score/view calls may never touch without the human's one-time
unlock), `allow_snap` (default False).

## Still to walk

Nothing. The walk is complete (14 modules, D1-D56). Next: SPEC.md via the `/spec` interview, then CLAUDE.md for the extension, then `/verify`.
