# SPEC - price-free signal evaluation (`signal_eval`)

Status: APPROVED 2026-11-03 (open items P1-P4 approved by the user as proposed). Nothing here is built yet.

**Source-of-truth rule.** The decisions and per-module verdicts live in `MODULE_WALK.md` (D1-D56, with dates and the user's calls).
This spec does NOT restate them. Where it says "D17" it means the full text of D17 in that file. If the two ever disagree,
`MODULE_WALK.md` wins and this spec is fixed. The brief (why, who else is in the space, rules, scope) is `BUILD_BRIEF.md`.

## 1. Goal

Evaluate a **ranking signal against an answer column with no prices**: per (stock, date) a signal score, the answer it tries to
predict, optionally a baseline model, a group label and a quality mask. Report how well it ranks, how much it adds beyond the
baseline, how stable that is block by block, and how fast the ranking changes - under the engine's own discipline (rules written
before looking, data hygiene, blocks with purge and embargo, a count of everything tried, sealed holdout years).
With an optional `prices` argument, run the same score evaluation first, then hand off to the existing price engine for P&L.

## 2. Non-goals (BUILD_BRIEF "Scope", D9)

- Portfolio construction and P&L: the existing price engine owns them; this tool only hands off.
- Matching Numerai's anonymous tickers to a price source (separate data-identity project).
- Live submission or upload to Numerai.
- Any P&L, Sharpe, IR, return, drawdown or cost figure in score mode. Absent, not zero (Rule 1).
- Changing `DataPanel`, `data_hygiene.py`, `evaluate.py` or any existing engine file (D1, D13). Reuse by import only.

## 3. The five rules (BUILD_BRIEF; every acceptance test traces to one of these)

1. No P&L-type figure unless prices were passed. 2. No score reads as tradable: fixed line "no prices, no costs, no capacity: not
evidence a strategy makes money". 3. Effective sample always reported, never the date count alone. 4. Sealed years stay sealed
(D6, D10, D11). 5. No silent assumption about the answer's start date or horizon (explicit arguments, no defaults).

## 4. Files and interfaces

**PROPOSED layout** (open item P1; confirm or change). All under `backtest_engine2/signal_eval/`, importable as a sibling package;
nothing inside `backtest/` is edited. "Walk" column = where the behaviour is specified.

| File | Holds | Walk |
|---|---|---|
| `panel.py` | `SignalPanel`, `SignalView`: wide date x asset frames, lazy by name, `as_of` errors on a missing date, per-field `lag`, `answer_resolved` view | D1, D5, D6, D7, D41 |
| `signal.py` | `Signal` (`generate_scores(view, t)`, `generate_scores_batch`, `sign`, `fit`), `PrecomputedSignal(frame, spec_sha256)`, spec hashing | D14-D17, D45 |
| `guard.py` | declared SPLITS file + sha, sealed blocks, every-request-inside-a-slice check, `SEALED_UNLOCK.json` pointer protocol, access log | D6, D10, D11 |
| `signal_hygiene.py` | census (`coverage`, `declare_split`), constant share, value set, duplicates, gaps, shuffled-signal tripwire | D3, D12, D13 |
| `splitters.py` | `BlockSplit`, `WalkForward`, `CombinatorialPurgedCV`; derived purge, explicit embargo | D24-D28 |
| `engine.py` | `ScoreEngine.run(blocks=...)`, `run_folds(splitter)`, `ScoreResult`, `FoldResult`, construction-time checks | D19, D20, D22, D23, D26, D27 |
| `metrics.py` | report card, Newey-West error, `prob_above(bar)`, `dates_needed(bar)`, per-year table, rank autocorrelation | D29-D31 |
| `selection.py` | deflated score, `effective_k`, Sidak/Bonferroni sanity checks, block sign-flip null | D2, D32, D33 |
| `simulation/` | makers (shuffled, noise, group-factor, block-resampled, window replay, planted, shock-date), validator gate, self-tests, power runner, adaptive stopping, cache | D34-D37 |
| `registry.py` | SQLite + parquet trial store, `deflated_for`, committed vs exploratory K | D38 |
| `pipeline/` | `universe`, `clamp`, `construct`, `ts_transform`, `rank`, `neutralise`, `shape` (clamp/hump/trade_when), `decay` | D39-D48, D55 |
| `correlation.py` | score, change and IC-series correlation, null level, baseline correlation | D52 |
| `winners.py` | promotion procedure, alpha card, `scores.parquet`, `ic_series.parquet` | D53 |
| `handoff.py` | scores to weights by explicit rule, `PrecomputedAlpha`, price/panel alignment check, sealed cut, separate deflation label | D50, D51, D54, D56 |
| `report.py` | `report()` with labelled axes, fixed Rule-2 line, economics "UNTESTED: needs prices" | D23, D44 |
| `tests/` | unit tests, the self-tests (section 7), the acceptance run | section 7 |

## 5. Key decisions

All in `MODULE_WALK.md`. Index by area (IDs only):

- Data and panel: D1, D5, D7, D8, D12, D13, D18, D40, D41.
- Sealing and hygiene: D6, D10, D11, D12, D42 (clamp never on the answer).
- Signal contract and construction: D14-D17, D45, D46, D47, D48, D49, D55.
- Blocks, folds, purge: D24-D28.
- Statistics: D2, D29-D33.
- Monte Carlo and self-tests: D3, D4, D34-D37.
- Registry and K: D33, D38.
- Process and reporting: D23, D43, D44, D52, D53.
- Hand-off to prices: D9, D50, D51, D54, D56.
- Arguments with no defaults: the list "Arguments collected so far" at the end of `MODULE_WALK.md`, plus those added by D42, D46-D49, D56.
  Rule: a missing required argument raises at construction (D26); the tool never fills one in.

## 6. Edge cases (each needs a test)

Answer: five fixed buckets, most stocks tied (50% in the middle): average ranks for ties in scores AND answers; an all-tied date is
not scored (NaN), never 0 (D14, D48). Stocks that vanish and return: gaps handled by `min_obs`, never forward-filled (D46).
A stock with two countries: group label per date; a missing label raises (D47). Dates before `min_history`: NaN with a reason,
share reported (D22). `as_of` on a missing date: error (D7). A request that straddles a sealed block: raises, even partly (D10).
An unlock file that is spent, mismatched or typed by hand: refused (D11). A purge smaller than derived: raises (D24).
Conflicting window arguments: raises (D20). Pipeline delay plus field lag: raises (D41). Prices that do not match the panel's
stocks or dates: raises (D56). A constant signal: reported, not scored as 0 (D12). A signal built from the future: caught by the
truncation test (D45) and the leak self-test (D37). Empty winners pool: "uniqueness untested" (D52). K below 1: floored at 1 (D38).
Large panel: frames load by name, never all 1,040 features at once (D5).

## 7. Acceptance criteria

The tool is not trusted for a real result until ALL of these pass. Tolerances are PROPOSED (open item P2).

**A. Self-tests (D37), each on synthetic data from the makers (D34):**
1. Pure noise: mean score within 2 standard errors of 0.
2. Planted strength: recovered within 2 standard errors of the planted value, at each planted strength written in the run spec.
3. Leak: a signal built from the future answer is flagged by the tripwire (D3) and the truncation test (D45).
4. Overlap: with answers overlapping by the horizon, the reported t-stat is not inflated: the null rejection rate stays within the
   tolerance in B.1 when the effective sample is used.
5. Duplicate of the baseline: extra score within 2 standard errors of 0.
6. Country-only signal: removed by group neutralising (score within 2 standard errors of 0 after).
7. Tied answers: average ranks used; score equals a hand-computed reference on a small fixed example.

**B. Deflated score proof (D32):**
1. Over N = 2000 random null signals, the share flagged "real" at the 95% level is 0.05 +/- 0.01.
2. At K = 1 the deflated score equals the D30 probability to 1e-9.
3. It is monotone increasing in K for the luck level, and decreasing in K for the deflated score, on a fixed signal.
4. The block sign-flip null agrees with the closed form within the tolerance in B.1.

**C. Guard (D10, D11), adversarial:** a fit, score, view and load on a sealed date each raise; so does a request straddling the edge;
a hand-typed unlock token is refused; a valid unlock works once and the second use is refused; changing the SPLITS file changes the
recorded sha. A worker process that touches a sealed date is still recorded in the merged log (D26).

**D. Reporting:** every score-only output carries the Rule-2 line; no price-side field exists on `ScoreResult` (D19); every plot has
labelled axes (D23); effective sample appears next to every t-stat (Rule 3); economics prints "UNTESTED: needs prices" (D44).

**E. Hand-off (D56):** on a small synthetic panel with prices, scores to weights to the price engine reproduces a hand-computed
P&L; a sealed date in the prices raises; a cost model is required.

**F. First real run (open item P3), re-score the five Numerai candidates** from `eda-routine/runs/2026-10-29_numerai-v6-confounders`
(needs D: connected, EXPLORE/C1/C2/C3 and VAL windows only; TEST stays sealed). Extra score over the benchmark per block must match
the run's REPORT within a proposed 0.001 absolute:

| idea | C1 / C2 / C3 | VAL |
|---|---|---|
| F1 momentum_52w | +0.0151 / +0.0086 / +0.0096 | +0.0017 |
| F2 market_cap | +0.0087 / +0.0065 / +0.0073 | +0.0075 |
| F3 top-300 blend | +0.0084 / +0.0085 / +0.0127 | +0.0130 |
| F4 strength blend | +0.0071 / +0.0083 / +0.0085 | +0.0044 |
| F5 charisma blend | +0.0184 / +0.0117 / +0.0069 | +0.0078 |

A mismatch is investigated and written up, never tuned away. The run's own definitions (baseline, neutraliser, mask) must be
reproduced exactly; if the old code's definition turns out to differ from the walk's, that is a finding for the user to decide.

**G. Registry (D33, D38):** the same spec on the same data twice counts as one trial; any change is a new trial; exploratory trials
count toward K and are shown separately.

## 8. Build order (PROPOSED, open item P4)

Each stage ends with its own tests passing before the next starts (the repo's one-step rule applies to the build too).
1. `guard.py`, `signal_hygiene.py`, `panel.py` (the safety floor; acceptance C and part of A).
2. `signal.py`, `splitters.py`, `engine.py`, `metrics.py` (plain scoring; acceptance A.1, A.2, A.7, D).
3. `simulation/` makers and self-tests (acceptance A in full).
4. `selection.py`, `registry.py` (acceptance B, G).
5. `pipeline/` stages and `correlation.py`, `winners.py`.
6. `handoff.py` (acceptance E).
7. Acceptance F, the Numerai re-score.

## 9. Open items

Approved by the user 2026-11-03, as proposed:
- P1: package location and file layout (section 4).
- P2: tolerances: N = 2000 null signals, 0.05 +/- 0.01, 2 standard errors, 1e-9 identity (section 7).
- P3: the Numerai re-score (7.F) is the first real run, with a 0.001 match tolerance (a guess, to be revisited if the old code's definitions differ).
- P4: build order (section 8).

Still open (do not block the build):
- P5 (from the brief, not checked): Numerai terms of use for this tooling; whether `numerai_corr` and `correlation_contribution`
  equal our incremental score; Alphalens bucketed-answer support; Grinold and Kahn read directly. None blocks the build; P5-2 matters
  for any comparison with Numerai's own numbers.
- P6: whether `expected_max_sr` behaves on an IC variance. Not an open question to decide: acceptance B settles it by test.
