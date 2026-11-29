# BUILD_LOG - signal_eval unattended build (started 2026-11-03)

Run tests from `C:\Users\User\backtest_engine\backtest_engine2` (NOT from inside `signal_eval/`: a module named `signal.py` in the
cwd would shadow the stdlib `signal`): `python -m pytest signal_eval/tests -q`.

## ASSUMPTIONS (naming / layout / detail choices, most conservative reading, logged as they arise)

1. Helper module `_rank.py` (per-date average ranks, masked row-wise correlations) is added to the section 4 layout; it is shared
   plumbing for stages 1-5. Reason: the tripwire (stage 1) needs the rank-IC kernel before `metrics.py` exists.
2. Horizon, `answer_start_offset`, purge and embargo are counted in steps of the declared `freq` grid (not in rows present), so a gap
   between slices counts as the calendar time it is.
3. The SPLITS file is JSON: `{"slices": [{"name", "from", "to_exclusive", "sealed": bool}, ...]}` (sealed blocks are slices too).
4. Unlock tests use a synthetic SPLITS file in a temp folder and a fixture file named `unlock_fixture.json`; the name
   `SEALED_UNLOCK.json` is never created or written by the build (CLAUDE.md). The guard takes the pointer path as an argument.
5. Ranks are taken per date over each column's own present rows (average ranks), and correlations then use the rows common to the
   columns involved. This is how the old Numerai run (`icengine.py`) did it; kept so the stage 7 comparison is like for like.
6. Top and bottom third: by average-rank percentile `(rank - 0.5) / n`; top is `>= 2/3`, bottom is `< 1/3`.

## Stage 1 - guard.py, signal_hygiene.py, panel.py (acceptance C, part of A)

Steps:
1. Package skeleton, conftest (paths), `_rank.py` kernel.
2. `guard.py`: SPLITS load + sha, slice/sealed check, access log + merge, unlock pointer protocol.
3. `signal_hygiene.py`: census, `declare_split`, constant share, value set, duplicates, gaps, shuffled-signal tripwire.
4. `panel.py`: `FieldSpec`, `SignalPanel`, `SignalView`, `as_of`, `answer_resolved`, per-field lag, sealed refusal.
5. Tests for each; run; fix; log.

Result stage 1: DONE. Files: `__init__.py`, `_rank.py`, `guard.py`, `signal_hygiene.py`, `panel.py`, `tests/conftest.py`, `tests/test_stage1.py`.
Tests: 30 passed (guard 12: sealed raise for load/fit/score/view, straddle, outside-slice, multi-slice, typed token, forged file, one-time
unlock, spec/blocks tie, SPLITS sha, worker log merge; hygiene 5; panel 13). Surprises: none. Note the shuffled-signal tripwire (D3)
cannot flag a leaked signal by itself (shuffling destroys a leak); the leak self-test (A.3) is therefore covered by the truncation test
(D45) plus a plausibility cap on the real mean IC (PROTOCOL s5 "IC within +-0.2"), added to the engine in stage 2 as a required
argument `ic_cap`. See ASSUMPTIONS 7.

7. (added stage 1) Tripwire = shuffled-signal |z| > `tripwire_z` OR real |mean IC| > `ic_cap` (both required engine arguments).
   Reason: a shuffled leaked signal scores 0, so D3 alone cannot catch a leak; PROTOCOL s5 gives the +-0.2 plausibility bound.

## Stage 2 - signal.py, splitters.py, engine.py, metrics.py (acceptance A.1, A.2, A.7, D)

Steps: (1) metrics: pooled Newey-West with segments, effective sample, card, prob_above, min_detectable, dates_needed, per-year, rank autocorr;
(2) Signal contract, NamedFeature, PrecomputedSignal, truncation_test; (3) BlockSplit / WalkForward / CPCV with derived purge;
(4) ScoreEngine.run(blocks) vectorised per date, tripwire, ScoreResult/FoldResult; run_folds (fit mode, fresh copy per fold); (5) tests.

Result stage 2: DONE. Files: `metrics.py`, `signal.py`, `splitters.py`, `engine.py`, `tests/helpers.py`, `tests/test_stage2.py`.
Tests: 31 new, 61 total pass. Covered: required arguments raise (8 engine args, sign, min_history), tied-answer reference equals the hand-computed
15.5/sqrt(17.5*15.5) and scipy to 1e-12, all-tied date is NaN with a reason, min_history, sign flip, planted vs noise, sealed/unknown blocks,
group neutralising, missing group label raises, extra score and quality-mask columns, no price-side field anywhere on ScoreResult, fixed lines and
effective sample beside every t, tripwire (leak flagged by the plausibility cap), NW effective sample, truncation test, purge below derived raises,
CPCV 15 splits / 5 paths and purge respected, fit sees only training dates and resolved answers, prototype not mutated.
Surprises: two test mistakes of mine (shared RNG seed made a "noise" signal equal the answer's latent; fixed by seeding apart). No code bug.

8. (added stage 2) `run_folds` runs folds sequentially (no joblib workers). Worker-side guard logs are already mergeable (`check_in_worker`,
   `Guard.merge`); parallel dispatch can be added without changing results. D26 keeps parallel as optional.
9. (added stage 2) `min_baseline_share` (required) = the old run's rule "baseline present on more than half of the scored rows, else the date has no
   extra score"; `min_stocks` (required) is the least number of common stocks for a date to be scored.

## Stage 3 - simulation/ makers, validator, self-tests, power, cache (acceptance A in full)

Steps: (1) makers: pure noise (answers overlap by horizon, signal AR(1)), planted (exact population rank IC by quadrature), leak, shuffled,
baseline-duplicate, group-factor, block-resampled, window replay, shock-date adapter; (2) validator gate with required thresholds;
(3) harness (Synthetic -> panel -> engine) and SynthCache; (4) self-tests A1-A7 with a RunSpec that has no defaults; (5) power runner with
adaptive stopping; (6) tests.

Result stage 3: DONE WITH ONE FINDING. Files: `simulation/{__init__,makers,harness,validator,selftests,power}.py`, `tests/test_stage3.py`.
Tests: 18 new (79 pass, 1 xfail strict = the finding) in 60 s. A1, A2 (planted recovered at 0.02/0.05/0.10 against the exact population value),
A3 (leak: caught by the plausibility cap AND the truncation test), A5 (near-copy of baseline: extra within 2 SE of 0; an exact copy gives NaN, not 0),
A6 (group-only signal removed by group neutralising), A7 (tied answers equal the hand-computed 15.5/sqrt(17.5*15.5) and scipy) all pass.
Also A1 coverage over 300 seeds is 91-99 percent.

FINDING A4b (needs the user): the Newey-West t is anti-conservative when the date series is short and persistent. 1,500 null runs,
150 dates, 300 stocks, answers overlapping by 12 dates, NW lag 12:
  a) signal fresh each date:       NW rejects 6.1 percent (naive 5.0)  -> inside the band 5 +- 1 once Monte Carlo error is allowed
  b) signal persistent (AR 0.9):   NW rejects 10.2 percent (naive 28.0), mean effective sample 33 of 150 -> OUTSIDE the band
Three fix attempts with a stated reason, none moved it into the band: Student-t on the effective sample (9.2-9.6 percent), NW lag 24
(10.2 percent), both together (9.6 percent). At 300-1200 dates and lag 24-36 it improves slowly (7.7 percent at 600, 5.2 percent at 1200). So
the estimator, not a bug, is the limit; Numerai folds (104 dates, effective sample ~12) are in the bad regime. The tool already prints the
effective sample beside every t (Rule 3). Options for the user: fixed-b critical values, a block bootstrap p-value, inflating the error by a
stated factor, or simply never reading a fold t below an effective sample of ~100 as significant. The test is kept as `xfail(strict=True)` so the
acceptance gap stays visible. Not tuned. This also bears on B.1 (null rejection rate) for persistent signals - see stage 4.
Not built (optional in the walk): Sobol and antithetic variants of the noise maker.

## Stage 4 - selection.py, registry.py (acceptance B, G)

Steps: (1) deflated score on `backtest.selection.expected_max_sr` (reused by import), `effective_k` reuse, Sidak/Bonferroni, block sign-flip p-value and
max-null; (2) registry: SQLite + parquet per trial, atomic write, no delete, committed needs a rule file, same key = same trial; (3) tests.

Result stage 4: DONE. Files: `selection.py`, `registry.py`, `tests/test_stage4.py`. Tests: 10 new (89 pass + 1 xfail in total).
B.1 passes on 2,000 random null signals (fresh each date, answers overlapping by 12 dates, 300 dates, NW lag 12): closed form flags 5.55 percent
(band 4-6), sign-flip 4.2 percent. B.2 identity at K=1 holds to 1e-9 (and K<1 is floored). B.3 monotone both ways. B.4 sign-flip and closed form agree
(both in band, gap < 2 points; the K=50 sign-flip max-null mean is within 15 percent of the closed-form luck level). G passes: same spec twice is one
trial, any change is new, exploratory counts in K and is reported separately, K floored at 1, mixed splitters flagged, no delete, NaN refused.
CAVEAT: B.1 is on fresh-signal nulls. For persistent signals the same test would fail for the reason in the stage 3 FINDING A4b; it is not asserted.

10. (added stage 4) Reading of B.4 "agrees within the tolerance in B.1": both methods' flagged shares lie in 0.05 +- 0.01 and differ by at most 0.02.
    The 15 percent relative bound on the K=50 luck-level comparison is my own extra check, not in the spec.
11. (added stage 4) The registry's data hash is `SignalPanel.data_sha()` (content hash of answer, signals, dates, assets) unless the caller passes the
    eda_guard load hashes as `data_sha` to the panel.

## Stage 5 - pipeline/, correlation.py, winners.py

Steps: universe, clamp (time and cross, never the answer), construct (change, streaming composite, custom signal), ts_transform (min_obs), rank
(winsor via the engine's rank.run with required percentiles, ordinal, gauss, pinned share), neutralise (market, group, regression, checks; the engine's
`bucket` reused), shape (hump and trade_when from the engine, truncation-checked frames, turnover effect), decay + staleness curve (guard-checked),
correlation (score, change, IC-series x4 methods, by-chance level, baseline), winners (explicit confirm, no overwrite, card fields, pool loader).

Result stage 5: DONE. Files: `pipeline/{universe,clamp,construct,ts_transform,rank,neutralise,shape,decay}.py`, `correlation.py`, `winners.py`,
`tests/test_stage5.py`. Tests: 15 new. Highlights: trade_when exit wins and a look-ahead trigger builder is refused; a promotion without
confirm=True or with an incomplete card writes nothing; an empty pool prints "uniqueness untested: no pool"; no verdict word appears in any
comparison output; the decay of a planted signal raises rank autocorrelation by more than 0.3.
Surprise: writing the scores parquet with replaced schema metadata dropped the pandas index metadata (columns came back as 301 not 300); fixed by merging.
Not built: `bucket`-based universe options beyond top-N and group filter; the pipeline delay-plus-field-lag check lives where lag is set (FieldSpec) and
no separate pipeline shift exists, so the double-shift error of D41 cannot arise here (a shift made inside a custom function is the author's to declare).

## Stage 6 - handoff.py (acceptance E)

Steps: scores_to_weights (centre, gross-normalise, all-positive dates flagged and an explicit `positive_scores` choice required); PrecomputedAlpha carrying the
spec sha; alignment check (exact assets, every score date a price date, a sealed price date raises through the guard); run_engine (existing `Engine` +
`DataPanel`, CompositeCostModel required, `execution_delay`, `rebalance`, `risk`, `initial_capital` all required; delay plus field lag raises);
run_quick (the engine's `evaluate.run` pdf scorecard unchanged, cost_bps non-zero, labelled "quick score, not verdict"); `non_sealed_dates` for
MultiPathEngine; `pnl_deflation` with the shared registry K, labelled separately.

Result stage 6: DONE. Files: `handoff.py`, `tests/test_stage6.py`. Tests: 9 new. The scores -> weights -> Engine path reproduces the hand-computed P&L
(enter 500/-500, commission 10 bps = 1.0, final equity 1199, pnl 199.0 to 1e-9); execution_delay 1 gives 99.0 + 1000 as computed by hand; the quick
scorecard margin equals the engine's own quick_test number (0.199); a sealed price date raises SealedError; no cost model raises.
12. (added stage 6) `MultiPathEngine` is not wired in (needs a strategy factory and splitter on prices); the hand-off gives it the window via
    `non_sealed_dates`. Only `rebalance="on_score_dates"` is supported (weekly scores into a daily engine hold positions between score dates).

## Stage 6b - report.py (acceptance D plots; added before stage 7 because it was in the section 4 layout but in no stage)
Files: `report.py` (cumulative score, block means with effective sample and 95 percent bands, rank-autocorrelation curve), `tests/test_report.py`.
Every plot has plain-word axis labels with units, a finding-style title, a legend and a "How to read" sentence plus the fixed no-prices line. Total tests now 114 pass + 1 xfail.

## Stage 7 - Numerai re-score (acceptance F). Steps:
1. Write a SPLITS file for `signal_eval` from the run's declared `SPLITS.json` (EXPLORE, C1, C2, C3, VAL open; TEST sealed from 2019-01-04). EXPLORE is not loaded.
2. Load C1, C2, C3, VAL through `eda_guard.load` (declared columns, slice bounds) in column batches: keys + decimals + benchmark, then composite members.
3. Build wide frames (answer target_jupiter_60, baseline lgbm_jupiter_60, F1 momentum_52w, F2 market_cap, F3/F4/F5 composites via CompositeBuilder).
4. SignalPanel (horizon 12, answer_start_offset 1, W-FRI), ScoreEngine per candidate on blocks C1, C2, C3, VAL; compare extra score per cell with REPORT.
5. Registry-log the five trials, write RESULTS, report numbers per cell. A cell off by more than 0.001 is not tuned: log and stop.

Result stage 7 (acceptance F): PASSES. `runs/numerai_rescore/run_f.py` (run from backtest_engine2), outputs `F_table.csv`, `RESULTS.txt`, `run.log`, `registry/`,
`SPLITS_signal_eval.json`, `guard_log.jsonl`. Loaded C1, C2, C3, VAL only through `eda_guard.load`; TEST never loaded (sealed slice declared from 2019-01-04).
Extra score over the benchmark per block matches the earlier REPORT in all 20 cells; largest absolute difference 4.98e-05 (tolerance 0.001). No tuning was done.
The definitions reproduced as-is: baseline lgbm_jupiter_60, ranks per date over each column's own present rows, no country neutralising, baseline needed on more than half the rows.
Census: 416 dates, 11,437 stocks, 4,637-6,589 stocks per date, no constant-signal date, answer values exactly {0, .25, .5, .75, 1}. All 20 tripwires quiet.
Read with the A4b finding: effective samples behind these extra-score t-stats are 13-57 (not 104), e.g. F1 VAL t 0.77 on 17 effective dates; F3 C1 t 4.3 on 24.
Assumptions used: horizon 12 dates (60 trading days), answer_start_offset 1 (the 13-week embargo of the run = 12 + 1), NW lag 12, ic_cap 0.2, tripwire_z 4.
All five trials are logged in the registry as committed (rule files = the run's `candidates/F*.md`).

## /verify verdict (fresh-context subagent, 114 passed + 1 strict xfail, F table and guard log read)
All of SPEC section 7 A1-A3, A5-A7, B1-B4, C, D, E, F, G PASS; section 6 edge cases each have a test. Only A.4 is PARTIAL: met for a fresh signal each date,
NOT met for a persistent signal at 150 dates (about 10 percent false alarms against the 5 +- 1 band); the disclosure was judged honest. Scope clean: only the
untracked `signal_eval/` folder is new; no engine file edited; no SEALED_UNLOCK.json anywhere; no sealed date loaded (latest date touched 2018-09-28).

## FINAL SUMMARY
Files created (all under `signal_eval/`): `__init__`, `_rank`, `guard`, `signal_hygiene`, `panel`, `signal`, `splitters`, `engine`, `metrics`, `selection`, `registry`,
`correlation`, `winners`, `handoff`, `report`; `simulation/{makers,harness,validator,selftests,power}`; `pipeline/{universe,clamp,construct,ts_transform,rank,neutralise,shape,decay}`;
`tests/{conftest,helpers,test_stage1..6,test_report}`; `runs/numerai_rescore/{run_f.py,SPLITS_signal_eval.json,F_table.csv,RESULTS.txt,run.log,guard_log.jsonl,registry/}`.
Test counts: stage1 30, stage2 31, stage3 18 (+1 strict xfail), stage4 10, stage5 15, stage6 9, report 1; total 114 pass + 1 xfail.
ASSUMPTIONS: items 1-6 at the top plus 7-12 added inline above (7 tripwire = shuffle z or plausibility cap; 8 folds sequential; 9 min_baseline_share and min_stocks required;
10 reading of B.4; 11 data hash; 12 hand-off supports only on_score_dates and not MultiPathEngine). Also: horizon 12, offset 1, NW lag 12 used for Numerai.
Decisions for the user:
 1. A4b: the overlap-adjusted t is too generous at short persistent samples (Numerai folds: effective sample ~13-57). Choose fixed-b critical values, a block bootstrap/sign-flip p-value
    as the main test, a stated inflation factor, or accept and read t only with the effective sample.
 2. The human unlock script that writes the unlock file (D11) is not built (CLAUDE.md forbids me creating or running it). Its file format is in `guard.py`'s docstring.
 3. Parallel `run_folds`, Sobol/antithetic noise makers and `MultiPathEngine` wiring were left out (optional in the walk).
 4. No commit was made; the tree is uncommitted on `main`. Review the diff of `signal_eval/` and commit yourself.
Rerun tests (from backtest_engine2, not from inside signal_eval): `python -m pytest signal_eval/tests -q` (~80-140 s).
Rerun stage 7 (~35 min, needs D:\trading_data): `python signal_eval/runs/numerai_rescore/run_f.py`.


## 2026-11-04 - D57: fixed-b bar and sign-flip p-value added (user's call; logged in MODULE_WALK.md first)

Steps: add `metrics.fixed_b` (simulated |t| null, same segments, lag, estimator; 20000 draws), `selection.signflip_p_two_sided` (block = nw_lag, 2000 draws, engine seed), card fields `t_bar`, `p_fixed_b`, `p_signflip` and `extra_*` versions, `report_text` line, A.4 rates; `ScoreResult`/`FoldResult`/`card` take the engine seed. mean, se, t, n_eff unchanged.

Result, 1,500 null runs, 150 dates, horizon 12, true skill zero, target 5 percent (two-sided):
- fresh signal each date: plain |t|>1.96 6.8, fixed-b 4.5, sign-flip 4.9. Both new tools in the band.
- persistent signal (AR 0.9): plain 13.8, fixed-b 9.9, sign-flip 9.1. Better by about a third, still about double the target. NOT in the band; kept as strict xfail (`test_D57_persistent_signal_fixed_b_and_signflip_rates_in_the_band`). No tolerance changed. Cause not found: with answers overlapping 12 dates the IC series should be independent beyond lag 12, so the excess is not explained by lag; open.
- Tests: 118 pass, 2 strict xfail (the plain-t and the D57 persistent case).
- Numerai re-score rerun with the new columns into `F_table.csv` / `RESULTS.txt` (previous copies kept as `*_before_D57.*`), registry in `registry_d57/` so the rerun does not double-count K. Log: `run_d57.log`.

## 2026-11-04 - A.4 diagnosis (read-only; no code changed)

400 null runs per case, 150 dates, horizon 12, lag 12. Script: scratchpad `diag_a4.py` (not in the package).
- Fresh signal: true sd of the mean 0.00460 vs reported se 0.00448 (ratio 1.03); sd of t 1.11; |t|>1.96 in 6.0 percent.
- Persistent signal (AR 0.9): true sd of the mean 0.01317 vs reported se 0.01007 (ratio 1.31, the error is about 24 percent too small); sd of t 1.43; |t|>1.96 in 15 percent.
- The IC series' autocorrelation dies by about lag 9 (0.69, 0.52, 0.40, 0.30, 0.21, 0.15, 0.10, 0.06, 0.02, then slightly negative at about -0.04 flat). So the lag of 12 is long enough; a longer lag does not help (consistent with the earlier lag-24 attempt).
- IC kurtosis 2.98 (normal): the shortfall is not heavy tails.
- Reading: the error estimate itself is too small when most of the series' variation is slow. Estimating autocovariances around the sample mean of 150 points removes part of the slow component (the flat -0.04 tail is that footprint), a known downward bias of Newey-West. Fixed-b raises the bar but the null it simulates is iid, which does not contain this bias; sign-flip with 12-date blocks has the same blind spot.
- Not acted on. Candidate (needs the user's call and a MODULE_WALK entry first): a variance correction that depends on the series' own persistence, or a bar taken from a simulated null that matches the signal's rank autocorrelation instead of iid.

## 2026-11-04 - D58: A.4 left as is for now (user's call: option 3)
`metrics.PERSISTENCE_NOTE` is printed in every `report_text`. No statistic changed. Future build recorded in MODULE_WALK D58: persistence-matched null for the bar. The two strict xfails stay until then.

## 2026-11-05 - D59: fake data fitted to the real answers' overlap; per-block sizing (user's call; MODULE_WALK D59 first)

Steps: (1) makers take required `answer_weights` (equal weights = old maker exactly); (2) group maker's country effect uses the same window; (3) `validator.fit_answer_weights` (exact bucket mapping + least squares); (4) RunSpec carries `answer_weights`; (5) tests updated + new known-answer test (fit recovers planted weights); (6) backtest-routine: per-block fake data, validator, self-tests, power; (7) validator-only check on the real Numerai blocks; (8) smoke run + gate.

## 2026-11-05 - Block-resampled null on Numerai (read-only; no code changed)

Base model `lgbm` vs `target_jupiter_60`, TRAIN C1-C3, mean across Fridays of the rank correlation of the prediction on week t with the answer on week t+k (scratchpad `shuffle_probe.py`):

| k (weeks) | 0 | 4 | 8 | 13 | 20 | 26 | 52 | 104 |
|---|---|---|---|---|---|---|---|---|
| prediction vs LATER answer (t+k) | 0.039 | 0.035 | 0.028 | 0.019 | 0.012 | 0.007 | 0.008 | 0.005 |
| prediction vs EARLIER answer (t-k) | 0.039 | -0.039 | -0.150 | -0.249 | -0.145 | -0.094 | -0.041 | 0.027 |
| answer vs answer | 1 | 0.53 | 0.25 | -0.01 | -0.01 | 0.00 | 0.01 | 0.01 |

Reading: the answers themselves do not swing back (answer vs answer is about 0 beyond 12 weeks). The prediction is strongly against the stock's PAST 12-week answer (-0.25 at 13 weeks back): the base model ranks recent losers high (a reversal tilt; the past answer window is the stock's recent move). The block-resampled null pairs each date's prediction with answers from other dates of the same 104-week block, half of them earlier, so it inherits that -0.25 and centres at about -0.04. Not a leak and not a bug in the resampler: moving answers in time is not a no-skill null for a signal built from the stock's own past. Not acted on.

### D59 results (2026-11-05)
- Tests: 122 pass, 2 strict xfail (D58, unchanged). New: equal weights reproduce the old maker exactly; `bucket_rank_corr` matches a 400k simulation; the fit recovers a planted overlap shape (fitted vs real < 0.01) and its fake passes where the flat one fails; group maker overlaps like the noise maker.
- Fit: equal-weights start is a symmetric trap (lands on a wrong shape); fixed multi-start (equal, falling line, 4 seeded random) keeps the best. Any weight set with the right autocorrelation gives the same fake answers' overlap.
- Real Numerai blocks, approved tolerances (scratchpad `d59_real_check.py`), noise maker overlap gap old -> new: C1 0.049 -> 0.026, C2 0.045 -> 0.017, C3 0.045 -> 0.005; stocks per date C3 0.122 -> 0.000. Noise maker trusted in all three blocks. Fitted overlap equals the real overlap to 3 decimals at lags 1-11.
- Group maker (A6) overlap gap new: C1 0.068, C2 0.069, C3 0.016. Seed spread on C1 (20 seeds): 0.013 to 0.071, passes in 70 percent of seeds (noise maker: 0.019 to 0.028, 100 percent). With 8 groups carrying about 40 percent of the answer, the group part's overlap is noisy from draw to draw; the shape is right on average. Not tuned (n_groups and loading are A6's definition).
- Null check on the same data: answers moved in time centre at -0.043 / -0.038 / -0.034; a stock-relabel null (one fixed shuffle of stock names over the whole block, so both overlaps are kept) centres at -0.0007 / -0.0002 / +0.0003, sd about 0.005, real score 0.04 is about 8 sd above it. Candidate replacement, not built.

## 2026-11-07 - A5 bias and D60 (corrected extra score)

Found on backtest-routine's n-eda-numerai TEST run: A5 (noisy copy of the baseline, true extra 0) read +0.0015, se 0.0006,
and the same sign in all 7 earlier blocks (+0.0004 to +0.0020). Cause: `row_partial` removes a straight line in the
baseline's rank; the rank-space link between a near-copy and the baseline is curved, and the rest leaked into the extra.
Simulated (300 dates x 6,000 stocks, true extra 0): straight line +0.0043 (normal noise), +0.0040 (fat-tailed),
-0.0025 (curved answer link); normal scores +0.0008/+0.0007/+0.0007; piecewise-linear 10 pieces +0.0009/+0.0007/+0.0002.
Unrelated signal about 0 under all three; a signal with real own skill 0.1773 (old) vs 0.1775 (piecewise).
D60 (MODULE_WALK): `_rank.row_partial_pwl`, engine `EXTRA_PIECES = 10`, used for extra and clean extra. `row_partial`
kept (tests compare against it). tests/test_d60.py added. Suite: 126 passed, 2 xfailed (D58). backtest-routine: 59 pass.
On real data A5 now passes in every block (routine BUILD_LOG 2026-11-07/08).
