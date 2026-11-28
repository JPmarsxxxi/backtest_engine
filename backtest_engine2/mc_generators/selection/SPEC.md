# SPEC - agent-run generator selection and the Monte Carlo null in backtest-routine

Written 2026-11-15 from an interview with the user (decisions S1-S24 below are the user's answers; values marked
**ASSUMPTION** were not asked and need the user's review before the build starts). Builds on `mc_generators`
(committed `7b470a2`, branch `mc-generators-build`) and `mc_standard`.

## 1. Goal

backtest-routine runs unattended. Its agent may never choose a judgement value (RUNBOOK rule S), and mc_generators'
SKILL.md says the same of generators ("never pick one"). This build makes generator choice a **frozen, approved
rule** instead of a judgement:

1. **Diagnose** the run's TRAIN data with stated tests: which features are present (fat tails, volatility clustering,
   regimes, moving correlation, long memory, slow signal, linked assets, few assets).
2. **Eligible generators** = those the known-answer record shows hold a 5% false-alarm rate on every present feature.
3. **Settings** by stated rules and tests (fewer to more), never by judgement.
4. **Freeze** the selection into the prepared spec in `prep.py` (sha256), as every other frozen input.
5. **Run every eligible null** in a new Monte Carlo cell, walk forward with exponentially weighted fits, sequential
   stopping, and **report each side by side** (no combined verdict).
6. When no generator in the record fits the data, the run goes on and says so (untrusted, no p-value as evidence).

The research basis: test against several fitted nulls and report each (Brock, Lakonishok, LeBaron 1992); fix tuning
by a stated rule and show it does not drive the result (Sullivan, Timmermann, White 1999: q = 0.1, table at block
lengths 100/10/2); data-driven block length informs but does not decide (Politis-White 2004; Patton-Politis-White
2009: optimal for the sample mean); block methods cannot fix long memory (Lahiri 1993); structure chosen by tests from
fewer to more (Rydén, Teräsvirta, Åsbrink 1998: bootstrap LR, AIC/BIC); adaptive estimation by exponential forgetting
with effective memory N_e = 1/(1 - f) (Nystrup et al. 2018, eqs. 3-4).

## 2. Non-goals

- **No change to signal_eval**, to `backtest/` (the engine) or to the old generators. signal_eval's own Monte Carlo in
  score runs (validator, A1-A7, power, block-resampled null) is unchanged; the new panel nulls sit beside it.
- **mc_standard** gains exactly one thing: a sequential Monte Carlo p-value (S7) with its tests. Nothing else there
  changes. The record's existing five families stay as mc_standard defines them; new families live in mc_generators.
- **No combined or headline p-value**, no KEEP / REJECT / pass wording, no choosing "the best" null.
- **No per-run calibration** of nulls on the run's own data (eligibility rests on the record only, S13).
- **The selector never chooses** `innovation='resampled'`, common (`jump_dependence='common'`) jumps, or a new
  generator type. QuantGAN is not part of this build.
- **No TEST access**, no holdout opened without TARGET INSTRUCTIONS (routine rule F unchanged). Nothing reads
  `holdouts.json` or any file named seal / holdout / unlock except the routine's own existing code paths.
- **Nulls are not a forecast** and not evidence of an edge by themselves (mc_generators L6).
- **K is not changed** by the nulls (S6).

## 3. Files and interfaces

| Where | File | Change |
|---|---|---|
| mc_standard | `errors.py` (or new `sequential.py`), `__init__.py`, `tests/` | `sequential_pvalue(draw_stat, observed, *, h, max_draws, rng_stream) -> Estimate` (Besag-Clifford), exported; tests |
| mc_generators | `selection/__init__.py` | public API: `diagnose`, `eligible`, `choose_settings`, `select` (all three in order), `walk_forward_nulls` |
| | `selection/diagnose.py` | the feature tests (S11), each returning statistic, p-value, magnitude, threshold, present yes/no, source |
| | `selection/eligibility.py` | reads the record results (`known_answers/results/*.json` + new families), returns eligible generators with the record rows that justify each, and "conservative, low power" labels |
| | `selection/settings.py` | the setting rules and LR tests (S14) |
| | `selection/walk_forward.py` | per-block weighted refits, N_e choice (S9), sequential draws, too-short blocks (S16) |
| | `selection/SPEC.md`, `selection/BUILD_LOG.md` | this file; the build log |
| | `garch.py`, `dcc.py`, `heavy.py`, `gaussian.py`, `jumps.py`, `regime.py`, `resample.py`, `panels.py` | every `fit` gains a required `weights` argument (`None` = equal weights, stated explicitly; S10). Existing tests must keep passing with `weights=None` |
| | `known_answers/families.py` | the new known-answer families and graded strengths (S12) |
| | `known_answers/run_record.py`, `build_record.py`, `RECORD.md`, `COMPARISON.md` | run and report the new families; existing results untouched |
| | `SKILL.md` | section 1 changes from "never pick" to "pick only by the frozen selection (`selection.select`), never by judgement"; documents the selection |
| backtest-routine | `prep.py` | `select_generators(...)` after the window is prepared: runs `mc_generators.selection.select` on TRAIN, writes `montecarlo_selection.json` into the prepared spec folder, adds its sha256 to `frozen_sha256`; projects the Monte Carlo run time (S17); `snapshot_code` also copies `mc_standard` and `mc_generators` into `_code` (ignoring tests, results, caches) |
| | `lib/montecarlo.py` | the cell's functions: load the frozen selection, run each null per block, return tables (since 2026-11-21, SPEC_ENGINE E4, these live in the engine as `mc_generators.MonteCarloEngine`, `mc_generators/engine.py`; `lib/montecarlo.py` only wires it to the prepared folder) |
| | `RUNBOOK.md` | new cell in 2A (signal), 2B (eda_xs), 2C (replication, labelled calibration) and 2D (score, beside cell 7); REPORT heading `## Monte Carlo nulls` |
| | `gate.py` | checks in S22 |
| | `specs/README.md` | new spec fields (S8, S18) |
| | `tests/test_montecarlo.py` | tests for every acceptance criterion that can be tested on made-up data |

## 4. Key decisions (user's answers, 2026-11-15)

- **S1 When selection happens:** in `prep.py`, on TRAIN, then frozen (sha256) into the prepared spec. The run executes
  the frozen selection; it never re-selects. Holdout follow-ons reuse the TRAIN selection (S18).
- **S2 Which spec types:** all four. `signal` and `eda_xs` get price-path / panel nulls; `score` gets panel nulls on the
  answer panel beside signal_eval's own Monte Carlo (unchanged); `replication` runs the same cell labelled
  "calibration, not evidence", K uncounted (as replication already is).
- **S3 Statistic:** gross return of the book per bar (mid-to-mid, the same gross as the tripwire), per scored block;
  per scheme for `eda_xs` (rank, top3); for `score`, signal_eval's mean score per block (the number the run already
  reports). Costs are excluded: the null tests the signal, not the venue.
- **S4 Null design, both where possible:** (a) **fixed-signal null, always**: the real frozen weights (or scores) stay
  fixed; the instrument returns (or answers) are redrawn from the null; (b) **recomputed-signal null** (Brock et al.'s
  design) **only when the signal reads venue prices alone**: the frozen signal function is run on each generated price
  path, then the book. Labelled separately. **ASSUMPTION:** "prices alone" = every spec input is a price series of a
  traded instrument (the validating sources); any other input (funding, premium, volume, metrics, features) means (b)
  is not run, and the report says why.
- **S5 Reporting:** every eligible null side by side: p-value, draws used, stop reason, the generator card (keeps /
  breaks), settings and the tests that chose them, N_e per block, the record rows that made it eligible, and lines at
  5% and at the K-deflated bar (Šidák with K_cum: 1 - 0.95^(1/K_cum)). No headline, no combination, no verdict words.
- **S6 K:** the nulls measure one frozen signal; K_added is unchanged.
- **S7 Draw count, sequential:** Besag-Clifford sequential Monte Carlo p-value: a null stops once **h = 10** generated
  statistics are at least the observed one (mc_standard N7: the decision cannot change); otherwise it draws on to a cap
  **m_max = ceil(h / alpha_K) - 1**, alpha_K the Šidák bar with K_cum, so a p-value below the deflated bar is
  resolvable. Draws come from mc_standard streams (namespace per null and block).
- **S8 Walk forward, no look-ahead, everywhere:** each scored block's null is fitted only on allowed data dated
  strictly before the block's first row: TRAIN plus earlier allowed blocks, never a sealed or later row. TRAIN itself
  is walked forward: its first stretch is fit-only and gets no Monte Carlo result. New required spec fields under
  `montecarlo`: `block` (calendar length of a simulated block, e.g. "3M") and `fit_only` (calendar length of TRAIN's
  fit-only stretch). Score specs use their declared blocks. No default for either.
- **S9 Exponential weighting and its memory:** fits are expanding but exponentially weighted, w_n = f^(t - n),
  f = 1 - 1/N_e (Nystrup et al. 2018 eqs. 3-4). At each refit N_e is chosen from the grid **3 months, 6 months,
  1 year, 2 years, 4 years** (converted to rows with the instrument's bars per year, `lib.measure.bars_per_year`) by
  the weighted fit's predictive log-likelihood on the most recent block before the simulated one (fitted on data
  before that block). **ASSUMPTION:** resamplers and panels have no predictive likelihood; they use the N_e chosen by
  the Gaussian (`gbm`) predictive likelihood on the same data.
- **S10 Weighted fits for every generator:** model generators maximise the weighted log-likelihood
  sum w_n l_n (Nystrup eq. 3 with exponential weights): weighted QML for `garch`/`dcc` (both steps), weighted EM for
  `student_t`, weighted moments for `gbm`, weighted cumulants for `merton_jump`, and for `regime_switch` the weighted
  per-step predictive log-likelihood (mc_generators' `_per_step_loglik`) maximised numerically from the repo's
  Baum-Welch fit (regime-switch stays read-only). Resamplers and panels draw rows (block starts for block methods)
  with probability proportional to w_n (exponentially weighted historical simulation, Boudoukh, Richardson, Whitelaw
  1998). Robust SEs use the weighted scores. The effective sample is reported.
- **S11 A feature is present only if** a stated test rejects "absent" at **5%** AND its measured size is at least the
  record's threshold strength for that feature (S12). Tests (each source fetched and read before building):
  - fat tails: `student_t` fit not refused `not_identified`, and nu's profile interval below the grid top (Lange 1989);
  - clustering: Engle's ARCH LM test on the returns (Engle 1982), and `garch` fit not refused;
  - regimes: bootstrap LR, one state against two (Rydén et al. 1998 sec. 4.2);
  - moving correlation: `dcc` fit not refused with `a` on its edge, and LR of DCC against constant correlation
    (Engle 2002);
  - long memory: a long-memory estimator on |returns| (Geweke & Porter-Hudak 1983 or Robinson 1995), d > 0 at 5%;
  - slow signal: autocorrelation of the signal (scores or weights) at the book's hold horizon, Newey-West tested;
  - linked assets: mean pairwise correlation of returns, Fisher-z tested against 0;
  - few assets: a count (no test), at most the record's few-assets size.
- **S12 Record extension:** new known-answer families in `mc_generators/known_answers/families.py`, no-edge and
  planted, price_path (and panel where the feature is cross-sectional): **volatility clustering, regimes, moving
  correlation, long memory**, plus graded-strength versions of the existing five features. Each family at several
  strengths so the threshold in S11 is measured: the smallest strength at which some generator's false-alarm interval
  lies above 5%. Every Tier 1 generator is run on every new family and strength at the record's precision (1,900
  false-alarm, 2,500 power repetitions), within the 8-hour-per-task rule.
- **S13 Eligibility, from the record only:** a generator is eligible for a feature if the record's 99% false-alarm
  interval on that feature's family at the diagnosed strength (the nearest graded strength at or above it) is not
  above 5% (lower end <= 0.05). Inconclusive cells (refused fits, short precision) are not eligible. Too-cautious
  nulls (upper end < 0.05) stay eligible, labelled "conservative" with their record power. With several features
  present, a generator must be eligible on each (**ASSUMPTION:** interactions between features are not measured by
  the record; the report says so). No feature present -> the `tidy` family decides.
- **S14 Settings by stated tests at 5%, from fewer to more:**
  - `garch`/`dcc` `asymmetry`: LR of GJR against GARCH; sign from the fitted indicator; `mean`: LR of AR(1) against
    constant; `innovation`: `student_t` (nu fitted) if the standardized residuals reject normal (nu profile below the
    grid top), else `normal`;
  - `regime_switch` `n_states`: bootstrap LR 1 vs 2, 2 vs 3, stop at the first non-rejection (Rydén);
  - `block_bootstrap` / `panel_date_blocks`: `method='stationary'` (Politis-Romano, as STW); `block_length` =
    max(hold horizon in rows, Politis-White suggestion), with half and double run and reported as sensitivity (STW's
    q table);
  - burn-in: `with_burn_in_check` doubling until not flagged (**ASSUMPTION:** start at 500 rows, at most 4 doublings,
    then reported as flagged);
  - **ASSUMPTION, fixed values (need user approval):** `parameter_uncertainty='fixed'` (Brock et al.);
    `start='last_fitted'` and `initial_state='last_filtered'` (a walk-forward block starts from the state at the end
    of its fit data); `singular_covariance='eigen'`; `drift_form='log_drift'`; `jump_dependence='independent'`;
    `nu_rule='fit'`; regime `n_starts=5`, `tolerance=1e-8`, `max_iter=2000`, `start_rule='kmeans'`, `start_seed`
    from the run's stream.
- **S15 A refusal at prep is a feature test:** a fitted generator refused on TRAIN means its feature is not identified;
  it is not eligible, and the refusal with its values is written in `montecarlo_selection.json`. Other nulls go on.
- **S16 Too little data before a block:** that block gets no null for that generator, with the reason ("N rows before
  the block, generator needs M"; M from the generator's own minimum, and at least one N_e of the chosen grid value).
- **S17 Time limit:** prep projects the Monte Carlo time from a timed trial (as `run_record.project`); a projection
  above **8 hours** is rule S with the projection, never silently trimmed.
- **S18 Holdouts:** VAL/TEST follow-ons reuse the frozen TRAIN selection (which generators, which settings); parameters
  are refit walk forward with the same weighting (S8, S9) on allowed data before each block.
- **S19 No eligible generator:** the run continues (as signal_eval D36): the Monte Carlo section reads "no null in the
  record controls false alarms on this data", with the features, their sizes and the record rows; no p-value is shown
  as evidence.
- **S20 Missing source:** if a source in section 6 cannot be obtained, that piece is not built, the build log names it,
  and the user is asked to supply the PDF; everything else is built.
- **S21 Location:** the selector is strategy-agnostic in `mc_generators/selection/` (usable outside the routine);
  backtest-routine only wires it (`prep.py`, `lib/montecarlo.py`, RUNBOOK, gate).
- **S22 Gate:** `gate.py` fails a run (any spec type) whose results lack the Monte Carlo section, whose selection sha256
  differs from the frozen one, that reports a combined or headline p-value, or whose blocks lack either a null result
  or a stated reason. Old runs (without `montecarlo_version`) keep their current checks.
- **S23 Sources first:** every rule is checked against the papers' text, never memory; scans are OCRed with Tesseract.
- **S24 Selection is reproducible:** same data, same frozen spec, same seed -> identical `montecarlo_selection.json`
  and identical p-values, at 1 and 4 workers.

## 5. Sources (fetch and read before building; S20 if one cannot be obtained)

In hand: Brock et al. 1992 (abstract; full text needed for the null-model details), Sullivan-Timmermann-White 1999,
Patton-Politis-White 2009, Rydén et al. 1998, Nystrup et al. 2018, Engle 2002, Lange et al. 1989, Bollerslev 1986,
mc_generators `RECORD.md` / `COMPARISON.md`. To fetch: **Engle 1982** (ARCH LM), **Geweke & Porter-Hudak 1983** or
**Robinson 1995** (long memory), **Besag & Clifford 1991** (sequential p-value), **Boudoukh, Richardson, Whitelaw 1998**
(weighted historical simulation), **Politis-White 2004** and **Politis-Romano 1994** (stationary bootstrap),
**Lahiri 1993**, **Brock et al. 1992 full text**. Papers are read where they are and never copied into a repo.

## 6. Edge cases (each has a test)

1. A required `montecarlo` spec field missing (`block`, `fit_only`) -> prep refuses, naming it.
2. The frozen selection file changed after prep -> sha mismatch, run stops (rule S).
3. Every generator refused or ineligible -> S19 wording, no p-value as evidence, run continues.
4. A block with too little prior data -> S16 reason, other blocks proceed.
5. A fit that would use a row on or after the block's first date, or a sealed row -> raises before fitting (test with
   a planted future row).
6. Signal reads non-price inputs -> recomputed-signal null not run, reason printed; fixed-signal null runs.
7. Sequential stop hits the cap -> p-value reported with its draws and "cap reached".
8. Time projection over 8 hours -> rule S with the projection.
9. Several features present, no generator eligible on all -> S19, naming the conflicting features (e.g. linked AND
   slow, as SKILL.md section 6 explains).
10. Long memory present -> block methods not eligible unless the record says otherwise (Lahiri 1993).
11. A feature significant but below the record threshold -> not present; both numbers reported.
12. N_e grid value longer than the data before a block -> that grid value skipped, stated.
13. Replication spec -> cell runs, labelled "calibration, not evidence"; K untouched.
14. Score spec -> signal_eval's Monte Carlo results identical to a run without the new cell (to 1e-12).
15. Weighted fit with all weights equal -> identical to the unweighted fit (to 1e-10) for every generator.

## 7. Acceptance criteria

1. `python -B -m pytest mc_generators -q -p no:cacheprovider` and `python -B -m pytest mc_standard -q` pass (from
   `backtest_engine2`); `python -m pytest tests -q` passes in backtest-routine; old tests unchanged.
2. Every edge case in section 6 has a test that triggers it and checks the stated behaviour.
3. mc_standard's diff is only the sequential p-value and its tests; a test checks it against Besag-Clifford's stated
   distribution on made-up data (a null where the true p-value is known).
4. For each feature test in S11, a made-up dataset with the feature (at a stated strength) is detected and one without
   it is not, at 5%; magnitude thresholds come from the extended record, not from code constants.
5. The extended record exists: every new family and graded strength has false-alarm and power results for every Tier 1
   generator at the record's precision, or an inconclusive result with its reason; `RECORD.md` and `COMPARISON.md`
   include them.
6. `eligible()` on each record family's no-edge data returns only generators whose record false-alarm interval there
   is not above 5%, and lists the record rows used.
7. Every generator's weighted `fit` equals the unweighted one when weights are equal (1e-10), and on made-up data from
   a known model with a parameter change, the weighted fit tracks the new value better than the unweighted one.
8. Walk-forward look-ahead test: for a made-up run, no fitted parameter changes when every row on or after a block's
   first date is altered (truncation test, as the routine's `lookahead_test`).
9. A fixed-signal null on a no-edge made-up price-path spec gives false alarms within the 5% interval over the record's
   repetition count, through the routine's own cell code.
10. A smoke run through the routine (`specs/_smoke-montecarlo`, made-up data, all four spec types) ends with gate PASS,
    shows every eligible null side by side with S5's columns, and no combined p-value anywhere.
11. `montecarlo_selection.json` is identical across two preps of the same data and seed, and the run's p-values are
    identical at 1 and 4 workers.
12. SKILL.md section 1 states the frozen-selection rule; `tests/test_skill.py` passes.
13. Nothing outside `mc_generators`, `mc_standard` (sequential p-value only) and `backtest-routine` changes (hash check
    against a baseline taken before the build); regime-switch has no `__pycache__`.
14. Every rule in the selector cites its source in code comments (`source:` lines), and every ASSUMPTION in section 4
    is listed in `selection/BUILD_LOG.md` with the user's approval or change recorded before it is built.
