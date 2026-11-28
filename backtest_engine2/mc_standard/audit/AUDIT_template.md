# Audit of the two old Monte Carlo builds

Built by `python -m mc_standard.audit.build_report mc_standard/audit/results mc_standard/AUDIT.md mc_standard/audit/AUDIT_template.md` from `backtest_engine2`.
Measured tables and the caller table come from saved results. The text is written by hand from those results and from reading the code.

The builds are `backtest/simulation` (path generators run through the price engine) and `backtest_engine2/signal_eval/simulation` (price-free score checks), plus the routine code that calls the second one.
Rule IDs refer to `STANDARD.md`. Nothing here is a verdict on any strategy. Kill, keep and promotion decisions stay with the user.

## Summary

- **Neither build meets the standard as it stands.** Both fail on seeds and streams (C), Monte Carlo errors (E), failed repetitions (E8) and declared measure and time step (O10). The backtest build also fails on antithetic pairs (J4) and forced moments (B4, O6).
- **Measured faults:**
  - `HistoricalReplayGenerator` never rejects: 0% false alarms and 0% power on every family, because at full length every path is the real path.
  - The backtest validator's defaults reject the true generator 100% of the time on every family (2,500 runs each).
  - `power_curve`'s stop rule covers the true power only 1.2% of the time on fat-tailed data.
  - `PathTensorCache` served the wrong paths when two different inputs had the same checksum.
- **What held up:**
  - On data with no time structure, every working null held its false alarms near 5%.
  - The routine's block-null p-value uses the correct `(1 + b) / (1 + m)` form.
  - signal_eval's validator trusted the same maker in all 2,500 runs and rejected a wrong-overlap maker in all 2,500.
  - `run_until_converged` covered the true mean Sharpe at 94-95% on all five families. It still breaks rule N1, because it stops on a running error.
- **Slow signals defeat almost everything:** every generator or null that destroys time order fails the false-alarm gate there, at 35-64% against 5%. Block methods pass only with the right block length.

## 1. Connection map

### 1.1 Old public names and modules

`backtest/simulation/__init__.py` exports 30 names. `signal_eval/simulation/` has 5 modules. Each is listed with what it takes, what it returns and where it is defined.

| Component | Defined at | Takes | Returns | A replacement must |
|---|---|---|---|---|
| `PathGenerator` (interface) | `backtest/simulation/base.py:12` | `n_paths, n_steps, n_assets, seed` | tensor `(paths, steps, assets)` of simple returns, plus `config()` | keep this call shape, add a generator card (measure, time step, what it keeps, O3 and O10) |
| `panel_from_returns` | `backtest/simulation/base.py:31` | one path, asset names, dates | `backtest.data.DataPanel` of prices from 100 | stay the bridge to the engine; prices are `cumprod(1 + r)` |
| `GaussianGenerator`, `SobolGaussianGenerator` | `generators.py:12`, `generators.py:213` | `mu`, `sigma` per asset (`.fit` uses sample mean and sd) | independent normal returns; Sobol is limited to 21,201 dimensions (`generators.py:236`) | declare independence across dates and assets; refuse oversized Sobol calls with a clear message |
| `PermutationGenerator` | `generators.py:57` | real returns `(T, K)` | rows shuffled; keeps the cross-section of each date | keep row shuffling; say it destroys time order |
| `HistoricalReplayGenerator` | `generators.py:95` | real returns | windows of real history from random starts (`generators.py:116-118`) | refuse `n_steps == T`, since every path is then the real path |
| `BlockBootstrapGenerator` | `generators.py:129`, `.fit` at `generators.py:183` | real returns and a block length | stationary bootstrap; `.fit` sets block = 2 × the mean first lag with \|ACF\| < 2/√n, at least 2 | take an explicit length or Politis-White with the corrected constant (G4-G7), with sensitivity shown |
| `GarchGenerator` | `generators.py:268`, `.fit` at `generators.py:348` | `mu, omega` from the pooled mean and variance of all assets; `alpha, beta, gamma` fixed at 0.05, 0.90, 0.05 | GJR-GARCH paths | fit or declare its parameters; it is not fitted to the data |
| `MultivariateGenerator`, `SobolMultivariateGenerator` | `generators.py:374`, `generators.py:439` | mean and covariance | correlated normal returns | handle one asset (`np.cov` returns a scalar, `generators.py:435`); check the Sobol dimension limit |
| `JumpOverlayAdapter` | `adapters.py:11` | a base generator, intensity, jump sd | base plus jumps; seed offset by a constant (`adapters.py:49`) | draw from an independent stream |
| `AntitheticAdapter` | `adapters.py:69` | a base generator | paths in pairs `(2k, 2k+1)`, with the second `2·mu − r` | analyse as pair averages (J4) |
| `LambertWTailAdapter` | `adapters.py:111` | a base generator and `delta` | heavier tails, rescaled to the base mean and sd over the whole tensor (`adapters.py:139-150`) | not force sample moments (B4), or batch and estimate error between batches (O6) |
| `MonteCarloEngine`, `MonteCarloResult` | `mc.py:182`, `mc.py:25` | strategy or factory, generators, dates, assets, costs, risk | per-generator path returns and equity, one seed, no plan, no failures | carry a run plan, per-repetition state, failure counts and errors |
| `run_until_converged`, `AdaptiveResult` | `adaptive.py:21`, `adaptive.py:12` | engine, metric, `target_se=0.05`, batches of 100, minimum 200 | stops when the running SE falls below target (`adaptive.py:73-95`) | be replaced by a pilot-then-fixed run (N1-N3) or a stop rule certified by the gate (N8) |
| `GeneratorValidator`, `ValidationResult`, `Threshold`, `DEFAULT_THRESHOLDS` | `validator.py:263`, `:32`, `:16`, `:184` | real returns and a generator | pass or fail per statistic, against fixed thresholds | use user-set limits, show min, median and max across stretches, and not rely on kurtosis or squared-return ACF alone (I1-I5) |
| `Probe`, `ProbeBattery`, `fingerprint`, `FingerprintCache`, `select_generators` | `probes.py:17`, `:24`, `fingerprint.py:20`, `:66`, `auto_select.py:16` | real returns | probe scores and a routed generator set, threshold 0.5 | be retired or tested as a classifier; it routes 45% of pure-noise inputs |
| `BatchDataView`, `BatchResult`, `run_batch` | `batch.py:13`, `:34`, `:147` | a path tensor and a vectorised strategy | per-path results without `Engine` | keep as a fast path; `batch_test.py:148` confirms it matches `Engine` |
| `PathTensorCache` | `cache.py:13`, key at `cache.py:26-38` | generator config, seed, dimensions | a cached tensor | key on a content hash, not `real_checksum = sum(real)` (`generators.py:91`, `:125`, `:179`) |
| `signal_eval.simulation.makers` | `makers.py:21-190` | sizes, seed, horizon, overlap weights, strength | `Synthetic` (signal and answer frames) with a known truth | keep; it is the known-answer source for score checks |
| `signal_eval.simulation.power` | `power.py:12-44` | a maker, strengths, bar, confidence, `target_se`, batch | detected share per strength and its error | not stop on a running SE; use an exact interval (E4, N1) |
| `signal_eval.simulation.selftests` | `selftests.py:21-160` | a `RunSpec` | A1-A7 pass or fail, each on one seed | report pass rates across seeds with errors |
| `signal_eval.simulation.validator` | `validator.py:17-120` | maker output, real answer, tolerances | trusted or not, per gap | keep; it measured well (section 3) |
| `signal_eval.simulation.harness` | `harness.py:17-55` | synthetic data and a guard | engine scores for the self-tests | keep as plumbing |

### 1.2 Who calls them

Counts are lines in the caller scan (`audit/results/connection_callers.json`, 805 lines in all; rescanned 2026-11-21 after `backtest/simulation` was removed (SPEC_ENGINE Part D): no live engine or routine line imports it any more; the old package's own files now sit in the read-only copy `audit/old_simulation`, outside the scan; lines naming `MonteCarloEngine` or `mc_generators` are the new runner, and the batch fast path moved to `backtest/engine/batch.py`, each in its own kind). The scan covers this repo and `backtest-routine`, excluding `data/`, run folders and this build. Sealed files were never opened, so any caller inside them is missing; they are listed in `connection_not_read.json`. The table counts lines per name; the 42 engine and routine lines follow with their code (none imports `backtest.simulation`; they are signal_eval's own simulation package, still live, and names shared with the new code); every other caller line outside the old packages (310) is listed by file and line in the appendix at the end.

<!-- CALLER_TABLE -->

- **Engine and routine code:** only `backtest-routine/lib/score.py` calls the old code (14 lines, all signal_eval; `score.py:482-567`), plus `specs/_smoke-score/make_data.py:22-26`. No engine code outside `backtest/simulation` imports it. `backtest/simulation` is reached only from notebooks, examples, docs and its own tests.
- **Routine snapshot:**
  - The routine never imports the live repo. `prep.py` copies the engine to `<PREPARED>/_code` (`lib/paths.py:28`), and `lib/score.py` imports `signal_eval` from that copy (`score.py:1-7`, `:39-43`).
  - `score_montecarlo` (`score.py:495-567`) runs the validator, self-tests A1-A7, `power_curve` and a block-resampled null for each block.
  - A rebuild reaches the routine only through a new snapshot. `RUNBOOK_NOTES.md` lists what would change, and nothing in the routine is edited.
- **Engine parts Monte Carlo depends on:**
  - `mc.py:11-16` imports `Engine`, `CostModel` and `Strategy`, and runs each path through `Engine` with the given costs and risk config (`mc.py:325-345`).
  - `panel_from_returns` builds a `DataPanel` (`base.py:31-60`).
  - `structure_checks.engine_agrees_with_tensor`: the tensor-level score used in this audit correlates 0.906 with full `Engine` runs over 60 paths, because `Engine` applies weights one row later.
- **Agent side:**
  - `skills/10-simulation.md` is the main agent doc (125 lines mention old names). `skills/00-overview.md`, `skills/02-strategy.md` (`run_batch`) and `skills/11-registry.md` also refer to the old code.
  - Other docs: `MC_DESIGN.md` (16 lines), `signal_eval/MODULE_WALK.md` (13), `signal_eval/MONTE_CARLO_NOTES.md`, and the routine's `SPEC.md`, `RUNBOOK.md` and `BUILD_LOG.md`.
  - At a rebuild, skill 10 would point to `mc_standard/SKILL.md`, and the routine's score-form Monte Carlo would follow `RUNBOOK_NOTES.md`.
- **Research code that depends on the backtest build:** `pmm_strategy.ipynb`, `examples/_build.py`, `examples/end_to_end.ipynb`, the `notebooks/x049_*`, `x045_*`, `x101_*` and `arhmm_oil_faithful` folders, and `tfg_cell_12_mc.py`. Changing the old API would break them, so a rebuild should add new code beside it rather than edit it.

### 1.3 Existing tests and how they run

Run from a temporary copy with the access guard loaded (`audit/run_old_tests.py`). Nothing original was written.

| Suite | Command | Result |
|---|---|---|
| `backtest/simulation` | `python -m pytest backtest/simulation -q` from the repo root | <!-- OLD_TESTS_BACKTEST --> |
| `signal_eval/tests` | `python -m pytest signal_eval/tests -q` from `backtest_engine2` | <!-- OLD_TESTS_SIGNAL_EVAL --> |

Both suites test shapes, reproducibility and fitted moments. A few known-answer checks exist (`mc_test.py:198` permutation null centred near zero; `simulation_test.py:680-750` multivariate recovers its covariance), but none measures a false-alarm rate, coverage or power over repetitions.

## 2. Scorecard

Marks: **pass**, **fail**, **n/a**, **inconclusive**. Evidence is a file and line, a structure check in `audit/results/structure_checks.json`, or a known-answer task in section 3.

| # | Question (rules) | `backtest/simulation` | `signal_eval/simulation` and routine |
|---|---|---|---|
| 1 | ADEMP declared or reconstructable? (A1) | **fail**. `MonteCarloResult` stores returns, equity, capital, path count, one seed and generator configs, with no estimand, measure or plan (`engine_reproducibility.result_fields`). | **fail**. `RunSpec` (`selftests.py:21`) and the routine's saved `values` (`score.py:565`) record sizes and settings, but no estimand or performance measure. |
| 2 | Seed set once, state per repetition, independent streams? (C1-C5) | **fail**. Seeds are offsets: `seed + i * stride` (`mc.py:245`), `next_seed += batch * 1_000_003` (`adaptive.py:61`), `seed + offset` (`adapters.py:49`). Nothing is stored per path. The same seed does reproduce, with 1 or 2 jobs (`engine_reproducibility`). | **fail**. `seed + 1` (`makers.py:142`), `seed + i` (`score.py:557`), and one seed per self-test (`selftests.py:21`). |
| 3 | Monte Carlo SE on every number; right formula for rates, quantiles, p-values? (E2-E7) | **fail**. `summary` and `sensitivity_table` give mean, sd, min, max and quantiles with no error (`mc.py:61-95`). Adaptive gives the SE of a mean only (`adaptive.py:83`). | **fail** for `power_curve`: Wald error, 0 at p = 0 or 1 (`power.py:39-41`), measured below. **pass** for the routine null p-value `(1 + b) / (1 + m)` (`score.py:560`). |
| 4 | Failed repetitions counted and reported? (E8) | **fail**. Non-finite paths are dropped silently (`mc.py:61`, `:87`); `nonfinite_paths_are_dropped_silently`: 5 paths, 1 with no data, no count anywhere. | **fail**. No failure count in `power.py` or `selftests.py`. Only `LookaheadError` is caught, as a test outcome (`selftests.py:90`). |
| 5 | Ratios and worst-case statistics handled? (F3, F5) | **fail**. Sharpe quantiles and drawdown min and max are reported as plain sample statistics with no interval (`mc.py:69-95`). | **n/a**. Scores are mean rank ICs, not ratios or extremes. |
| 6 | Block length and method explicit; corrected constant if automatic? (G4-G7) | **fail**. `.fit` is a heuristic, not Politis-White (`generators.py:192-210`). Median length: slow signals 100 against 35.5 corrected; tidy 2 against 0.9 (`_block_lengths`). Coverage fails on 3 of 5 families with the heuristic and all 5 at a fixed 12 (section 3). | **fail** on G7. The block equals the horizon, stated (`score.py:557`), but no sensitivity is shown. `block_resampled_null` fails slow signals at 10.6%. |
| 7 | Antithetic paths analysed as pairs? (J4) | **fail**. Pairs are made (`adapters.py:95-98`) but summarised as independent paths. Treated that way the error is 1.41× too small for an even metric (`antithetic_error_if_treated_as_independent`). | **n/a** |
| 8 | Any generator forcing a sample to target moments? (B4) | **fail**. `LambertWTailAdapter` rescales the whole tensor to the base mean and sd (`adapters.py:139-150`; `lambert_w_forces_sample_moments`: both equal). | **n/a**. Makers standardise by construction of a known answer, not to match a sample. |
| 9 | Validator relying on kurtosis or squared-return ACF, or the wrong time scale? (I3-I5) | **fail**. Defaults include `kurt_ratio`, `acf_abs_r_lag1_diff`, and `ljung_box_r2_pvalue` with upper 0.01, which demands volatility clustering (`validator.py:184-195`). The true generator passes 0.0% on every family (section 3). | **pass**. Checks bucket shares, overlap, stock counts and groups (`validator.py:17-23`). It trusted the same maker 100% and a wrong-overlap maker 0%, over 2,500 runs. |
| 10 | Generators fitted on data then judged, or on sealed dates? (B3) | **fail**. `.fit(real_returns)` takes any data, with no guard against judged or sealed dates (`generators.py:49`, `:183`, `:348`, `:427`). | **fail** on B3. Overlap weights are fitted on the same block they are judged against (`score.py:522`, documented as D-Q12). Sealed dates are guarded (`guard.dates_of`, `score.py:517`). |
| 11 | Methods with known answers in the tests? (A5) | **fail**. A few centre checks (`mc_test.py:198`), with no rate measured over repetitions. | **pass**. Self-tests A1-A7 are known-answer by design, but each runs on one seed. Across 2,500 seeds A1, A2, A5 and A6 pass 91.7-93.2%. |
| 12 | Strategy-specific defaults, thresholds or logic? | **pass**, with a note. Probes are named for strategy families (`probes.py:55-108`), not one strategy; the routing threshold is 0.5 (`auto_select.py:19`). | **pass**. Settings come from the spec (`score.py:504-534`). |
| 13 | Outputs conditional on the generator, and not read as a forecast? (L6) | **fail**. The tables carry no conditional wording. The skill calls `sharpe_q05 > 0` on all generators "robust" (`skills/10-simulation.md:352`). | **pass**. The routine prints which maker each result rests on and when it is untrusted (`score.py:562-563`). |
| 14 | Every null satisfies its null and was tested on known answers? (M1, M10) | **fail**. Never tested before this audit. Measured: replay never rejects; 6 of 11 generators fail slow signals at 40.9-42.5%; GARCH fails linked assets at 36.7%. | **fail**. Measured: all six nulls and tests fail slow signals (10.6-63.8%); `shuffled_null` fails linked assets at 33.4%. |
| 15 | Stop rule on a running SE, and coverage tested? (N1, N8) | **fail** on N1. `run_until_converged` stops on the running SE (`adaptive.py:73-95`), untested before. Measured: coverage passed on all five families; slow signals never converged and stopped at the 10,000-path cap. | **fail**. `power_curve` stops on a running Wald SE (`power.py:39`). Measured coverage: 84.1% tidy, 1.2% fat tails, 93.4% slow signals (fails), 94.9% and 94.0% (pass). |
| 16 | Matched-moment run's error estimated correctly? (O6) | **fail**. Lambert W's moment matching couples all paths, and no batches are formed. | **n/a** |
| 17 | Each generator declares its probability measure and time step? (O3, O10) | **fail**. `config()` has kind and parameters only, with no measure or step (`base.py:12-29`, `generators.py:120-125`). | **fail**. Makers use `freq` only to build the date index (`makers.py:42`). `config` records neither measure nor step (`makers.py:86-87`). |
| 18 | New path model or estimator addable without changing scoring and reporting? | **pass**. Any `PathGenerator` subclass plugs into `MonteCarloEngine` (`base.py:12`). | **pass**. `power_curve` takes any maker callable (`power.py:22`). |

**Hand-off questions**

| Question | Answer |
|---|---|
| Do the docs match the code, including `source:` references? | **fail**. 5 of 44 `source:` lines in `skills/10-simulation.md` run past the end of their files (`audit/results/doc_checks.json`); `00-overview.md` is clean. The skill says `block_length=1` raises (`10-simulation.md:609`), but only lengths of 0 or less raise (`generators.py:145`). `MONTE_CARLO_NOTES.md:44,159` calls the stock-relabel null "approved", `signal_eval/BUILD_LOG.md:214` calls it a "candidate replacement, not built", and `MODULE_WALK.md` doesn't mention it. |
| Can an agent tell which check to use? | **fail**. The skill recommends adaptive stopping by default (`10-simulation.md:484`). Its two leak rules conflict: "negative on permutation: leak" (`:255`) against "median above 0.5: leak" (`:588`). |
| Are failures clear enough to act on? | **fail**. A one-asset call fails with `cov must be (1, 1) to match mu, got ()`, and Sobol fails with `Maximum supported dimensionality is 21201.`; neither says what to change. |
| Can an agent run past a guard by accident? | **fail**. Non-finite paths vanish from summaries without a count, and the cache served the wrong paths with no warning (`cache_key_collision.served_wrong_paths`: true). |

## 3. Known-answer results

**Setup:**
- **Repetitions:** 1,900 for false alarms and coverage, 2,500 for power. Each repetition uses `m = 199` simulated draws.
- **Gate:** the exact two-sided 99% binomial interval against nominal (`gate.py`).
- **Data:** made-up data from `known_answers/makers.py`.
- **Self-test and validator pass rates:** these have no nominal rate, so they are judged at the power target. They first ran at 1,900, below that target. On 2026-11-11 the 12 pass-rate tasks were rerun at 2,500 with the same seed; the 1,900-run results are kept, unused, in `audit/results/_superseded_1900/`. A4 (overlap, a false-alarm rate) and A1 coverage stay at 1,900, which is their target.
- **Self-tests are not split by family.** Each old self-test builds its own data inside (`selftests.py:51`, `:61`, `:71`: `mk.pure_noise` and `mk.planted` called with the `RunSpec`'s sizes), and none takes data from outside, so there is no slot for a known-answer family. Feeding one in would mean replacing the old makers inside the old module, and the results would then measure that replacement, not the self-test. What the self-tests rely on is measured by family above: the NW t-test, fixed-b, sign-flip and naive t-test rows of the nulls table.
- **Two code hashes:** after the audit, `plan.py` and `decisions.py` changed (stops inside `with guard:` are now written down). No audit task calls either: every task passes `guard=None`, and `gate.py` reads only the unchanged `FAMILIES` and `PASSING` constants from `plan.py`. So the 212 results from 2026-11-10 carry the older hash, and the 12 reruns carry the newer one.
- **Generators:** fitted the documented way (`audit/adapters.py:53-66`) and used as a luck test's null on cross-sectionally demeaned signal × answer (`adapters.py:73-88`).
- **Stop rules:** `run_until_converged` runs the old stop logic on a stand-in equal-weight book rather than `Engine` (BUILD_LOG A15).

<!-- KNOWN_ANSWER_TABLES -->

### 3.1 What the results mean, and what was investigated

- **Slow signals:** every method that breaks time order fails, which is what the controls predict. The date-shuffle control failed at 42.5% in Stage 3, and the old permutation, Gaussian, GARCH, Lambert W and Sobol generators land at 40.9-42.5%. Only block methods hold, at 5.7-5.9%.
- **`HistoricalReplayGenerator`:** 0% false alarms and 0% power everywhere. `replay_is_degenerate_at_full_length`: when the path length equals the history, `max_start = 0` and every path is the real path (`generators.py:115-118`). As a null it can never reject.
- **Backtest validator defaults:** `ljung_box_r2_pvalue` passes only when p ≤ 0.01 (`validator.py:193`), so it demands volatility clustering. It failed the true generator on tidy, few-asset and linked data 100% of the time, and `hill_tail_diff` and `std_ratio` fail often too. Overall the true generator passed 0.0% of the time, the same as the Gaussian generator. The validator cannot tell right from wrong at its defaults.
- **`power_curve` at fat tails:** the first batch of 50 all detect, so p = 1 and the Wald error is 0, the stop fires (`power.py:39`) and the interval is [1, 1]. The true power is 0.9998, so the interval misses it. On tidy data the same early stop on a lucky batch gives 84.1%. This is E4 and N1 together.
- **`run_until_converged`:** coverage held at 94.0-95.1%. On slow signals it never converged (`converged_share` 0) and ran to the 10,000-path cap, which took 9.5 hours. It still breaks N1, because nothing guarantees this coverage on other data.
- **Self-tests across seeds:** A1, A2, A5 and A6 pass on 91.7-93.2% of 2,500 seeds; A3 and A7 on 100%. Each self-test in the old code runs one seed (`selftests.py:21`), so one run passing says little.
- **Overlap self-test A4:** on persistent signals every test's false-alarm rate is above 5% (8.9-28.7%). The naive t-test is worst.
- **Linked assets: not explained, so open.** Independent generators fitted per asset (Gaussian, Lambert W, antithetic) are too cautious at 1.3%. Block bootstrap and the jump overlay are at 0.0% with 3.8% power, and `MultivariateGenerator` is at 0.0% with 3.3% power. GARCH fails at 36.7%. A likely cause is that the generators reproduce variance the statistic's cross-sectional demeaning removes, and GARCH pools one variance across assets (`generators.py:368-370`), but this was not confirmed. It is listed under questions, and the tests were not changed.
- **Inconclusive:** `MultivariateGenerator` and `SobolMultivariateGenerator` on the three one-asset families crash at `.fit` (`generators.py:435`). Both Sobol generators on linked assets (250 dates × 200 assets) exceed Sobol's 21,201 dimensions.

## 4. Reuse candidates

Candidates only. None is approved, and each needs a generator card and the standard's checks around it.

| Candidate | Evidence | Needed before use |
|---|---|---|
| `PathGenerator` interface and `panel_from_returns` | Any subclass plugs in (scorecard 18); 202 old tests pass | a generator card: measure, time step, kept features |
| `PermutationGenerator` as a null for data with no time structure | False alarms 4.5-5.2% on four families, including linked assets; keeps each date's cross-section (`permutation_preserves_assets`) | card says it breaks time order; not for slow signals (42.5%) |
| `BlockBootstrapGenerator` sampler with an explicit length | Slow-signal false alarms 5.9% (pass) | Politis-White length from `mc_standard.blocks` and sensitivity, not `.fit` |
| signal_eval makers | Known truth by construction; used by A1-A7 and the routine | wrap as known-answer makers with cards |
| signal_eval validator | Trusted the same maker 100%, rejected wrong overlap 100% (2,500 runs) | user-set tolerances |
| Routine block-null p-value | `(1 + b) / (1 + m)` (`score.py:560`) | streams per draw rather than `seed + i` |
| `run_batch` | Matches `Engine` per path (`batch_test.py:148`) | none for speed; still needs error reporting |
| Old test suites | 202 and 126 tests pass | keep as regression tests |

Not reusable as they stand: `HistoricalReplayGenerator` as a null, `DEFAULT_THRESHOLDS`, `power_curve`'s stop, `run_until_converged`'s stop, `LambertWTailAdapter`'s moment forcing, `PathTensorCache`'s key, and fingerprint routing.

## 5. Questions for the user

1. **Stock-relabel null:** is it approved or a candidate? `MONTE_CARLO_NOTES.md:44,159` calls it "approved", `signal_eval/BUILD_LOG.md:214` says "Candidate replacement, not built", and `MODULE_WALK.md` doesn't mention it.
2. **Sealed files:** this build's hash check read the raw bytes of `holdouts.json`, `_SEALED_HOLDOUT.md`, `x044_sealed_test.py` and a sealed-test plot, for SHA-256 only (`BUILD_LOG.md`, rule breach entry). Do you treat any holdout as affected?
3. **Linked assets:** should the unexplained results (GARCH fails, block methods have almost no power) be investigated now, or left as open findings?
4. **Self-tests:** the routine runs the old self-tests on one seed per block, and they pass 91.7-93.2% of seeds when nothing is wrong. Should the routine report pass rates across seeds instead?
5. **`power_curve` in the routine:** `score.py:540` uses the stop rule measured at 1.2% coverage on fat tails. Should runs that relied on its error be marked, and should it be replaced with a pilot-then-fixed run?
6. **The 8-hour limit was broken.** It was applied per test (`BUILD_LOG` A13), and the slowest test was projected at 6.2 hours on 15 workers. After the memory stop it was restarted on 8 workers without a new projection, although about 11-12 hours was expected. It took 9.5 hours locally, when it should have gone to Kaggle (`BUILD_LOG` Stage 6, deviation). Is the per-test reading right, and should this test move to Kaggle next time?
7. **Backtest validator:** its defaults reject the true generator on every family. Should notebooks that relied on `GeneratorValidator` passes be reviewed? They are listed in 1.2.
