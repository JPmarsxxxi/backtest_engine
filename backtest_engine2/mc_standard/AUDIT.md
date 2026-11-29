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

| Name | Engine or routine code | Notebooks and examples | Docs | Old tests | Examples (file:line) |
|---|---|---|---|---|---|
| `AdaptiveResult` | 0 | 0 | 0 | 0 | none |
| `AntitheticAdapter` | 0 | 0 | 2 | 0 | `repo:backtest_engine2/mc_generators/COMPARISON.md:11`, `repo:backtest_engine2/mc_generators/COMPARISON.md:36`, `repo:backtest_engine2/mc_generators/compare_old_results/old_path__AntitheticAdapter__fat_tails__false_alarm.json:2` |
| `BatchDataView` | 0 | 0 | 4 | 0 | `repo:MC_DESIGN.md:304`, `repo:backtest/engine/batch.py:206`, `repo:backtest/engine/batch.py:409` |
| `BatchResult` | 0 | 1 | 3 | 0 | `repo:backtest/engine/batch.py:227`, `repo:backtest/engine/batch.py:280`, `repo:backtest/engine/batch.py:348` |
| `BlockBootstrapGenerator` | 0 | 31 | 4 | 0 | `repo:MC_DESIGN.md:67`, `repo:backtest_engine2/pmm_strategy.ipynb:4213`, `repo:backtest_engine2/pmm_strategy.ipynb:4232` |
| `DEFAULT_THRESHOLDS` | 0 | 0 | 0 | 0 | none |
| `FingerprintCache` | 0 | 0 | 4 | 0 | `repo:backtest_engine2/signal_eval/MODULE_WALK.md:307`, `repo:backtest_engine2/skills/11-registry.md:264`, `routine:SPEC_ENGINE.md:67` |
| `GarchGenerator` | 0 | 0 | 0 | 0 | `repo:backtest_engine2/mc_generators/COMPARISON.md:13`, `repo:backtest_engine2/mc_generators/COMPARISON.md:38`, `repo:backtest_engine2/mc_generators/compare_old_results/old_path__GarchGenerator__fat_tails__false_alarm.json:2` |
| `GaussianGenerator` | 0 | 16 | 2 | 0 | `repo:MC_DESIGN.md:66`, `repo:MC_DESIGN.md:263`, `repo:backtest_engine2/pmm_strategy.ipynb:4212` |
| `GeneratorValidator` | 0 | 8 | 6 | 0 | `repo:MC_DESIGN.md:191`, `repo:backtest_engine2/pmm_strategy.ipynb:4215`, `repo:backtest_engine2/pmm_strategy.ipynb:4236` |
| `HistoricalReplayGenerator` | 0 | 0 | 2 | 0 | `repo:backtest_engine2/mc_generators/COMPARISON.md:15`, `repo:backtest_engine2/mc_generators/COMPARISON.md:40`, `repo:backtest_engine2/mc_generators/GENERATOR_BRIEF.md:304` |
| `JumpOverlayAdapter` | 0 | 0 | 2 | 0 | `repo:backtest_engine2/mc_generators/COMPARISON.md:16`, `repo:backtest_engine2/mc_generators/COMPARISON.md:41`, `repo:backtest_engine2/mc_generators/compare_old_results/old_path__JumpOverlayAdapter__fat_tails__false_alarm.json:2` |
| `LambertWTailAdapter` | 0 | 0 | 6 | 0 | `repo:MC_DESIGN.md:76`, `repo:MC_DESIGN.md:231`, `repo:MC_DESIGN.md:238` |
| `MonteCarloEngine` | 4 | 28 | 29 | 0 | `repo:MC_DESIGN.md:7`, `repo:prd.md:194`, `repo:backtest/engine/batch.py:6` |
| `MonteCarloResult` | 0 | 0 | 3 | 0 | `repo:backtest/engine/batch.py:5`, `repo:backtest/engine/batch.py:21`, `repo:backtest/engine/batch.py:240` |
| `MultivariateGenerator` | 0 | 0 | 2 | 0 | `repo:MC_DESIGN.md:70`, `repo:MC_DESIGN.md:264`, `repo:backtest_engine2/mc_generators/COMPARISON.md:18` |
| `PathGenerator` | 0 | 0 | 6 | 0 | `repo:MC_DESIGN.md:58`, `repo:MC_DESIGN.md:238`, `repo:MC_DESIGN.md:241` |
| `PathTensorCache` | 1 | 0 | 6 | 0 | `repo:backtest_engine2/mc_generators/compare_old.py:11`, `repo:backtest_engine2/signal_eval/MODULE_WALK.md:311`, `repo:backtest_engine2/skills/00-overview.md:194` |
| `PermutationGenerator` | 0 | 22 | 1 | 0 | `repo:MC_DESIGN.md:72`, `repo:backtest_engine2/pmm_strategy.ipynb:4214`, `repo:backtest_engine2/pmm_strategy.ipynb:4233` |
| `Probe` | 0 | 0 | 2 | 0 | `repo:backtest_engine2/signal_eval/MODULE_WALK.md:306`, `routine:_prepared/_code/signal_eval/MODULE_WALK.md:306` |
| `ProbeBattery` | 0 | 0 | 4 | 0 | `repo:backtest_engine2/signal_eval/MODULE_WALK.md:306`, `repo:backtest_engine2/skills/10-simulation.md:19`, `routine:SPEC_ENGINE.md:67` |
| `SobolGaussianGenerator` | 0 | 0 | 0 | 0 | `repo:backtest_engine2/mc_generators/COMPARISON.md:20`, `repo:backtest_engine2/mc_generators/COMPARISON.md:45`, `repo:backtest_engine2/mc_generators/compare_old_results/old_path__SobolGaussianGenerator__fat_tails__false_alarm.json:2` |
| `SobolMultivariateGenerator` | 0 | 0 | 0 | 0 | `repo:backtest_engine2/mc_generators/COMPARISON.md:21`, `repo:backtest_engine2/mc_generators/COMPARISON.md:46`, `repo:backtest_engine2/mc_generators/compare_old_results/old_path__SobolMultivariateGenerator__fat_tails__false_alarm.json:2` |
| `Threshold` | 0 | 0 | 0 | 0 | none |
| `ValidationResult` | 0 | 0 | 0 | 0 | none |
| `fingerprint` | 0 | 0 | 6 | 0 | `repo:MC_DESIGN.md:43`, `repo:MC_DESIGN.md:84`, `repo:backtest_engine2/signal_eval/MODULE_WALK.md:307` |
| `panel_from_returns` | 0 | 11 | 4 | 0 | `repo:backtest/engine/batch.py:6`, `repo:backtest/engine/batch.py:178`, `repo:backtest/engine/batch_test.py:9` |
| `run_batch` | 0 | 10 | 12 | 0 | `repo:backtest/engine/batch.py:340`, `repo:backtest/engine/batch_test.py:9`, `repo:backtest/engine/batch_test.py:103` |
| `run_until_converged` | 0 | 0 | 5 | 0 | `repo:backtest_engine2/notebooks/arhmm_oil_faithful/run_mc.py:5`, `repo:backtest_engine2/notebooks/x045_flow_fragility/cell_09.py:5`, `repo:backtest_engine2/notebooks/x045_flow_fragility/cell_09b.py:5` |
| `select_generators` | 3 | 0 | 4 | 6 | `repo:backtest_engine2/mc_generators/selection/BUILD_LOG.md:218`, `repo:backtest_engine2/mc_generators/selection/SPEC.md:59`, `repo:backtest_engine2/signal_eval/MODULE_WALK.md:307` |
| `signal_eval.simulation.harness` | 0 | 0 | 0 | 1 | none |
| `signal_eval.simulation.makers` | 17 | 0 | 0 | 33 | `routine:lib/score.py:482`, `routine:lib/score.py:500`, `routine:lib/score.py:528` |
| `signal_eval.simulation.power` | 1 | 0 | 1 | 2 | `routine:SPEC.md:46`, `routine:lib/score.py:501` |
| `signal_eval.simulation.selftests` | 1 | 0 | 0 | 1 | `routine:lib/score.py:502` |
| `signal_eval.simulation.validator` | 1 | 0 | 0 | 5 | `routine:lib/score.py:503` |

**Every engine or routine caller line (42), with its code.** Notebook, doc and old-test lines are listed by file and line in the appendix at the end.

| File:line | Code |
|---|---|
| `routine:_prepared/_code/signal_eval/simulation/harness.py:1` | `"""Glue: a Synthetic -> SignalPanel -> ScoreEngine card. Also the cache of synthetic panels keyed by generator config (D37 keeps PathTensorC` |
| `routine:_prepared/_code/signal_eval/simulation/power.py:12` | `def quick_series(syn: Synthetic) -> np.ndarray:` |
| `routine:_prepared/_code/signal_eval/simulation/power.py:18` | `def quick_card(syn: Synthetic, nw_lag: int, step: int = 1) -> dict:` |
| `routine:_prepared/_code/signal_eval/simulation/power.py:19` | `return M.pooled_nw(quick_series(syn), np.arange(len(syn.signal)), nw_lag, step)` |
| `routine:_prepared/_code/signal_eval/simulation/power.py:22` | `def power_curve(make, strengths, *, bar: float, confidence: float, nw_lag: int, target_se: float, batch: int, max_reps: int,` |
| `routine:_prepared/_code/signal_eval/simulation/power.py:35` | `c = quick_card(syn, nw_lag)` |
| `routine:_prepared/_code/signal_eval/simulation/selftests.py:17` | `from .power import quick_card, quick_series` |
| `routine:_prepared/_code/signal_eval/simulation/selftests.py:51` | `syn = mk.pure_noise(**_base(spec, signal_persistence=0.0))` |
| `routine:_prepared/_code/signal_eval/simulation/selftests.py:61` | `syn = mk.pure_noise(**dict(_base(spec, signal_persistence=0.0), seed=spec.seed + r))` |
| `routine:_prepared/_code/signal_eval/simulation/selftests.py:62` | `c = quick_card(syn, spec.engine_kw["nw_lag"])` |
| `routine:_prepared/_code/signal_eval/simulation/selftests.py:71` | `syn = mk.planted(**_base(spec, strength=s, signal_persistence=0.0))` |
| `routine:_prepared/_code/signal_eval/simulation/selftests.py:80` | `base = mk.pure_noise(**_base(spec, signal_persistence=0.0))` |
| `routine:_prepared/_code/signal_eval/simulation/selftests.py:81` | `syn = mk.leak(base, noise_sd=0.5, seed=spec.seed + 1)` |
| `routine:_prepared/_code/signal_eval/simulation/selftests.py:105` | `syn = mk.pure_noise(**dict(_base(spec, signal_persistence=pers), seed=spec.seed + r))` |
| `routine:_prepared/_code/signal_eval/simulation/selftests.py:106` | `ic = pd.Series(quick_series(syn))` |
| `routine:_prepared/_code/signal_eval/simulation/selftests.py:133` | `syn = mk.group_factor(**dict(_base(spec, group_loading=0.8), n_groups=8))` |
| `routine:_prepared/_code/signal_eval/simulation/validator.py:59` | `def fit_answer_weights(real_answer: pd.DataFrame, horizon: int) -> dict:` |
| `routine:_prepared/_smoke-score/signal/make_data.py:21` | `from signal_eval.simulation import makers as mk  # noqa: E402` |
| `routine:_prepared/_smoke-score/signal/make_data.py:25` | `syn = mk.planted(n_dates=n_dates, n_stocks=n_stocks, seed=seed, horizon=4, answer_weights=mk.flat_weights(4), strength=strength, signal_pers` |
| `routine:gate.py:466` | `fails.append("Monte Carlo section has no tail realism check (E3: MonteCarloEngine.realism)")` |
| `routine:lib/montecarlo.py:7` | `selector diagnoses (`prep.select_generators` freezes the result into spec/montecarlo_selection.json with its sha256);` |
| `routine:lib/montecarlo.py:38` | `def __getattr__(name):               # `MonteCarloEngine` without importing the selection at `from lib import *`` |
| `routine:lib/montecarlo.py:39` | `if name == "MonteCarloEngine":` |
| `routine:lib/montecarlo.py:45` | `"""The engine's MonteCarloEngine on the frozen selection, after its sha256 check (edge case 2: changed after` |
| `routine:lib/score.py:21` | `"score_run", "score_folds", "score_montecarlo", "score_handoff", "score_promote", "score_table", "fold_table",` |
| `routine:lib/score.py:482` | `from signal_eval.simulation.makers import planted_population_ic` |
| `routine:lib/score.py:495` | `def score_montecarlo(spec, panel, guard, blocks, results, run_dir):` |
| `routine:lib/score.py:500` | `from signal_eval.simulation import makers as mk` |
| `routine:lib/score.py:501` | `from signal_eval.simulation.power import power_curve, quick_series` |
| `routine:lib/score.py:502` | `from signal_eval.simulation.selftests import RunSpec, run_all` |
| `routine:lib/score.py:503` | `from signal_eval.simulation.validator import ValidatorSpec, fit_answer_weights, validate` |
| `routine:lib/score.py:522` | `fit = fit_answer_weights(answer.loc[d], h)` |
| `routine:lib/score.py:528` | `syn = mk.pure_noise(**base, signal_persistence=0.0)` |
| `routine:lib/score.py:530` | `syn_g = mk.group_factor(**base, n_groups=8, group_loading=0.8)` |
| `routine:lib/score.py:538` | `return mk.planted(**dict(base, seed=seed), strength=strength, signal_persistence=rho)` |
| `routine:lib/score.py:540` | `pc = power_curve(make, loadings, bar=float(mc["found_bar"]), confidence=float(mc["found_confidence"]), nw_lag=int(eng["nw_lag"]),` |
| `routine:lib/score.py:556` | `real = float(np.nanmean(quick_series(base)))` |
| `routine:lib/score.py:557` | `draws = np.array([np.nanmean(quick_series(mk.block_resampled(base, block=h, horizon=h, seed=int(eng["seed"]) + i)))` |
| `routine:prep.py:624` | `def select_generators(spec, base, window, workers=4, doc=None):` |
| `routine:prep.py:737` | `ok = select_generators(spec, base, window, workers=workers, doc=doc)` |
| `routine:specs/_smoke-score/make_data.py:21` | `from signal_eval.simulation import makers as mk  # noqa: E402` |
| `routine:specs/_smoke-score/make_data.py:25` | `syn = mk.planted(n_dates=n_dates, n_stocks=n_stocks, seed=seed, horizon=4, answer_weights=mk.flat_weights(4), strength=strength, signal_pers` |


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
| `backtest/simulation` | `python -m pytest backtest/simulation -q` from the repo root | 202 passed in 60.35s (0:01:00) |
| `signal_eval/tests` | `python -m pytest signal_eval/tests -q` from `backtest_engine2` | 126 passed, 2 xfailed in 351.85s (0:05:51) |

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

0 tasks carry the current code hash; 224 carry an earlier one. Before relying on the earlier ones, check that no changed file is used by them (see Setup).

Tasks: 224. Seed: 20261109. Code hash: `6c13a0267572360f2b88c0da72a4012fdedab514b53923aa4941d9b6710f600f` (212 tasks), `02b04d541c7cd80a9ba98fcbecf81b9d44a029b6ff0e1e45cb2611f659b26370` (12 tasks).

Each cell: outcome, rate, exact 99% interval. False alarms are judged against 5% and coverage against 95%. Power has no pass mark and is reported only.

#### Old generators as a luck test's null, on price paths: false alarms with no true edge

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `AntitheticAdapter` | pass 5.2% (3.9-6.6) | pass 4.8% (3.6-6.2) | fail 41.2% (38.2-44.1) | pass 4.7% (3.6-6.1) | too_cautious 1.3% (0.7-2.1) |
| `BlockBootstrapGenerator` | pass 5.0% (3.8-6.4) | pass 4.9% (3.8-6.4) | pass 5.9% (4.6-7.4) | pass 4.9% (3.7-6.3) | too_cautious 0.0% (0.0-0.3) |
| `GarchGenerator` | pass 4.8% (3.7-6.3) | pass 5.0% (3.8-6.4) | fail 41.4% (38.5-44.4) | pass 4.8% (3.7-6.3) | fail 36.7% (33.8-39.6) |
| `GaussianGenerator` | pass 5.2% (3.9-6.6) | pass 4.7% (3.6-6.1) | fail 41.2% (38.3-44.2) | pass 5.0% (3.8-6.4) | too_cautious 1.3% (0.7-2.1) |
| `HistoricalReplayGenerator` | too_cautious 0.0% (0.0-0.3) | too_cautious 0.0% (0.0-0.3) | too_cautious 0.0% (0.0-0.3) | too_cautious 0.0% (0.0-0.3) | too_cautious 0.0% (0.0-0.3) |
| `JumpOverlayAdapter` | pass 4.3% (3.2-5.7) | pass 4.4% (3.3-5.8) | pass 5.7% (4.4-7.2) | pass 4.2% (3.1-5.5) | too_cautious 0.0% (0.0-0.3) |
| `LambertWTailAdapter` | pass 5.1% (3.9-6.5) | pass 4.7% (3.5-6.1) | fail 41.3% (38.4-44.2) | pass 5.0% (3.8-6.4) | too_cautious 1.3% (0.7-2.1) |
| `MultivariateGenerator` | inconclusive | inconclusive | inconclusive | pass 4.8% (3.7-6.3) | too_cautious 0.0% (0.0-0.3) |
| `PermutationGenerator` | pass 4.9% (3.7-6.3) | pass 5.2% (4.0-6.7) | fail 42.5% (39.5-45.4) | pass 4.5% (3.4-5.9) | pass 4.5% (3.4-5.9) |
| `SobolGaussianGenerator` | pass 4.8% (3.7-6.3) | pass 4.8% (3.7-6.3) | fail 40.9% (38.0-43.9) | pass 4.7% (3.6-6.1) | inconclusive |
| `SobolMultivariateGenerator` | inconclusive | inconclusive | inconclusive | pass 4.6% (3.4-6.0) | inconclusive |

#### Old generators as a luck test's null, on price paths: power with a planted edge

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `AntitheticAdapter` | reported 95.3% (94.1-96.3) | reported 98.9% (98.3-99.4) | reported 95.3% (94.1-96.3) | reported 80.9% (78.8-82.9) | reported 100.0% (99.8-100.0) |
| `BlockBootstrapGenerator` | reported 95.4% (94.2-96.4) | reported 98.8% (98.1-99.3) | reported 66.7% (64.2-69.1) | reported 81.2% (79.1-83.1) | reported 3.8% (2.8-4.9) |
| `GarchGenerator` | reported 95.2% (94.0-96.3) | reported 98.9% (98.3-99.4) | reported 95.2% (94.0-96.3) | reported 81.3% (79.2-83.2) | reported 89.2% (87.5-90.7) |
| `GaussianGenerator` | reported 95.2% (93.9-96.2) | reported 98.9% (98.3-99.4) | reported 95.2% (94.0-96.2) | reported 81.0% (78.9-82.9) | reported 100.0% (99.8-100.0) |
| `HistoricalReplayGenerator` | reported 0.0% (0.0-0.2) | reported 0.0% (0.0-0.2) | reported 0.0% (0.0-0.2) | reported 0.0% (0.0-0.2) | reported 0.0% (0.0-0.2) |
| `JumpOverlayAdapter` | reported 94.4% (93.1-95.5) | reported 98.7% (98.0-99.2) | reported 66.4% (63.9-68.8) | reported 79.3% (77.2-81.4) | reported 3.8% (2.8-4.9) |
| `LambertWTailAdapter` | reported 95.2% (94.0-96.2) | reported 98.9% (98.3-99.4) | reported 95.2% (94.0-96.2) | reported 80.9% (78.8-82.9) | reported 100.0% (99.8-100.0) |
| `MultivariateGenerator` | inconclusive | inconclusive | inconclusive | reported 81.0% (78.9-83.0) | reported 3.3% (2.5-4.4) |
| `PermutationGenerator` | reported 95.0% (93.8-96.1) | reported 98.8% (98.2-99.3) | reported 95.6% (94.5-96.6) | reported 80.9% (78.8-82.9) | reported 100.0% (99.8-100.0) |
| `SobolGaussianGenerator` | reported 95.5% (94.3-96.5) | reported 99.0% (98.4-99.5) | reported 95.3% (94.1-96.3) | reported 81.4% (79.3-83.4) | inconclusive |
| `SobolMultivariateGenerator` | inconclusive | inconclusive | inconclusive | reported 81.2% (79.1-83.2) | inconclusive |

#### signal_eval nulls and tests, on panels: false alarms with no true edge

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `block_resampled_null` | pass 5.5% (4.2-7.0) | pass 4.8% (3.6-6.2) | fail 10.6% (8.8-12.5) | pass 4.3% (3.2-5.7) | too_cautious 0.0% (0.0-0.3) |
| `fixed_b_test` | pass 4.6% (3.5-6.0) | pass 4.5% (3.3-5.8) | fail 63.6% (60.7-66.4) | pass 4.9% (3.7-6.3) | pass 5.1% (3.8-6.5) |
| `naive_t_test` | pass 4.9% (3.7-6.3) | pass 4.7% (3.6-6.1) | fail 43.9% (41.0-46.9) | pass 4.7% (3.5-6.1) | pass 4.9% (3.8-6.4) |
| `nw_t_test` | pass 6.2% (4.8-7.7) | pass 5.5% (4.3-7.0) | fail 35.2% (32.4-38.1) | pass 5.1% (3.9-6.5) | pass 6.1% (4.7-7.6) |
| `shuffled_null` | pass 4.8% (3.6-6.2) | pass 4.4% (3.2-5.7) | fail 43.0% (40.1-46.0) | pass 4.6% (3.4-6.0) | fail 33.4% (30.6-36.2) |
| `signflip_test` | pass 4.7% (3.5-6.1) | pass 4.3% (3.2-5.7) | fail 63.8% (60.9-66.7) | pass 4.8% (3.6-6.2) | pass 5.1% (3.8-6.5) |

#### signal_eval nulls and tests, on panels: power with a planted edge

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `block_resampled_null` | reported 91.8% (90.3-93.2) | reported 99.9% (99.6-100.0) | reported 82.1% (80.1-84.1) | reported 63.0% (60.5-65.5) | reported 44.0% (41.5-46.6) |
| `fixed_b_test` | reported 85.0% (83.1-86.8) | reported 99.7% (99.3-99.9) | reported 86.8% (85.0-88.5) | reported 48.8% (46.2-51.4) | reported 46.3% (43.7-48.9) |
| `naive_t_test` | reported 92.7% (91.2-94.0) | reported 99.9% (99.6-100.0) | reported 92.4% (90.9-93.7) | reported 64.3% (61.8-66.7) | reported 60.3% (57.7-62.8) |
| `nw_t_test` | reported 93.0% (91.6-94.3) | reported 99.9% (99.6-100.0) | reported 88.0% (86.2-89.6) | reported 66.0% (63.5-68.4) | reported 62.5% (59.9-65.0) |
| `shuffled_null` | reported 92.5% (91.0-93.8) | reported 100.0% (99.7-100.0) | reported 92.0% (90.5-93.3) | reported 63.2% (60.7-65.7) | reported 93.4% (92.0-94.6) |
| `signflip_test` | reported 84.4% (82.4-86.2) | reported 99.6% (99.1-99.9) | reported 87.2% (85.4-88.9) | reported 46.8% (44.3-49.4) | reported 45.6% (43.0-48.2) |

#### Interval coverage, no edge (nominal 95%)

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `block_bootstrap_fit_heuristic` | pass 94.5% (93.0-95.8) | fail 93.1% (91.5-94.5) | fail 73.7% (71.1-76.3) | pass 93.9% (92.4-95.3) | pass 94.1% (92.6-95.4) |
| `block_bootstrap_length_12` | fail 93.4% (91.8-94.8) | fail 92.7% (91.0-94.1) | fail 64.4% (61.5-67.2) | fail 91.8% (90.1-93.4) | fail 92.0% (90.3-93.5) |
| `nw_error` | pass 93.9% (92.3-95.2) | fail 93.6% (92.0-95.0) | fail 36.1% (33.2-38.9) | pass 94.7% (93.3-96.0) | fail 93.3% (91.6-94.7) |

#### Interval coverage, planted (nominal 95%)

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `block_bootstrap_fit_heuristic` | pass 94.3% (92.7-95.6) | pass 93.7% (92.2-95.1) | fail 71.3% (68.5-73.9) | pass 94.5% (93.0-95.8) | pass 93.8% (92.2-95.1) |
| `block_bootstrap_length_12` | fail 93.0% (91.4-94.4) | fail 92.8% (91.1-94.2) | fail 62.6% (59.7-65.5) | fail 92.7% (91.0-94.1) | fail 91.5% (89.7-93.1) |
| `nw_error` | pass 93.8% (92.2-95.1) | pass 94.3% (92.8-95.6) | fail 36.3% (33.4-39.2) | fail 93.4% (91.8-94.8) | pass 94.6% (93.2-95.9) |

#### Stop rule `power_curve`: coverage of the true value (nominal 95%)

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `power_curve` | fail 84.1% (81.8-86.2) | fail 1.2% (0.7-2.0) | fail 93.4% (91.8-94.8) | pass 94.9% (93.5-96.2) | pass 94.0% (92.5-95.3) |

- tidy: true_power 0.93, mean_reps 166.6
- fat_tails: true_power 0.9998, mean_reps 50
- slow_signals: true_power 0.872, mean_reps 308.2
- few_assets: true_power 0.6613, mean_reps 586.3
- linked_assets: true_power 0.626, mean_reps 601.3

#### Stop rule `run_until_converged`: coverage of the true value (nominal 95%)

| Method | tidy | fat_tails | slow_signals | few_assets | linked_assets |
|---|---|---|---|---|---|
| `run_until_converged` | pass 94.1% (92.5-95.4) | pass 95.1% (93.6-96.2) | pass 94.2% (92.6-95.5) | pass 94.0% (92.5-95.3) | pass 94.9% (93.5-96.2) |

- tidy: true_mean_sharpe 0.005379, true_mean_sharpe_se 0.003573, mean_paths 253.4, converged_share 1
- fat_tails: true_mean_sharpe -0.003133, true_mean_sharpe_se 0.003549, mean_paths 254.1, converged_share 1
- slow_signals: true_mean_sharpe -0.01598, true_mean_sharpe_se 0.04002, mean_paths 1e+04, converged_share 0
- few_assets: true_mean_sharpe -0.003944, true_mean_sharpe_se 0.005059, mean_paths 457.6, converged_share 1
- linked_assets: true_mean_sharpe -0.005916, true_mean_sharpe_se 0.00502, mean_paths 456.4, converged_share 1

#### Self-tests and validators

| Task | Measure | Result |
|---|---|---|
| `selftest/A1` | power | reported 92.4% (90.9-93.7) |
| `selftest/A1_coverage` | coverage | fail 93.7% (92.2-95.1) |
| `selftest/A2` | power | reported 91.7% (90.2-93.1) |
| `selftest/A3` | power | reported 100.0% (99.8-100.0) |
| `selftest/A4_overlap/a_fresh_signal/nw_two_sided_rate` | false_alarm | fail 6.8% (5.4-8.4) |
| `selftest/A4_overlap/a_fresh_signal/fixed_b_rate` | false_alarm | pass 4.4% (3.3-5.8) |
| `selftest/A4_overlap/a_fresh_signal/signflip_rate` | false_alarm | pass 4.7% (3.5-6.1) |
| `selftest/A4_overlap/a_fresh_signal/nw_rate` | false_alarm | pass 6.2% (4.8-7.7) |
| `selftest/A4_overlap/a_fresh_signal/naive_rate` | false_alarm | pass 5.2% (4.0-6.7) |
| `selftest/A4_overlap/b_persistent_signal/nw_two_sided_rate` | false_alarm | fail 13.6% (11.7-15.8) |
| `selftest/A4_overlap/b_persistent_signal/fixed_b_rate` | false_alarm | fail 9.6% (8.0-11.5) |
| `selftest/A4_overlap/b_persistent_signal/signflip_rate` | false_alarm | fail 8.9% (7.3-10.7) |
| `selftest/A4_overlap/b_persistent_signal/nw_rate` | false_alarm | fail 10.3% (8.6-12.2) |
| `selftest/A4_overlap/b_persistent_signal/naive_rate` | false_alarm | fail 28.7% (26.1-31.5) |
| `selftest/A5` | power | reported 93.2% (91.8-94.4) |
| `selftest/A6` | power | reported 92.3% (90.8-93.6) |
| `selftest/A7` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/fat_tails/correct_generator_passes` | power | reported 0.0% (0.0-0.3) |
| `validator/backtest/fat_tails/gaussian_generator_passes` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/fat_tails/correct_passes/mean_z` | power | reported 97.3% (96.3-98.0) |
| `validator/backtest/fat_tails/correct_passes/std_ratio` | power | reported 44.6% (42.0-47.2) |
| `validator/backtest/fat_tails/correct_passes/skew_diff` | power | reported 42.3% (39.8-44.9) |
| `validator/backtest/fat_tails/correct_passes/kurt_ratio` | power | reported 36.8% (34.3-39.3) |
| `validator/backtest/fat_tails/correct_passes/ks_pvalue` | power | reported 86.8% (84.9-88.5) |
| `validator/backtest/fat_tails/correct_passes/hill_tail_diff` | power | reported 48.7% (46.1-51.3) |
| `validator/backtest/fat_tails/correct_passes/acf_r_lag1_diff` | power | reported 58.9% (56.4-61.5) |
| `validator/backtest/fat_tails/correct_passes/acf_abs_r_lag1_diff` | power | reported 80.8% (78.7-82.8) |
| `validator/backtest/fat_tails/correct_passes/ljung_box_r2_pvalue` | power | reported 4.4% (3.4-5.6) |
| `validator/backtest/fat_tails/correct_passes/corr_frobenius_ratio` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/few_assets/correct_generator_passes` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/few_assets/gaussian_generator_passes` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/few_assets/correct_passes/mean_z` | power | reported 99.4% (98.9-99.7) |
| `validator/backtest/few_assets/correct_passes/std_ratio` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/few_assets/correct_passes/skew_diff` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/few_assets/correct_passes/kurt_ratio` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/few_assets/correct_passes/ks_pvalue` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/few_assets/correct_passes/hill_tail_diff` | power | reported 47.2% (44.6-49.8) |
| `validator/backtest/few_assets/correct_passes/acf_r_lag1_diff` | power | reported 48.8% (46.2-51.4) |
| `validator/backtest/few_assets/correct_passes/acf_abs_r_lag1_diff` | power | reported 99.2% (98.7-99.6) |
| `validator/backtest/few_assets/correct_passes/ljung_box_r2_pvalue` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/few_assets/correct_passes/corr_frobenius_ratio` | power | reported 79.7% (77.5-81.7) |
| `validator/backtest/linked_assets/correct_generator_passes` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/linked_assets/gaussian_generator_passes` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/linked_assets/correct_passes/mean_z` | power | reported 99.1% (98.5-99.5) |
| `validator/backtest/linked_assets/correct_passes/std_ratio` | power | reported 22.9% (20.7-25.1) |
| `validator/backtest/linked_assets/correct_passes/skew_diff` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/linked_assets/correct_passes/kurt_ratio` | power | reported 93.8% (92.5-95.0) |
| `validator/backtest/linked_assets/correct_passes/ks_pvalue` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/linked_assets/correct_passes/hill_tail_diff` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/linked_assets/correct_passes/acf_r_lag1_diff` | power | reported 51.2% (48.6-53.8) |
| `validator/backtest/linked_assets/correct_passes/acf_abs_r_lag1_diff` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/linked_assets/correct_passes/ljung_box_r2_pvalue` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/linked_assets/correct_passes/corr_frobenius_ratio` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/slow_signals/correct_generator_passes` | power | reported 0.0% (0.0-0.3) |
| `validator/backtest/slow_signals/gaussian_generator_passes` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/slow_signals/correct_passes/mean_z` | power | reported 15.2% (13.4-17.1) |
| `validator/backtest/slow_signals/correct_passes/std_ratio` | power | reported 30.5% (28.1-32.9) |
| `validator/backtest/slow_signals/correct_passes/skew_diff` | power | reported 54.9% (52.3-57.5) |
| `validator/backtest/slow_signals/correct_passes/kurt_ratio` | power | reported 93.6% (92.3-94.8) |
| `validator/backtest/slow_signals/correct_passes/ks_pvalue` | power | reported 2.6% (1.8-3.5) |
| `validator/backtest/slow_signals/correct_passes/hill_tail_diff` | power | reported 9.6% (8.1-11.2) |
| `validator/backtest/slow_signals/correct_passes/acf_r_lag1_diff` | power | reported 99.6% (99.1-99.9) |
| `validator/backtest/slow_signals/correct_passes/acf_abs_r_lag1_diff` | power | reported 99.4% (98.8-99.7) |
| `validator/backtest/slow_signals/correct_passes/ljung_box_r2_pvalue` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/slow_signals/correct_passes/corr_frobenius_ratio` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/tidy/correct_generator_passes` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/tidy/gaussian_generator_passes` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/tidy/correct_passes/mean_z` | power | reported 97.1% (96.1-97.9) |
| `validator/backtest/tidy/correct_passes/std_ratio` | power | reported 99.7% (99.3-99.9) |
| `validator/backtest/tidy/correct_passes/skew_diff` | power | reported 99.4% (98.9-99.7) |
| `validator/backtest/tidy/correct_passes/kurt_ratio` | power | reported 100.0% (99.8-100.0) |
| `validator/backtest/tidy/correct_passes/ks_pvalue` | power | reported 95.6% (94.4-96.6) |
| `validator/backtest/tidy/correct_passes/hill_tail_diff` | power | reported 35.6% (33.2-38.2) |
| `validator/backtest/tidy/correct_passes/acf_r_lag1_diff` | power | reported 73.8% (71.5-76.0) |
| `validator/backtest/tidy/correct_passes/acf_abs_r_lag1_diff` | power | reported 97.2% (96.2-97.9) |
| `validator/backtest/tidy/correct_passes/ljung_box_r2_pvalue` | power | reported 0.0% (0.0-0.2) |
| `validator/backtest/tidy/correct_passes/corr_frobenius_ratio` | power | reported 100.0% (99.8-100.0) |
| `validator/signal_eval/same_maker_trusted` | power | reported 100.0% (99.8-100.0) |
| `validator/signal_eval/wrong_overlap_trusted` | power | reported 0.0% (0.0-0.2) |

#### Inconclusive or reduced-precision results and why

- `generator/MultivariateGenerator/tidy/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/MultivariateGenerator/fat_tails/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/MultivariateGenerator/slow_signals/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolGaussianGenerator/linked_assets/false_alarm`: 1900 repetitions failed; first: ValueError: Maximum supported dimensionality is 21201.
- `generator/SobolMultivariateGenerator/tidy/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/fat_tails/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/slow_signals/false_alarm`: 1900 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/linked_assets/false_alarm`: 1900 repetitions failed; first: ValueError: Maximum supported dimensionality is 21201.
- `generator/MultivariateGenerator/tidy/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/MultivariateGenerator/fat_tails/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/MultivariateGenerator/slow_signals/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolGaussianGenerator/linked_assets/power`: 2500 repetitions failed; first: ValueError: Maximum supported dimensionality is 21201.
- `generator/SobolMultivariateGenerator/tidy/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/fat_tails/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/slow_signals/power`: 2500 repetitions failed; first: ValueError: cov must be (1, 1) to match mu, got ()
- `generator/SobolMultivariateGenerator/linked_assets/power`: 2500 repetitions failed; first: ValueError: Maximum supported dimensionality is 21201.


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

## Appendix: every caller line

Every line the caller scan found outside the old packages, by kind and file. The code of each line is in `audit/results/connection_callers.json`.

### Engine or routine code (42 lines in 10 files)

- `routine:_prepared/_code/signal_eval/simulation/harness.py`: 1
- `routine:_prepared/_code/signal_eval/simulation/power.py`: 12, 18, 19, 22, 35
- `routine:_prepared/_code/signal_eval/simulation/selftests.py`: 17, 51, 61, 62, 71, 80, 81, 105, 106, 133
- `routine:_prepared/_code/signal_eval/simulation/validator.py`: 59
- `routine:_prepared/_smoke-score/signal/make_data.py`: 21, 25
- `routine:gate.py`: 466
- `routine:lib/montecarlo.py`: 7, 38, 39, 45
- `routine:lib/score.py`: 21, 482, 495, 500, 501, 502, 503, 522, 528, 530, 538, 540, 556, 557
- `routine:prep.py`: 624, 737
- `routine:specs/_smoke-score/make_data.py`: 21, 25

### Research notebook or example (122 lines in 19 files)

- `repo:backtest_engine2/notebooks/arhmm_oil_faithful/cell8_mc.json`: 4
- `repo:backtest_engine2/notebooks/arhmm_oil_faithful/run_mc.py`: 1, 28, 29, 30, 31, 32, 33, 70, 71, 72, 75, 91, 93, 136
- `repo:backtest_engine2/notebooks/x045_flow_fragility/cell_09.py`: 1, 22, 45, 46, 57
- `repo:backtest_engine2/notebooks/x045_flow_fragility/cell_09_probe.py`: 1, 12, 23, 25
- `repo:backtest_engine2/notebooks/x045_flow_fragility/cell_09b.py`: 1, 11, 12, 20, 35
- `repo:backtest_engine2/notebooks/x049_btc_propagation/cell_21.py`: 1, 16, 24, 25, 26, 32, 33, 34, 37, 46, 52
- `repo:backtest_engine2/notebooks/x049_btc_propagation/cell_22.py`: 4
- `repo:backtest_engine2/notebooks/x049_btc_propagation/cell_23.py`: 6
- `repo:backtest_engine2/notebooks/x049_btc_propagation/cell_26.py`: 1, 11, 25, 38, 39, 40
- `repo:backtest_engine2/notebooks/x049_btc_propagation/x049_btc_propagation.ipynb`: 7, 1442, 1450, 1451, 1452, 1458, 1459, 1460, 1463, 1472, 1478, 1533, 1628, 1952, 1966, 1979, 1980, 1981
- `repo:backtest_engine2/notebooks/x049_btc_propagation_TEST/cell_26.py`: 1, 11, 25, 38, 39, 40
- `repo:backtest_engine2/notebooks/x049_btc_propagation_TEST/x049_btc_propagation_TEST.ipynb`: 7, 792, 806, 819, 820, 821
- `repo:backtest_engine2/notebooks/x101_eda_autorun/cell_15.py`: 1, 22, 49, 291, 305, 314
- `repo:backtest_engine2/notebooks/x101_eda_autorun/x101_eda_autorun.ipynb`: 7, 4540, 4567, 4809, 4823, 4832
- `repo:backtest_engine2/pmm_strategy.ipynb`: 7, 4157, 4169, 4210, 4211, 4212, 4213, 4214, 4215, 4231, 4232, 4233, 4236, 4242
- `repo:backtest_engine2/tfg_cell_12_mc.py`: 2
- `repo:backtest_engine2/trend_following_gold.ipynb`: 7, 310
- `repo:examples/_build.py`: 39, 79, 114, 285, 339, 352, 445
- `repo:examples/end_to_end.ipynb`: 13, 68, 292, 908, 1156, 1192, 1217, 1386

### Doc (127 lines in 30 files)

- `repo:MC_DESIGN.md`: 7, 43, 58, 66, 67, 70, 72, 76, 84, 191, 231, 238, 241, 257, 263, 264, 304
- `repo:backtest_engine2/PROTOCOL.md`: 85, 188
- `repo:backtest_engine2/README.md`: 43
- `repo:backtest_engine2/notebooks/x101_eda_autorun/ATTEMPTS.md`: 39
- `repo:backtest_engine2/notebooks/x101_eda_autorun/BELIEFS.md`: 128
- `repo:backtest_engine2/notebooks/x101_eda_autorun/PLAN.md`: 93
- `repo:backtest_engine2/notebooks/x101_eda_autorun/alpha_log_provided.md`: 89, 548
- `repo:backtest_engine2/notebooks/x101_eda_autorun/cell_15_report.md`: 5, 9, 60
- `repo:backtest_engine2/notebooks/x101_eda_autorun/cell_15_rule.md`: 57, 144, 153
- `repo:backtest_engine2/notebooks/x102_eda_haiku/MC_NOTE.md`: 3
- `repo:backtest_engine2/notebooks/x102_eda_haiku/alpha_log_provided.md`: 89, 548
- `repo:backtest_engine2/notebooks/x103_eda_haiku/MC_NOTE.md`: 3
- `repo:backtest_engine2/notebooks/x103_eda_haiku/alpha_log_provided.md`: 89, 548
- `repo:backtest_engine2/notebooks/x105_eda_sonnet/MC_NOTE.md`: 3
- `repo:backtest_engine2/notebooks/x105_eda_sonnet/alpha_log_provided.md`: 89, 548
- `repo:backtest_engine2/signal_eval/BUILD_LOG.md`: 195
- `repo:backtest_engine2/signal_eval/MODULE_WALK.md`: 49, 287, 293, 305, 306, 307, 308, 309, 310, 311, 312, 313, 594
- `repo:backtest_engine2/signal_eval/MONTE_CARLO_NOTES.md`: 25, 67
- `repo:backtest_engine2/skills/00-overview.md`: 93, 94, 98, 116, 117, 194
- `repo:backtest_engine2/skills/02-strategy.md`: 77, 341, 342
- `repo:backtest_engine2/skills/10-simulation.md`: 7, 11, 12, 19, 20, 21, 22, 23, 24, 25, 44, 45, 47, 48, 55, 62, 72, 76, 117, 128, 131, 135, 157, 163, 168
- `repo:backtest_engine2/skills/11-registry.md`: 264
- `repo:prd.md`: 194
- `routine:BUILD_LOG.md`: 164, 307
- `routine:RUNBOOK.md`: 64, 85, 126
- `routine:SPEC.md`: 46, 77, 144
- `routine:SPEC_ENGINE.md`: 66, 67, 68, 69, 70, 71, 72, 73, 74, 101, 121
- `routine:_prepared/_code/signal_eval/BUILD_LOG.md`: 195
- `routine:_prepared/_code/signal_eval/MODULE_WALK.md`: 49, 287, 293, 305, 306, 307, 308, 309, 310, 311, 312, 313, 594
- `routine:_prepared/_code/signal_eval/MONTE_CARLO_NOTES.md`: 25, 67

### Old test (backtest) (0 lines in 0 files)



### Old test (signal_eval or routine) (61 lines in 5 files)

- `repo:backtest_engine2/signal_eval/tests/test_stage3.py`: 6, 7, 8, 9, 10, 20, 21, 25, 30, 31, 38, 39, 47, 49, 50, 54, 56, 57, 58, 67, 68, 73, 74, 83, 84, 86, 92, 94, 99, 100, 102, 211, 213, 214, 223, 224, 227, 231, 241, 243, 244, 246, 247, 253, 254, 255
- `repo:backtest_engine2/signal_eval/tests/test_stage4.py`: 10, 11, 22, 23
- `routine:tests/test_engine_spec.py`: 176
- `routine:tests/test_montecarlo.py`: 106, 117, 129, 135, 143, 241
- `routine:tests/test_score.py`: 84, 270, 295, 551
