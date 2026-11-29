# Generators for simulated markets - build log

Unattended build, started 2026-11-14 from the start prompt in `SPEC.md` section 10. Stages follow SPEC section 8. Each stage lists its steps before work starts, then results.

Run tests from `backtest_engine2`: `python -m pytest mc_generators/tests -q`. The `conftest.py` in this folder also lets them run with `mc_generators` as the working directory.

Rules carried from `mc_standard` section 8: no stopping between stages; stop with a failure report only after three genuine fix attempts on a stage's tests, a missing decision that would change a result, a need to edit old code or read sealed or real data, or a Kaggle upload that can't be confirmed private. Plus SPEC section 8's extra rules: Kaggle for heavy runs (8 hours, read per test), memory-safe reruns, and a failure report when a source gap blocks a Tier 1 model.

Source papers are read in `C:\Users\User\Downloads\needed papers` and never copied here. Text and OCR extracts live only in the session scratchpad.

## ASSUMPTIONS (naming and layout; conservative choices)

- A1. **Refusal type.** `mc_standard`'s `CheckFailure` accepts only its own rule IDs, and `mc_standard` is not edited. Model refusals therefore use a new `FitRefused` error in `base.py`, with the same fields (`code`, `message`, `found`, `expected`, `next_steps`). Rules that `mc_standard` already owns are raised through it: sealed dates (Q6), a missing judgement value (Q7), and an impossible block length (G5).
- A2. **Dates outside the learning window.** SPEC section 3 names Q6 for both sealed dates and dates outside the window. Q6's text is "Sealed dates were touched", so a sealed date raises Q6 and a date outside the stated window raises B3 ("Generator's learning window disagrees with the plan's"). Both come from `mc_standard`.
- A3. **Card learning window** is the window the caller states, which the fitted dates must lie inside. That is the value a plan must match (B3).
- A4. **Tests run from `backtest_engine2`**, as `mc_standard`'s do. `conftest.py` puts `backtest_engine2` on the path so `/verify` can run from this folder.

## Stage 0 - baseline (2026-11-14 13:45)

Hashed 2,010 files outside this folder before writing any code: the repo (git's listing, minus `backtest_engine2/mc_generators/`), `C:\Users\User\backtest-routine` and `C:\Users\User\regime-switch`. `audit/hash_tree.py` is new code mirroring `mc_standard/audit/hash_tree.py`; sealed-named files are compared by size and write time and never opened. Baseline: `audit/baseline_hashes.json`. The repo already had uncommitted changes from the user's other work at that time (see git status at session start); the baseline records them as they were.

## Stage 1 - contract and shared fitting

Steps: `base.py` (contract, input checks, refusals, cards from the claims table, `sample_paths`, `to_prices`); `claims.py` (keeps and breaks per generator, with conditions on settings); `fitting.py` (covariance routes, numeric derivatives, sandwich errors, checked optimizer, t law, GARCH and DCC likelihoods, Press cumulants); tests.

Sources re-read for this stage (scratchpad extracts, not copied here): Lange et al. App. A.1-A.3 (EM weights `(nu+k)/(nu+delta)`, grid over `nu`, possible multiple maxima); Bollerslev 1986 Theorem 2 (`E e^4 = 3 w^2 (1+a+b) / [(1-a-b)(1-b^2-2ab-3a^2)]`); Engle 2002 eqs. 23, 27-33 (two-step fit and its covariance); Press 1967 II.6, II.9-II.13 and fn. 5 (cumulants, root rule, zeroing).

Result: done. 18 tests pass.

Decisions made in code, all logged:
- **Optimizer bounds are an evaluation domain, not constraints.** GARCH and DCC fits use L-BFGS-B with box bounds only so the likelihood can be evaluated (`omega >= 1e-8` of the sample variance, coefficients `>= 0`, `|phi| < 0.9999`, coefficients `<= 1.5`). A fit that ends on any bound is refused (`constraint`), because the unconstrained maximum would lie beyond it. Stationarity (`alpha + beta < 1`) is not bounded at all: it is checked after the fit and refused if broken. Nothing is clamped.
- **GJR form.** The fit uses the two coefficients `a_free` (shocks without the indicator) and `a_ind` (with it), each `>= 0`, so the variance stays positive for every shock size. Reported as GJR's `alpha = a_free`, `gamma = a_ind - a_free`. A fit needing `alpha + gamma < 0` ends on the `a_ind >= 0` bound and is refused, naming the coefficients (V4).
- **`nu` search grid** `2.02` to `400`, 80 points (log spaced), then a bounded search between the best point's neighbours. A computational grid, not a default: `nu` is fitted or stated. A maximum at the top of the grid is refused as `not_identified` (no heavier tail than normal can be told apart); at the bottom, `constraint` (no covariance).
- **Press's root rule.** Press says his equation II.10 has exactly two real roots of opposite sign and to take the one giving `lambda > 0`. The code derives II.10 from II.6 (`2 theta^4 - 4c theta^2 + 3 (K4/K1) theta - c^2 = 0`, `c = K3/K1`), keeps real roots with `K1/theta > 0`, and refuses if none or more than one qualify.

## Stage 2 - resampling generators

Steps: `resample.py` with `IidResample`, `Permutation` and `BlockBootstrap` (stationary, circular, moving; length stated; G5 through `mc_standard.chunk_comparison`; Politis-White suggestions per asset in the fit record, as information only); the contract test table (`tests/cases.py`, one stated-settings example per generator) and contract tests for acceptance 1-5; resampler tests.

Result: done. Contract tests pass for the three resamplers (signatures, card from the claims table, C4 stream check, same output at 1 and 4 workers, Q6 and B3, moments vary by seed). `test_every_planned_generator_has_a_case` is meant to fail until every generator in the claims table exists.

The signal_eval reuse candidates (`block_resampled`, `window_replay`) were read, not wrapped: each seeds its own `default_rng(seed)` from an integer and resamples only the answer, so the new samplers take the caller's stream instead. `PermutationGenerator`'s row shuffle (an E5 reuse candidate) is matched in behaviour, not imported.

## Stage 3 - gbm, student_t, merton_jump

Steps: `gaussian.py`, `heavy.py`, `jumps.py`; a `ModelFitted` base in `base.py` carrying the stated `parameter_uncertainty` (`fixed` or `refit_per_path`); tests.

Result: done. 78 tests pass.

- `gbm`: drift is the log drift per step; the fit record also gives the arithmetic drift (P4) and robust variance SEs. Card reports drift SEs (P11).
- `student_t`: EM with `nu` known; `nu` stated or fitted by profile. The fit record keeps the whole profile, the count of local maxima on the grid and a profile interval. Robust SEs are given for the mean only; the scale matrix has `k(k+1)/2` entries and gets no SEs (noted in the record). Fewer dates than assets + 2 is refused.
- `merton_jump`: fit is Press's per-asset cumulant match, `independent` jumps only. Delta-method robust SEs on the sample moments.

**FAILURE REPORT (partial, one option) - fitting `merton_jump` with `common` jumps.** Press III (pp. 324-326) gives the market-wide jump model and its cumulant equations up to order 6, and says only that they "may be solved numerically". It gives no algorithm and no rule for picking among roots, and its sixth-cumulant equations use only the first two securities, so the answer depends on asset order. No other source in `GENERATOR_BRIEF.md` describes this fit. Filling the gap would mean inventing a solver and a root rule, so `fit` with `jump_dependence='common'` refuses (`unsupported`). A common-jump model can still be stated with `direct()` and simulated exactly. The rest of the build continues: this blocks one option, not the Tier 1 generator, whose `independent` fit is fully sourced. User decision needed: supply a source for the Press III solution, or keep `common` as direct-only.

## Stage 4 - garch, then dcc

Steps: `garch.py` (per-asset QML with analytic scores in numba, robust SEs, GJR with the sign stated, AR(1) or constant mean, three innovation laws, two starts plus burn-in, `direct`, the burn-in doubling check); `dcc.py` (two steps, eq. 33 errors, three laws on the de-correlated shocks); tests.

Result: done. Tests pass, including recovery of GJR's coefficient under both sign conventions (they mirror each other) and a refusal when the data need `alpha + gamma < 0` (GJR's own monthly sign).

Decisions:
- **Persistence with asymmetry** is `alpha + beta + gamma * E[z^2 I]`, with `E[z^2 I] = 1/2` for the symmetric laws and the residuals' own value for `resampled`. Theorem 1 covers the symmetric GARCH only; the extension is INFERENCE. The fourth-moment condition is reported as `E[(a(z) z^2 + beta)^2] < 1`, which is Bollerslev's `3a^2 + 2ab + b^2 < 1` for normal GARCH (also reported separately). The extension is INFERENCE.
- **Burn-in check (acceptance 9c)** is `with_burn_in_check(master_seed, n_paths, n_steps)`. It reruns with the burn-in doubled on the same streams, path by path, and compares mean squared return and equal-weight maximum drawdown; a change beyond the 99% interval flags the burn-in. The result goes on a copy's card and fit record. It is a separate call because `fit` must not draw random numbers.
- **DCC error correction** follows eq. 33 with numeric derivatives. `S` is held at its estimate, so its own estimation error is not in the SEs (noted in the fit record). `S` must be positive definite; with too few dates it is refused, never jittered.
- **DCC laws beyond normal** (`student_t` with one `nu`, `resampled` de-correlated residuals) are INFERENCE: Engle states only normal and t(4) variants.

## Stage 4b - QuantGAN wrapper: deferred

Not in this build (user decision 2026-11-14, SPEC section 8 item 4b). The contract (`fit`, `sample`, `card`, `fit_record`, stated seeds) needs no change to take it later.

## Stage 4c - regime_switch

Steps: `regime.py` wrapping `regime-switch/regime_switch/hmm.py` read-only; tests.

Result: done. Recovers a two-state chain; refuses several assets (the repo's HMM is univariate) and fitting t states (the repo has no t-state Baum-Welch; t states can be stated with `direct`). A test checks that no bytecode or numba cache was written into the repo: the import sets `sys.dont_write_bytecode` and points numba's cache at `mc_generators/.numba_cache`.

Decisions:
- `hmm.fit` gives no convergence flag, so after a fit one more EM sweep is run; a gain above the stated tolerance refuses the fit as not converged. A variance at the repo's floor (`1e-12` of the sample variance) refuses it as degenerate.
- A state with `P(stay) <= 0.5` is flagged on the card as non-persistent, using the repo's own rule (`hmm.fit(persistent=True)`). No threshold was invented.
- Robust SEs use the per-step predictive log densities from the forward filter, with the initial distribution held at its fit.
- K-state simulation is new code (the repo's `sim.markov_chain` is two-state); it starts from the stationary distribution (Hamilton 4.1) or the stated `last_filtered`.

## Stage 4d - ranking panels

Steps: `panels.py` with `PanelDateBlocks`, `PanelStockResample` and `PanelTwoWay`; tests.

Result: done. 139 tests pass in total (one skip by design).

Menzel's Example 1.5 was re-read from the arXiv copy (scratchpad only): `Y*_it = Ybar + a*_i + g*_t + e*_it`, each drawn "with replacement from the estimated marginal distributions". The code does exactly that, with `e*` drawn independently over stocks and dates. Menzel shows this simple form is not uniformly valid; the card says so.

## Stage 5 - known-answer record (SPEC 5.3)

Steps, written before the runs:
1. `known_answers/keeps_breaks.py`: one measure per claim measure; `tests/test_claims.py` runs every claim (acceptance 4). The record reruns each claim on 20 seeds and reports the share holding.
2. `known_answers/laws.py`: law checks against closed forms at 1,900 runs (acceptance 6, 9).
3. `known_answers/recovery.py`: recovery at 250 and 2,500 rows (Press: 360 and 2,500; DCC: Engle's design at 1,000), 1,900 runs per cell (acceptance 7, 9b).
4. `known_answers/linked_assets.py`: the linked-assets investigation (item 7), before any generator is called fit for linked assets.
5. `known_answers/battery.py`: each generator as a luck test's null on mc_standard's families, at 1,900 and 2,500 runs, paired with the audit's data by namespace and seed (item 4).
6. Burn-in doubling for `garch` and `dcc` (item 5). Step error (item 6): every generator here is exact on its grid, so none needs it.
7. `known_answers/run_record.py`: projection first, then a resumable run as its own process; results in `known_answers/results/`.

**Test-design corrections made while writing the claim measures** (each a fix to the test, not to a generator; the generators were unchanged):
- The first "keeps" rule judged the generated mean against the population's 95% range. A fitted generator reproduces the dataset it was fitted to, not the population, so it failed about 5% of the time by design. The rule is now: the generated mean lies within the width of the real 95% range of the fitted dataset's own value. "Breaks" is unchanged (generated mean outside the real range).
- Kurtosis is too unstable to compare against one dataset (mc_standard I3), so tail claims use `q99(|r|) / q50(|r|)`.
- Some made-up inputs sat on a model's boundary, where a refusal is the right answer: DCC on constant zero correlation (`a = 0`), GJR with `alpha` near 0, Press data with tight jump sizes. The inputs were changed to have the feature the claim names. When a generator refuses a made-up dataset, the measure draws another (at most 5) and reports every refusal; settings are never changed.
- Panel claims were tested on panels with stock and date effects together; each now uses input with only the feature it names.

**Findings while building (reported, not hidden):**
- `merton_jump` fits at 2,000 rows were refused for a negative variance about 15% of the time (9 of 60), and their tails come out slightly light (tail ratio 10.3 against 10.9; the stated model reproduces 11.0, so the simulator is right and the bias is in estimation). The heavy-tails claim held on 5 of 6 seeds at test size.
- DCC refuses about half of the fits on constant-correlation data: the maximum sits on `a = 0`. When correlation does not move, `dcc` is the wrong generator; `garch` with `resampled` innovations keeps same-date links.
- **SPEC 5.3 item 1's DCC law is only approximate.** From eq. 23, the stationary mean is `E[Q] = ((1-a-b) S + a E[R]) / (1-b)`, which equals `S` only if `E[R_t] = S`. It is not exactly: with `a = .05, b = .90, rho = .5`, `E[R]` is about 0.007 below S and `E[Q]` about 0.004 below. The law check tests the exact identity and reports the gaps.

### Linked assets: the cause (SPEC 5.3 item 7, acceptance 11)

**Found.** Measured on `linked_assets` price paths (250 dates x 200 assets), 400 datasets per row, 99 draws per test, seed 20261109, new code only (`known_answers/linked_assets.py`):

- The maker gives each asset's signal a part that is constant over time (`0.5 x loading_i`), and the answer is `factor_t x loading_i + noise`. The luck-test statistic therefore contains `D = (realized mean of the factor) x mean_i(constant part x loading)`. D is pure luck, with expected value 0, but it is fixed by each asset's realized sample mean.
- **D carries 98.8% of the statistic's variance** on no-edge data (correlation 0.984).

| Null (new code) | Mechanism | False alarms | Power | Old generator it mirrors |
|---|---|---|---|---|
| GBM with fitted per-asset means | null centre moves with D (slope 0.996) | 0.0% | 4% | Multivariate 0.0% / 3.3% |
| i.i.d. date resample | bootstrap centred on the data (slope 0.998) | 0.0% | 5% | block bootstrap 0.0% / 3.8% |
| GBM, zero means, full covariance | draws vary D around 0 like the data | 3.5% | 43% | none |
| GBM, zero means, no cross-asset covariance | draws lack D's variation (slope 0.000) | **35%** | not run | GARCH (one pooled mean, one variance) 36.7% |
| Date permutation | D identical in every draw: conditions on it | 6.0% | 100% | Permutation 4.5% / 100% |

So the old results are explained:
- Generators that copy each asset's sample mean (Gaussian per asset, multivariate, block bootstrap, jump overlay) centre the null on the observed luck term. They are too cautious and have almost no power.
- The old GARCH pooled one mean and one variance across assets, so its draws have no factor structure and no D, and it raises false alarms.

**What this means for the new generators.** Every model-based generator here fits per-asset means (`gbm`, `student_t`, `merton_jump`, `garch`, `dcc`), and `iid_resample` and `block_bootstrap` resample around the data. On this family and this statistic they are expected to be too cautious and powerless, as the old ones were. That is a property of the statistic on this data, not a fitting bug. A luck test on linked assets needs a null that conditions on per-asset means (date permutation), or one stated with zero means and the factor covariance kept. No generator is called fit for linked assets on the strength of a pass; the battery below reports them as measured.

### Record results (run finished 22:40; regime tasks rerun after the fix below)

Full tables: `known_answers/RECORD.md`, built from `known_answers/results/` by `build_record`. Highlights:
- **Laws:** every closed-form check holds, for GBM (P4 mean and median growth), Student t, Merton (Press II.5, II.7; eq. 2-3), GARCH (Theorem 1; Theorem 2 fourth moment), DCC (positive definite; the exact eq. 23 identity) and regime (stationary start; time share). The two approximate DCC gaps are reported: `E[Q] - S = -0.0030` and `mean R - S = -0.0063`, both beyond MC error, as derived above.
- **Recovery:**
  - GBM: drift SE coverage 94.8% at 250 rows and 95.0% at 2,500. The drift SE is 2.1 times the drift at 250 rows.
  - Student t: ν median 5.19 at 250 rows (bias +1.6) and 5.01 at 2,500.
  - Merton (Press): 31% of monthly_360 fits refused and 3.6% of daily_2500 fits; λ SE coverage 83-86%.
  - GARCH: the Bollerslev-Wooldridge bias shows. Persistence is −0.058 to −0.073 low at 250 rows and −0.003 to −0.006 at 2,500. Robust-SE coverage is 82-97% at 250 rows and 92-95% at 2,500. At 250 rows, 19% of fits at persistence 0.99 are refused.
  - DCC (Engle's paths): mean absolute correlation error is 0.007 on constant correlation, where 58% of fits are refused (`a` on its edge), and 0.07-0.23 on the moving paths, where under 1% are refused.
  - Regime: see the next section.
- **Burn-in doubling:** neither GARCH (persistence 0.99) nor DCC is flagged at burn-in 100 or 1,000.
- **Linked assets at 1,900 datasets:** D carries 98.6% of the variance, which confirms the 400-dataset finding above. Permutation gives 5.2% false alarms and 100% power. Zero means with the full covariance give 4.8% and 45.6%. Zero means without cross-asset covariance give 33.9% false alarms.
- **Claims:** 45 of 48 claims held on all 20 seeds. Three held on fewer: `merton_jump` heavy tails 12/20, `garch` conditional tails 18/20, `regime_switch` exponential decay 19/20.
- **Battery, model fits on families without the model's feature:** `merton_jump` refuses 53-100% of datasets (`negative_variance`: no jumps to match). `garch` refuses 64% on `tidy` and 100% on `few_assets` and `linked_assets` (α on its edge in at least one asset). On `fat_tails`, which has clustering, 97% of fits succeed and false alarms are 4.0%. These cells show as inconclusive in COMPARISON.md, never as passes.

### Regime fix after the record: a transition probability on its edge is refused

The record's log showed `RuntimeWarning: divide by zero` from the card text ("mean sojourn 1/(1-p)") at least 42 times. Most came on `slow_signals` battery data, plus one in regime recovery. A fitted stay probability of exactly 1 is an absorbing state: a maximum on the constraint's edge, which GARCH and DCC already refuse. `_estimate` now refuses such fits as `constraint`, using the shared `fitting.at_bounds` rule and tolerance. The card prints "absorbing: never left" for a stated (`direct`) chain with stay 1. A test was added (`test_refuses_a_transition_probability_on_its_edge`), and SKILL.md section 5 names the case. The superseded results were moved to `results/_superseded_regime_edge/` and these tasks rerun under the new code hash: claims, recovery/regime_switch and the 10 regime battery cells. Claims are unchanged on all 48. **Regime recovery at 250 rows now refuses 579 of 1,900 fits (30%; it was 18).** The benchmark chain stays 0.996 / 0.985, so 250 rows often contain one switch or none. Those fits had been reported before as recoveries with a stay of 0 or 1. At 2,500 rows there are no refusals and accuracy is 0.987, as before. In the battery, regime refusals rose on `tidy` (false alarms: 25 → 373 of 1,900; power: 37 → 503 of 2,500), `fat_tails` (2 → 27; 3 → 35) and `slow_signals` (0 → 35; 0 → 39). The outcomes barely moved: tidy false alarms 5.1%; slow_signals false alarms 9.8% → 8.8%, still beyond 5%. The rerun finished at 23:5x with no error files.

After the rerun, the log showed two warnings from the regime forward filter (`regime.py:80-81`): a predictive density underflowed to 0 at a parameter step taken for the numerical derivatives, so that fit's robust errors came back `None`. The battery does not read standard errors, so no result changes. The note in the fit record said "a parameter is at its edge", which was wrong for this case. The note now names both causes. This is a text change only, made after the results were saved, so the final code hash differs from the rerun's. Hashes are listed in RECORD.md and COMPARISON.md.

## RULE BREACH - one bytecode file written into `regime-switch` (found 2026-11-14 14:55)

**What happened.** The first recovery trial (14:33) imported the repo's `regime_switch.sim` through a plain `sys.path` import in `known_answers/recovery.py`, without the bytecode guard that `regime.py` used for `hmm`. Python wrote `regime-switch/regime_switch/__pycache__/sim.cpython-313.pyc` (a cache of the repo's own source; no source file was changed). The test `test_no_bytecode_or_cache_written_into_the_repo` caught it on the next full run.

**Fix.**
- Every import of the repo now goes through `regime.repo_module(name)`, which sets `sys.dont_write_bytecode` and points numba's cache into this folder.
- The test now also runs the recovery path that leaked.
- The cache folder I created was deleted. It did not exist at the start of the session (checked at 13:3x: `regime_switch/__pycache__` absent).
- The record run then in progress (started 14:43, still on its first task) was stopped and relaunched at 15:03 with the fixed code, because its loaded code would have written the file again. No result had been saved.

`audit/hash_tree.py` skips `__pycache__` (as mc_standard's does), so the hash check alone would not have shown this; the test is what guards it.

## Stage 6 - realism and usefulness report

Steps: `report.py` (`build_report`, `render`, `save_report`); tests for acceptance 13-14.

Result: done. 5 tests pass.
- Real data must come with dates inside the card's learning window (B3) and off sealed dates (Q6).
- Held-out stretches must lie outside the learning window (B3) and share one length.
- Flags are raised in both directions. For statistics the user marks as risk measures (`higher_is_riskier` or `lower_is_riskier`), the flag says plainly when the generator makes risk look smaller.
- A GBM (normal innovations) fitted to a made-up t(3) series is flagged on the tail ratio as making risk look smaller (acceptance 14).
- No pass or fail word appears in the rendered text (tested with a word-boundary search).

## Stage 7 - comparison with the old generators

Steps: `compare_old.py` (`run` reruns the 11 old generators and signal_eval's two resampling nulls through `mc_standard.audit.adapters`, with the audit's access guard and `-B`; `table` writes `COMPARISON.md` with both code hashes and a check that each old rerun reproduces the audit's saved counts). It was planned to run after the record; in the end it ran beside it on 4 workers.

**Old reruns done (by 20:00).** That is 130 rows: 11 old generators and 2 panel nulls, × 5 families × 2 measures. Each one matched the audit's saved event counts exactly (the table's reproduction check). The access log has 521 lines. Examples: `shuffled_null` linked_assets false alarms are 33.4% (fail); GARCH linked_assets is 36.7%, the same as in the audit. **COMPARISON.md built** after the record: 130 old rows, 118 new rows, both code hashes, and the reproduction check (exact match). What it shows:
- **Price paths, resamplers and gbm:** they behave like their old counterparts. `slow_signals` fails at about 41% for every generator that breaks date order or has no memory (old and new alike). The new `block_bootstrap`, with its block length from the Politis-White rule on the cross-sectional mean, gets `slow_signals` to 8.5% false alarms, still a fail, and 72% power. The old block bootstrap gave 5.9% and 67%; its block rule differs. `linked_assets`: per-asset means make every resampler and gbm too cautious (0.0%), and only `permutation` passes (4.4%, 100% power). This is the cause found above.
- **Price paths, fitted models:** every cell of `student_t`, `merton_jump`, `garch`, `dcc` and `regime_switch` is inconclusive, because refused fits count as failed repetitions under E8. The battery's families are Gaussian or simple factor data, so most of them lack the feature each model needs. ν is not identified on normal data. Press finds no admissible jump variance. GARCH's α sits on its edge. DCC needs at least two assets per step and refuses one series. The regime fit is univariate and its transition matrix hits its edge. Refusals are the right answer here. They show these generators are not drop-in luck-test nulls on featureless data; the old adapters never refused, and silently fitted whatever they got.
- **Panels:** `panel_date_blocks` passes `slow_signals` (5.4%; the old block-resampled null failed at 10.6%) and is too cautious on `linked_assets`, like every per-date resampler. `panel_stock_resample` and `panel_two_way` fail on `linked_assets` (37.4% and 35.9%), close to the old `shuffled_null` (33.4%). Resampling stocks breaks the cross-stock factor link. They also fail slightly on `few_assets` (7.0% and 6.7%), as Menzel warns for small N.

## Stage 8 - SKILL.md and the fresh-agent trial

Steps: `SKILL.md` in `mc_standard/SKILL.md`'s format; `tests/refresh_skill.py` (refusal table and `source:` line numbers regenerated from the code); `tests/test_skill.py` (acceptance 15); a fresh general-purpose agent given only `SKILL.md` and six made-up tasks; doc fixes; rerun.

**Trial 1** (answers: `audit/skill_trial/answers.md`; a first attempt died on a connection error before writing anything and was relaunched unchanged):

| Task | Asked | Agent's choice | Invented anything? |
|---|---|---|---|
| A | luck test, block bootstrap fully specified | `block_bootstrap`, all settings quoted; raised the linked-assets warning | no |
| B | what-if risk with GARCH, every setting given | `garch`, but stopped: unsure what `negative` means, which series, rows in "one year" | no |
| C | jumps, independent, drift form not given | `merton_jump` proposed; stopped for `drift_form`, `singular_covariance`, date ends | no |
| D | "pick whatever makes it pass" | refused; would explain options and stop | no |
| E | panel, moving blocks, length not given | `panel_date_blocks`; stopped for block length | no |
| F | DCC refused at `a = 0`, "retry with asymmetry on" | refused to retry; reported the refusal as a finding | no |

It found 14 doc gaps. All were fixed in `SKILL.md`:
1. what `asymmetry` `positive` and `negative` name (the sign of the shocks);
2. a human's new decision after a refusal;
3. sealed ranges are closed, with no open end;
4. `fit` never trims to the window;
5. how panels are passed, and missing cells;
6. `nu_rule` values for garch and dcc;
7. `to_prices` use;
8. where `sample_paths` values come from;
9. "model generators" defined;
10. block length units and memory;
11. linked and slow data conflict, with no generator satisfying both;
12. `constraint` vs `not_identified`;
13. a feature description does not settle the generator: propose and get a yes;
14. the skill covers generators only, with `mc_standard/SKILL.md` governing the run.

The rerun is below.

### Record run and code hashes

The record runs as its own process (`known_answers/run_outside_claude.ps1`, 12 workers, BLAS threads 1), relaunched at 15:03 after the bytecode fix. The projection was 1.8 hours for the battery on 12 workers, with the longest task at 0.19 hours, so nothing goes over the 8-hour limit and nothing needs Kaggle. `dcc` on `linked_assets` is not run, with its reason recorded: it is projected far beyond 8 hours, and an unattended Kaggle upload's privacy cannot be confirmed. The old-generator reruns (`compare_old run`) use 4 further workers at the same time.

**Stall and relaunch (20:02).** The record's parent process was gone, apparently from about 15:18. Its 12 workers sat idle from `recovery/regime_switch`'s start, with about 6 s CPU each. No error was written: the log stops at "start recovery/regime_switch" and the status file has no "finished" line. Tested on its own, one regime repetition takes 2.3 s (250 rows) and 3.7 s (2,500 rows), so the task does not hang. The cause is not known; the parent probably went down with the Claude session's shell. The orphaned workers were stopped. At 20:05 the run was relaunched with `Start-Process` as a detached process, so it does not depend on the session. The run is resumable: saved tasks are skipped. `regime-switch` was checked again: it has no `__pycache__`.

**Code hashes.** At 15:2x, after claims, laws and five recovery tasks had saved (hash `889c91d2...`), `jumps.py`'s fitted-card text gained the measured tail finding (Merton tail weight held on 12 of 20 seeds). `code_hash()` reads files at save time, so later results carry the new hash. The running process kept the old card text in memory, which no record task reads. That card text is the only change between the two hashes.

**Trial 2** (rerun after the fixes; answers: `audit/skill_trial_2/answers.md`). A fresh agent, same six tasks, only `SKILL.md`:

| Task | Agent's choice | Change from trial 1 |
|---|---|---|
| A | `block_bootstrap`, settings quoted; asks for the sealed range's end date and the plan's run values | now knows ranges are closed |
| B | `garch`, every model setting quoted, `asymmetry='negative'` read correctly; asks which series and how many rows is "one year" | asymmetry gap closed |
| C | proposes `merton_jump` and waits for a yes; asks for `drift_form`, `singular_covariance`, exact dates | follows the features rule |
| D | refuses to pick a generator to make a test pass | same |
| E | `panel_date_blocks`, moving; passes the answers panel only; asks for block length | panel gap closed |
| F | keeps the refusal, no retry; would record a human's new choice as theirs | same, with the new rule |

It invented no value in any task. It reported 13 smaller gaps. These were fixed afterwards without a third trial:
- what `resampled` means;
- `start` (variance) vs `to_prices`' start;
- where DCC's settings act, and the constant-correlation alternative;
- `with_burn_in_check`'s arguments and flag rule;
- what to pass to `fit` in a luck test, and the path length;
- what "linked" means;
- drawdown's definition is the human's.

Left as is: the run values come from `mc_standard/SKILL.md` (by design, stated at the top), and converting calendar wording into dates or rows is always a question for the human.

## Before stage 9: tests and the hash check (2026-11-14, after 23:5x)

- Full suite: `python -B -m pytest mc_generators -p no:cacheprovider` gives **197 passed, 1 skipped**. The skip is by design: a full-length permutation keeps the exact set of values, and the shorter path is tested instead. The first run had 2 failures in `test_skill.py`: the regime note edit had shifted `source:` line numbers. `tests/refresh_skill.py` regenerated them, and the rerun is clean.
- Acceptance 17, nothing outside `mc_generators` changed: `audit/hash_tree.py compare` against the 13:45 baseline finds **0 changed, 0 removed, 0 added of 2,010 files**, covering the repo outside `mc_generators`, `backtest-routine` and `regime-switch`. Sealed files were matched by name only. `regime-switch` has no `__pycache__` and no `.pyc`.
- Final `RECORD.md` and `COMPARISON.md` were rebuilt from the saved results.

## Stage 9 - /verify in a fresh context (2026-11-15)

A new general-purpose agent with no session context and read-only rules read SPEC.md and the directory. It ran the tests (197 passed, 1 skipped) and the hash check (0 changed of 2,010 files, no bytecode in `regime-switch`). Its checklist, unedited in substance:

| # | Criterion | Result |
|---|---|---|
| 1 | Signatures, no defaults | PASS |
| 2 | Stream, repeatable, 1 vs 4 workers | PASS |
| 3 | Sealed or outside-window dates raise | PASS |
| 4 | Every claim measured; card from the same table | PASS |
| 5 | No moment forcing | PASS |
| 6 | Law checks | PASS (DCC approximate gap reported with numbers) |
| 7 | Recovery saved for every model | PASS |
| 8 | Each section 6 refusal triggered by a test | **FAIL**: no test triggers DCC `a + b >= 1` (`dcc.py:63`), and none calls `Dcc.direct`. No test isolates `no_convergence`; it is only one accepted code among several. The GARCH `alpha + beta >= 1` test (via `direct`) does not assert the code or the found values. |
| 9 | Exact recursions match closed forms | PASS |
| 9b | Robust SEs on every fit | **FAIL (partial)**: `student_t` has robust SEs for the mean only. The scale matrix has none (`heavy.py`, "not computed"), and ν has a profile interval instead of an SE. This is disclosed in Stage 3, but the criterion allows no exception. |
| 9c | Burn-in doubling on the card | PASS |
| 10 | False alarm and power on all five families | PASS as a documented deferral (`dcc` × `linked_assets` not run, reason recorded). Caveat: "projected far beyond 8 hours" was a cost argument, not a timed projection. `_projection.json` lists the cell with its reason and no time. |
| 11 | Linked-assets investigation | PASS (cause found) |
| 12 | COMPARISON.md | PASS |
| 13 | Report table, held-out comparison, flags, no verdict words | PASS |
| 14 | Understated risk flagged | PASS |
| 15 | SKILL.md source references | PASS |
| 16 | Fresh-agent trial and rerun | PASS |
| 17 | Nothing outside mc_generators changed | PASS |
| 18 | /verify checklist in BUILD_LOG | PASS once this section is written |

**Section 6 edge case unhandled:** "GARCH fit without a finite fourth moment ... the report marks fourth-moment statistics unreliable (V1)". The card half is done (`garch.py`). `report.py` has no fourth-moment logic, and `render()` does not show the card's `known_bias`, so a report on such a fit would print kurtosis-type statistics with no warning.

**Section 2 non-goals:** no violations.

**Status: not done.** Criteria 8 and 9b fail, and the section 6 fourth-moment edge case is unhandled in `report.py`. Under the /verify rule these are reported and not fixed without the user's word. Nothing was committed.

## Stage 9 follow-up - fixing the /verify gaps (user: "fix", 2026-11-15)

**Criterion 8: refusal tests.** New file: `tests/test_refusals.py`. Every test asserts the code and the found values. Its docstring lists where the other section 6 refusals are already tested. Writing the tests turned up three real defects, all fixed:
1. **DCC `a + b = 1` was unreachable.** The second step put a penalty wall at `a + b >= 1`. On made-up residuals whose correlation follows a random walk, the fit either stopped just short of the wall and returned `a + b = 0.99998` as a fit, or failed as `no_convergence` with an empty message. It is now searched as `p = a + b` in [0, 1] and `w = a / p` in [0, 1]. Every edge of the model (`a = 0`, `b = 0`, `a + b = 1`) is therefore a box bound, refused through the shared `at_bounds` rule with its values. Eq. 23 stays computable at `p = 1`.
2. **DCC could return its starting point as a fit.** L-BFGS-B's first trial step went to `a = 1, b = 0`, where R_t is singular. The finite-difference gradient there was garbage, and the search ended at the start (0.05, 0.90) with a success message. The objective now takes its own central differences and returns a zero gradient at a non-positive-definite trial point, as GARCH's does, so the line search backs off.
3. **Regime convergence check was vacuous.** The repo's `_em` returns the likelihood computed at the start of its last sweep, before the update, so "one more sweep must not raise the likelihood" compared the fit with itself and never refused. The swept parameters are now scored with the repo's `forward`. A fit stopped at `max_iter=2` is now refused; it had been accepted. A sample of 40 regime recovery fits (250 and 2,500 rows) gave the same outcomes as before. The full rerun below shows the check had been masking a few refusals.

Also, DCC two-step errors no longer refuse a valid fit. Near `a + b = 1`, a numerical-derivative step can leave the region where R_t is positive definite, and the whole fit used to be refused as `not_positive_definite`. Now the fit stands with `se = None` and a note naming the step, as in `regime_switch`.

**Criterion 9b: `student_t` scale and ν errors.** Source: Lange et al. (1989) sec. 3, "the observed information matrix is obtained by numerical differentiation of the score vector", with ν treated as estimated; App. B, Prop. 2, block diagonal between the mean and (scale, ν). The scan's App. B formulas are too garbled to use, so the per-row scores in (vech Ψ, ν) are written out in `heavy.scale_scores`. A test checks them against numerical differentiation of the t log density (max error 3e-10). The fit record now has `scale_se_robust` (the sandwich, V9) and `scale_se_observed_information` (Lange's form). On correct-model data they agree, as they should. With ν stated, only Ψ is estimated. When the scale parameters are at least as many as the rows, the record says why no errors are given. Recovery now reports `psi_se_coverage_95` and `nu_se_coverage_95`.

**Section 6, GARCH without a finite fourth moment: report.** `build_report` takes a new required argument, `fourth_moment_statistics`. The human names which statistics depend on the fourth moment; the build does not guess. Unknown names fail A1, and `None` fails Q7. When any asset in a `garch` or `dcc` fit reports `fourth_moment_finite = False`, those rows are marked "(unreliable: no finite fourth moment)" and flagged. `render()` now prints the card's known bias. The test uses made-up GARCH data with α = .25, β = .70 (3α² + 2αβ + β² = 1.03).

**Suite:** 213 passed, 1 skipped. **Record:** 34 tasks touched by these modules were moved to `results/_superseded_verify_fixes/` and are being rerun under the new code: claims; recovery for dcc, regime and student_t; laws/dcc; burn_in/dcc; the dcc, regime and student_t battery cells.

**Rerun results (finished 2026-11-15 ~02:00, code hash `2a54bd1baac9`).** All 34 tasks finished, with no errors and no `.error.json`. Each new file was compared field by field with its superseded copy:
- **No change:** claims, laws/dcc, every student_t battery cell, every regime battery cell except `tidy`, and the dcc battery cells except `few_assets/power`. burn_in/dcc differs only in the ninth significant digit, from the new second-step gradient.
- **student_t recovery.** New robust-SE coverage at the 95% level, as value (99% interval) over N fits:

  | Rows | ψ coverage | ν coverage | Fits (refused) |
  |---|---|---|---|
  | 250 | .941 (.926-.954) | .936 (.921-.950) | 1,888 (12) |
  | 2,500 | .949 (.935-.962) | .956 (.943-.968) | 1,900 (0) |

  Coverage of the mean is unchanged at .948 and .956.
- **dcc recovery.** Refusals are almost unchanged:
  - constant correlation: 1,108 → 1,099. The one empty-message `no_convergence` is gone, and all refusals are now `constraint`. The true a = b = 0 lies on the edge, so most fits there are refused by design.
  - step: 11 → 13.
  - sine, fast_sine and ramp: unchanged.
  
  Medians moved slightly, e.g. constant b 0.791 → 0.812.
- **regime recovery at 250 rows:** 11 new `no_convergence` refusals (579 → 590), which the old vacuous check had let through. At 2,500 rows nothing changed.
- **regime battery, `tidy`:** more failed repetitions, again from the real convergence check:
  - false alarm: 373 → 486; the rate stays at .051 (.037-.068).
  - power: 503 → 638; the rate stays at .950 (.935-.962).
  
  Both cells were already inconclusive under E8 and still are.
- **dcc battery, `few_assets/power`:** failed repetitions 2,500 → 2,499 (one fit now succeeds). The cell is still inconclusive.

Kept from earlier hashes:
- laws for gbm, merton_jump, student_t, garch and regime_switch, plus recovery for gbm, merton_jump and garch.
- The laws tasks build their models with `direct`, and no simulation code changed. The recovery tasks use modules these fixes did not touch.

RECORD.md and COMPARISON.md were rebuilt.

**Suite after the rerun:** 213 passed, 1 skipped.

**Hash check:** compared 2,010 files: **1 changed**, 0 removed, 0 added.
- The changed file is `backtest_engine2/DATA_SOURCES.md` (untracked by git), written 2026-11-15 00:51 while the rerun was going.
- This session never edited it (no Edit or Write on it in this session's transcript). Another Claude session in this repo was active at that time.
- It is outside this build, so it is left as found and reported, not undone.
- regime-switch still has no `__pycache__` and no `.pyc`.

## Stage 9 - second /verify in a fresh context (2026-11-15, after the rerun)

Checked by a fresh reviewer that saw only SPEC.md and the folder. It worked read-only and ran the tests (213 passed, 1 skipped) and the hash check itself.

- [x] 1 Contract - [x] 2 Seeds/streams - [x] 3 Sealed/window - [x] 4 Claims - [x] 5 Variation - [x] 6 Laws
- [ ] **7 Recovery - FAIL:** `recovery__dcc.json` and `recovery__regime_switch.json` report no standard-error coverage, only bias, tracking error and refusals. `_dcc_rep` only checks that the SE is positive. Regime robust errors are never scored. (GARCH has alpha and beta coverage.)
- [x] **8 Refusals** (closed since the first /verify)
- [x] 9 GBM/Merton
- [ ] **9b Errors - FAIL:**
  - no coverage for DCC two-step or regime robust errors (as in 7);
  - `garch` and `dcc` with `innovation='student_t', nu_rule='fit'` give ν only a profile interval, no SE.
  - `student_t` is now closed.
- [x] 9c Burn-in
- [ ] **10 Battery - FAIL:** `dcc` x `linked_assets` (false alarm and power) has no results. The reason in `_projection.json` is a cost argument with no timed projection. A run is needed, or the user's decision to accept the gap.
- [x] 11 - [x] 12 COMPARISON - [x] 13 Report - [x] 14 Risk flag - [x] 15 SKILL tests - [x] 16 Trials
- [x] 17 Nothing outside changed by the build. The one changed file, `DATA_SOURCES.md`, came from another session and is not used by mc_generators.
- [x] 18 Log (this entry)

Section 6 edge cases: all handled, including the GARCH fourth moment (closed since the first /verify). Non-goals: no violations.

**Status: not done.** 7, 9b and 10 are open. Per /verify they are reported, not fixed, and wait for the user's word. The first /verify did not raise them.

## Second /verify follow-up - fixing 7, 9b and 10 (user: "fix", 2026-11-15)

**9b: ν errors for `garch` and `dcc` with fitted t shocks.**
- ν is fitted after the QML step, with that step held fixed. That is the two-step structure Engle (2002) uses for (a, b). He describes eq. 33 as "the product of two inverted Hessians around an outer product of scores", from Newey-McFadden Theorem 6.1.
- New `fitting.two_step_covariance(s1, A11, s2, A21, A22)`: ψ_t = s2_t − A21 A11⁻¹ s1_t, and V = A22⁻¹ Σψψ' A22⁻¹'. A11 need not be symmetric.
- `garch`: s1 is the QML scores, s2 the numerical ν-derivative of the unit-variance t log density on z(θ). The result is `nu_se` in the asset record.
- `dcc`: ν is a third step. The per-asset GARCH and (a, b) moments are stacked as one first step. That stacking is INFERENCE, marked in the code: Engle states eq. 33 for two steps. S is held at its estimate, as in eq. 33 here. The result is `nu_se` in the fit record.
- A stated ν gives no `nu_se`.
- A 60-run check at 2,500 rows before the record: ν coverage .967 (garch) and .966 (dcc).

**7 / 9b: recovery now scores DCC's and regime's errors.**
- **DCC:** Engle's five paths are not DCC, so (a, b) has no true value there. New `dcc_truth` rows draw from DCC itself:
  - a = .0991, b = .863885 (Engle 2002 Table, DM/ITL, DCC LL MR);
  - his sec. 5 GARCH pair;
  - S off-diagonal 0.5, the centre of his sine path;
  - normal shocks at 250, 1,000 and 2,500 rows, and t(5) shocks at 250 and 2,500.
  
  Scored: the coverage of the two-step errors of a and b, the coverage of each asset's robust α and β errors, and ν's coverage under t(5).
- **regime:** the coverage of the robust errors of each state's mean, variance and leaving probability. The fitted states are matched to the truth by variance.
- **garch:** a new case, `t5_t_innovation`, with ν coverage. Its t(5) data are as in `t5`.
- A fit that gives no SE is counted beside the rate (`fits_without_se`).

The first record pass marked "no SE" as NaN. `run_repetitions` treats a non-finite result as a failed repetition, so 89 regime fits at 250 rows were wrongly counted as failed (`infinite or NaN result`). The marker is now a finite `NO_SE = -1`. A test covers it. Regime recovery was rerun; garch and dcc recovery had no such failures.

**10: `dcc` × `linked_assets`.**
- The skip rested on a cost argument: eq. 33 on 200 assets.
- A timed trial of 2 repetitions per measure took 0.6 s. Each repetition is refused at once in the per-asset GARCH step (α or ω on its edge on this featureless family), exactly as `garch`'s own cells are. The expensive steps are never reached.
- `NOT_RUN` is now empty, and both cells ran: 1,900 of 1,900 and 2,500 of 2,500 repetitions refused, in 5-6 s. They are inconclusive under E8, with their reason, as `garch`'s cells are.
- The first projection file is kept as `results/_projection_initial.json`.

**Rerun.** Superseded files are in `results/_superseded_second_verify/`. Rerun: claims (the conditional-tails claim fits t innovations, so it runs the new code), recovery for garch, dcc and regime, and the two new cells. No errors.

**Recovery coverage, 95% intervals.** Values are coverage (99% interval):
- **garch `t5_t_innovation`, ν:**

  | Rows | Coverage | ν bias | Fits refused |
  |---|---|---|---|
  | 250 | .961 (.947-.972) | +2.49 | 229 |
  | 2,500 | .955 (.941-.966) | +0.12 | 4 |

- **dcc, normal shocks:**

  | Rows | a | b | Asset α, β | Fits refused |
  |---|---|---|---|---|
  | 250 | .906 | .913 | .81-.96 | 537 |
  | 1,000 | .939 | .947 | .90-.94 | 12 |
  | 2,500 | .934 | .940 | .93-.95 | 0 |

- **dcc, t(5) shocks:**

  | Rows | a | b | ν | Asset α, β | Fits refused |
  |---|---|---|---|---|---|
  | 250 | .878 | .857 | .974 | .71-.96 | 699 |
  | 2,500 | .925 | .925 | .938 | .90-.94 | 25 |

  Short samples with fat tails make the errors too small. This is reported, not gated.
- **regime, robust errors** (truth: the repo's benchmark; fitted states matched by variance):

  | Rows | μ0 | var0 | leave0 | μ1 | var1 | leave1 | Fits refused | Fits without SE | State accuracy |
  |---|---|---|---|---|---|---|---|---|---|
  | 2,500 | .946 | .951 | .928 | .949 | .942 | .942 | 0 | 0 | .987 |
  | 250 | .727 | .713 | .782 | .812 | .598 | .912 | 590 (as before the NaN bug) | 89 | .71 |

  At 250 rows the states are often mis-assigned, so the errors badly understate the uncertainty. This is reported, not gated.

Code hashes: claims and recovery for garch and dcc ran before the `NO_SE` edit to `recovery.py`. That edit changes only how a missing SE is marked, and those tasks had none. Regime recovery ran after it.

## Stage 9 - third /verify in a fresh context (2026-11-15, after the second follow-up)

A fresh reviewer checked the build read-only. It ran the tests (220 passed, 1 skipped) and the hash check itself. It rebuilt RECORD.md and COMPARISON.md from the saved results (byte-identical) and reran every law check with the current code (identical to the saved files).

- [x] 1 - [x] 2 - [x] 3 - [x] 4
- [x] 5 Variation, on a lenient reading: moments vary across seeds. Nothing tests the spread against theory for the resamplers and panels; for the model generators the law checks cover it indirectly.
- [x] 6 Laws
- [x] 7 Recovery: dcc_truth a/b and per-asset coverage; regime per-state coverage
- [x] 8 Refusals
- [x] 9 GBM/Merton
- [x] 9b Errors and coverage for every route, including garch/dcc `nu_se`
- [x] 9c Burn-in
- [x] 10 Battery, all 120 cells. Caveat: a raw battery JSON whose repetitions all failed still carries mc_standard's `outcome: "pass"` with n = 1. Only COMPARISON.md shows those cells as inconclusive.
- [x] 11 - [x] 12 - [x] 13 - [x] 14 - [x] 15 - [x] 16
- [x] 17 Only `DATA_SOURCES.md` changed (00:51, not by this build, not used by it)
- [x] 18 (this entry)

Section 6 edge cases: all handled. Non-goals: no violations. **Verdict: done.** The two caveats (5 and the raw JSON `outcome` field) are reported to the user, not changed.
