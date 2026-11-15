# Generators for simulated markets - SPEC (DRAFT)

Drafted 2026-11-13 from the sources in `GENERATOR_BRIEF.md` (this folder) and the audit of the old builds. Updated 2026-11-14 after reading the primary papers the user supplied: Bollerslev 1986, Bollerslev-Wooldridge 1992, Engle 2002, GJR 1993, Lange et al. 1989, Press 1967, Merton 1976 and 1980, and Quant GANs. Every Tier 1 generator now has a primary source for both simulating and fitting. Regime-switching (Hamilton 1989, Rydén et al. 1998, Nystrup et al. 2018) and ranking-panel sources (Menzel 2017, MacKinnon-Nielsen-Webb 2017) were added the same day. **Status: section 9 answered by the user on 2026-11-14. Ready for the build session (section 10).**

This folder will be the project root for the build. `/verify` should run with `backtest_engine2/mc_generators` as its working directory.

Rule IDs such as "V1" refer to `GENERATOR_BRIEF.md`; IDs such as "C4" or "B4" refer to `mc_standard/BUILD_BRIEF.md`. Lines marked INFERENCE are reasoning, not sourced fact.

## 1. Goal

`mc_standard` sets the rules and measures tools, but holds no generators on purpose. The old engine has 11, and the audit found several unusable or untested in the cases that matter most: slow signals, linked assets, and a validator that rejects the right model. This build delivers:

1. **`mc_generators`:** a small library of generators. Each:
   - fits to the user's data, or is specified directly;
   - draws only from the stream it is handed;
   - fills in its own `GeneratorCard`;
   - refuses fits it cannot honour.
2. **A known-answer record for each generator:** evidence that it does what its card says, at `mc_standard` precision, before anything relies on it.
3. **A realism and usefulness report:** for any generator fitted to the user's data, how it compares with that data. It never passes or fails on universal thresholds.
4. **A comparison with the old generators** on the same known-answer families, so the user can decide what to retire.
5. **`SKILL.md` additions:** how an agent picks and states a generator. A fresh-agent trial checks them.

The engine stays strategy-agnostic. No strategy appears in defaults, thresholds or logic. Strategies may appear only as test fixtures.

## 2. Non-goals

- **Editing old code:** nothing in `backtest/`, `signal_eval/`, `examples/`, `backtest-routine/` or `mc_standard/` changes. `mc_standard` is used, not edited. If it needs a change, stop and ask.
- **Wiring into the routine or the engine.** That is a separate decision after the user has read the comparison.
- **Pricing models:** interest-rate models (G 3.3, 3.6, 3.7), option pricing and risk-neutral calibration. The card already allows `risk_neutral`, so these can come later without a redesign.
- **Building new neural generators** (GANs, diffusion, transformers). The one exception is a wrapper around the user's own QuantGAN repo (5.1b), which is judged like every other generator (E2, E2b). The repo itself is not edited.
- **Treating any generator's output as a forecast or as evidence of an edge** (L6).
- **Real market data in tests.** Tests use made-up data only. A realism report on the user's own data is run only when the user asks, and only on dates they name.

## 3. Files and interfaces

New folder `backtest_engine2/mc_generators/`:

| Path | Purpose |
|---|---|
| `GENERATOR_BRIEF.md` | Source extraction (done) |
| `SPEC.md` | This file |
| `BUILD_LOG.md` | Steps, assumptions, deviations |
| `__init__.py`, `base.py` | The generator contract (below) |
| One module per family: `resample.py`, `gaussian.py`, `heavy.py`, `garch.py`, `dcc.py`, `jumps.py`, `regime.py`, `panels.py`, `quantgan.py` (wrapper only, later) | The generators in section 5 |
| `fitting.py` | Shared fitting: likelihoods, constraints, covariance routes |
| `known_answers/` | Known-answer tests per generator, using `mc_standard`'s gate |
| `report.py` | Realism and usefulness report |
| `compare_old.py` | Old generators against new ones on the known-answer families (runs old code read-only, through temporary copies where it could write) |
| `tests/` | Unit tests |
| `SKILL.md` | Agent guide, in the format of `mc_standard/SKILL.md` |
| `COMPARISON.md` | The comparison results |

**The contract.** Every generator is two objects:

```python
spec = SomeGenerator(**settings)                 # every setting stated; no defaults for judgement values
fitted = spec.fit(returns, dates=..., learning_window=..., sealed_dates=...)   # or spec.direct(**parameters)
paths = fitted.sample(rng, n_steps=...)          # log returns, shape (n_steps, n_assets); only rng is used
fitted.card                                      # a filled mc_standard.GeneratorCard
fitted.fit_record                                # parameters, standard errors where available, constraint checks, method
```

- **Fitting:**
  - `fit` refuses any date in `sealed_dates`, and any date outside `learning_window` (rule Q6, raised through `mc_standard`).
  - It never seeds, and its result depends only on its inputs.
  - Every judgement value is an explicit argument with no default (`mc_standard` rule A1), for example the innovation law, the block length, or asymmetry on or off.
- **Sampling:**
  - `sample` must pass `mc_standard.check_routine_keeps_stream` (C4).
  - It gives the same output for the same stream at any worker count.
  - Its output is log returns. Prices, if needed, are `exp(cumsum)` from a stated start, as a separate helper.
- **The card** is generated, never hand-written:
  - `measure` is `real_world`.
  - `time_step` comes from the data.
  - `discretization` reads "exact on the grid" or names the scheme and step.
  - `keeps` and `breaks` come from a fixed table for the generator, checked by tests (acceptance 4).
  - `learning_window` comes from the fit.
  - `known_bias` comes from the generator's evidence, such as "normal innovations understate tails" (V3).
- **Several assets:** the multi-asset generators take `(n_dates, n_assets)`. One-asset input either works or raises a clear error. It must never crash inside a fit (E5: the old multivariate generators crashed).
- **Plugs into the existing tools:** `panel_from_returns` from the old engine, and the `PathGenerator` interface as a reuse candidate (E5). The build reads them and wraps them only through new code.

## 4. Key decisions

| Topic | Decision | Reason |
|---|---|---|
| What the library holds | Tier 1 below now; Tier 2 needs the user's approval | Tier 1 is what the sources read support; Tier 2 rests on unread sources |
| Innovation law for GARCH-type and DCC | Explicit argument: `normal`, `student_t` (with the degrees of freedom fitted and reported) or `resampled` (the fitted standardized residuals, as in V5). No default | V3 shows the normal understates tails; Brock resamples residuals; choosing is a judgement |
| A fit that breaks a model's constraint | Refuse with a structured error, such as alpha + beta >= 1, a non-positive omega, or a covariance that is not positive definite (and only that route is allowed). Never clamp, never jitter | V1, V2, P6; `mc_standard` "never retry weaker" |
| Singular or near-singular covariance | A stated route: eigen factorization of the positive part, with the rank reported on the card. Cholesky only when positive definite | P6 |
| GARCH start-up | Explicit argument: start at the unconditional variance, or at the last fitted conditional variance, plus a stated burn-in that is discarded. No default. The card reports `(alpha + beta)^burn_in`, the share of the start value left. The known-answer suite reruns with the burn-in doubled, and flags a change in the path statistic beyond Monte Carlo error | No source gives a length. The start effect decays as `(alpha + beta)^k` (V8, Bollerslev App. A.2). B-W discarded 100 (V8), which leaves about 13% at a persistence of 0.98 |
| Standard errors of fits | Robust (sandwich) form for every likelihood fit. For DCC, the two-step correction (Engle 2002, eq. 33). Never the plain Hessian or outer-product form alone | V9: non-robust errors gave 21.1% false rejections against 5%; M1 two-step note |
| GJR asymmetry | Off, or on with the sign convention stated: the indicator on positive shocks as published (GJR eq. 9), or on negative shocks. No default. Refuse a fit whose variance can go negative for some shock size | V4 |
| GARCH fourth moment | Not refused, but the card states whether `3 alpha^2 + 2 alpha beta + beta^2 < 1`. If not, the report marks every fourth-moment statistic as unreliable for this generator | V1 (Bollerslev Theorem 2) |
| Student t degrees of freedom | Explicit: `fit` (maximum likelihood, with the profile likelihood over `nu` saved in `fit_record`) or `fixed` at a value the human gives. No default; `nu = 4` is not a default. Refuse `nu <= 2` | M4 |
| Jump fitting | Cumulant matching as in Press (four cumulants per asset). A negative variance estimate is refused, never zeroed. Maximum likelihood is not offered, because no source read gives a usable form | P12 |
| Jumps across several assets | Explicit argument: `independent` (Merton's hypothesis) or `common` (Press III market-wide jumps plus per-asset ones). No default | P8 Merton note, P12 |
| Jump drift | Stated as Merton's expected return `alpha` (compensated, eq. 2) or as log drift. The card says which | P8 |
| GBM drift | The card reports the drift's standard error, `sigma / sqrt(years)`. The report warns when a result depends on the drift | P11 (Merton 1980) |
| Parameter uncertainty | Explicit argument: `fixed` (one fit, as in Brock V6) or `refit_per_path` (fit to a parametric bootstrap of the data, then simulate). The card states which | INFERENCE from L7; no source read settles it. User question 3 |
| Drift | Stated as log drift per step. The card says so | P4 |
| Exactness | Use the exact recursion wherever the model has one (P1, P5, P8). Where it doesn't, name the scheme, and the known-answer suite measures step error on the strategy statistic by halving the step | P2, P10 |
| Moment forcing | Not allowed (B4, O6). No generator rescales its output to hit targets | Rule in force |
| Realism limits | Never built in. The report shows the user's data, its stretch-to-stretch wobble and the generator's values side by side; limits come from the user's plan | E1, `mc_standard` I1 and I5 |
| Old generators | Not edited. Measured side by side only | Non-goal |

## 5. What to build

### 5.1 Tier 1 generators

Each row lists what the generator keeps and breaks, which then go on its card and are tested in acceptance 4.

| Name | Model | Keeps | Breaks | Source |
|---|---|---|---|---|
| `iid_resample` | Draw dates' return vectors with replacement (whole cross-section per date) | Each date's cross-section, the marginal distribution, drift and volatility | All time order: clustering, autocorrelation, slow signals | V6(1), R1, H1 |
| `permutation` | Shuffle dates without replacement | Each date's cross-section and the exact set of values | Time order | R1; reuse candidate E5 |
| `block_bootstrap` | Stationary, circular or moving blocks of whole dates. Length is explicit, informed by `mc_standard.blocks`, with half and double reported | Dependence within blocks, cross-section | Dependence across block joins | G1-G8 |
| `gbm` | Exact multi-asset GBM with the sample mean and covariance of log returns (P5, P11), and the singular route (P6) | Mean, variance, correlation | Fat tails, clustering, asymmetry; the drift is barely pinned down (P11) | Simulating: P3-P6 (Glasserman). Fitting: P11 (Merton 1980; Press III.7) |
| `student_t` | Multivariate t increments, with the scale set so the covariance is the fitted one (`nu > 2` required). Degrees of freedom fitted or fixed (section 4) | Mean, covariance, heavy tails, tail dependence | Clustering; one tail index for all assets; asymmetry | Simulating: M2 (Glasserman 9.3.1). Fitting: M4 (Lange et al. 1989) |
| `garch` | Per asset: GARCH(1,1), optional GJR asymmetry, optional AR(1) mean. Fitted by quasi-maximum likelihood with robust errors; constraint checks per V1. Innovation law explicit | Volatility clustering, conditional tails (with the t or resampled law), asymmetry if on | Cross-asset links (one asset at a time); slightly less persistence than the data (V9 bias) | Simulating and fitting: V1, V8, V9 (Bollerslev 1986; B-W 1992); asymmetry V4 (GJR 1993); resampled law V5 (Brock) |
| `dcc` | Per-asset GARCH from `garch`, then DCC(1,1) correlation, fitted in two stages | Clustering per asset, time-varying correlation | Anything outside the model; heavy-tail dependence beyond the innovation law; structural breaks in correlation (Engle 2002, 7.3) | M1 (Engle 2002; Engle-Sheppard 2001) |
| `merton_jump` | Exact at fixed dates (Merton eq. 3): Poisson count of jumps per step, lognormal jump sizes, drift form stated. Jumps across assets independent or common (section 4). Fitted by cumulant matching | Jumps, heavy tails, skew | Clustering; the jump rate is poorly pinned down (P12) | Simulating: P8 (Merton 1976; Glasserman 3.5.1). Fitting: P12 (Press 1967) |

### 5.1a Regime switching (decided 2026-11-14, from the user's repo)

| Name | Model | Keeps | Breaks | Source |
|---|---|---|---|---|
| `regime_switch` | K-state Markov-switching returns with Gaussian or t states, simulated as in `regime-switch/regime_switch/sim.py`, fitted by Baum-Welch as in `hmm.py`. The number of states, the state law, the number of starts and the tolerance are explicit arguments | Regime persistence, a mixture of calm and wild periods, fat tails from mixing | Clustering inside a regime; the slow decay of the autocorrelation of absolute returns (S6); sojourns are memoryless (S5) | S1-S7: Hamilton 1989, Rydén et al. 1998, Nystrup et al. 2018, and the repo's tested code |

- **Repo rule:** the repo is read and imported read-only, or its tested functions are ported into new code that cites them. Nothing in `regime-switch` is edited.
- **Seeds:** any seed the repo needs is drawn from the generator's own `mc_standard` stream (S2).
- **Labels:** a fit that collapses to a short-lived "spike" state is reported on the card, never silently relabelled (S2, N3).
- **Recovery:** use the repo's ground-truth simulators with known states. Report state-recovery accuracy and how far the staying probabilities and per-state moments are off.
- **Start:** the stationary state distribution (Hamilton). Any other start is a stated argument.
- **Number of states:** explicit. Any comparison runs from fewer to more states and is recorded (S6).
- **Outlier states:** reported on the card (S6).
- **Known answer:** a check that the generated autocorrelation of |r| decays exponentially, at the rate set by the transition matrix. This confirms the "breaks" claim (S6).
- **Not in Tier 1:** adaptive, time-varying estimation as in Nystrup (S7).

### 5.1c Ranking panels (decided 2026-11-14)

These generators make stock-by-date panels for `signal_eval`-style checks. No model-based fake answers are made (K6).

| Name | What it does | Keeps | Breaks | Source |
|---|---|---|---|---|
| `panel_date_blocks` | Resample whole dates in blocks, with all stocks of a date kept together | Same-date links between stocks; time structure inside a block | Links across block joins | K1, G1-G8 |
| `panel_stock_resample` | Resample whole stocks with replacement | Each stock's own history | Stocks' shared exposure to dates; may give bands that are too narrow | K2, H1-H3 |
| `panel_two_way` | Menzel's additive-effects resample (stock effects, date effects, remainders) | Both directions of clustering, under Menzel's assumptions | Time order (dates treated as exchangeable, K4) | K3-K4 |

- **Reuse candidates:** `signal_eval`'s `block_resampled`, `window_replay` and `panel_from` are read and wrapped, never edited.
- **Not built:** the stock-relabel null (K7, no source).
- **Card notes:** `panel_two_way`'s card says it ignores time order. The known-answer suite runs it on panels with planted overlap to measure what that costs.
- **Known answers:** the `signal_eval` makers' fake panels, which have known planted edges, and `mc_standard`'s families where they fit.

### 5.1b QuantGAN wrapper (the user's repo)

**Status 2026-11-14:** `C:\Users\User\quant_gans2` holds specs only (`specs/00-08`, `VERIFICATION_TARGETS.md`), a copy of the paper and no code. It is a one-notebook replication of the paper on S&P 500 2009-2018. Its specs conflict with this build's rules in three ways:
- It pulls real data with `yfinance`.
- 14 settings are marked "paper-silent, pick sensible default".
- It seeds globally with 42 (`torch.manual_seed`, `np.random.seed`).

So 5.1b waits until that repo is built. When it is, the build reads the repo and wraps it behind the same contract (`fit`, `sample`, `card`, `fit_record`) in new code. The repo is never edited.
- **Source:** Wiese et al. (2020), E2b, and whatever the repo's own README cites. If the repo departs from the paper, the build writes down how, from the code, before wrapping.
- **Keeps and breaks:** none are claimed in advance. The card lists only what the known-answer suite measures.
- **Card notes:**
  - Tails come from the Lambert W step (E2b).
  - Rolling-window training under-samples the ends of the history.
- **Seeds:** training randomness is a stated argument, taken from its own `mc_standard` stream. If the repo seeds itself, the wrapper must control that seed or refuse.
- **Fit inputs:** training uses only the learning window, never sealed dates. Lambert W settings come from the learning window only.
- **Same battery as everyone else:** 5.3 items 3-4, plus the usefulness report on stretches it did not learn from (E2).

### 5.2 Tier 2 (reference only, user's call)

Not built unless the user approves after reading the comparison:
- **Heston:** no exact price sampling was read (P7).
- **Lévy pure-jump:** variance gamma, NIG (P9).
- **Regime switching:** Hamilton, not read.
- **Filtered historical simulation:** not obtained. Note that `garch` with the `resampled` law is Brock's estimation-based bootstrap (V5), which is close to it.
- **IAAFT surrogates:** a null for nonlinear structure, not a market model (R2-R4).
- **t-copula with different tails per asset** (M2).
- **Multifractal models** (E4).

### 5.3 Known-answer record (each Tier 1 generator)

Use `mc_standard`'s gate, error functions, streams and known-answer families (`tidy`, `fat_tails`, `slow_signals`, `few_assets`, `linked_assets`). Every number carries its Monte Carlo error. Precision targets are those of `mc_standard` (1,900 runs for false alarms and coverage, 2,500 for power, unless the user sets others).

1. **Law check.** Where the model's distribution at grid dates is known, check the simulated values against it. Examples:
   - GBM: log-return mean `(mu - sigma^2/2) dt`, variance `sigma^2 dt` and normality (P4).
   - Merton: the jump count per step is Poisson.
   - t: the tail index.
   - GARCH: the unconditional variance `omega / (1 - alpha - beta)` (V1).
   - DCC: correlation stays positive definite and its unconditional value matches `Qbar` after rescaling.
   - GARCH fourth moment: where Bollerslev's condition holds, the kurtosis matches the closed form (V1).

   Test with an exact interval at the gate. A rate is reported with `rate_interval`, a mean with its standard error.
2. **Recovery.** Simulate data from known parameters at realistic lengths (at least 250 and 2,500 dates), fit, and report the bias and the coverage of the reported standard errors.
   - GARCH must include a near-integrated case (alpha + beta = 0.98-0.99, from V2), and report how often the fit breaks the constraint. It reports the persistence bias seen by Bollerslev-Wooldridge (V9), and the coverage of the robust errors under normal and t errors.
   - GBM reports the coverage of the drift's standard error (P11).
   - `student_t` reports how often the fit lands at `nu <= 2`, and whether more than one likelihood maximum appears (M4).
   - `merton_jump` reports the spread of the fitted jump rate and how often a variance estimate comes out negative (P12), at Press's lengths (300-420 monthly steps) and at daily lengths.
   - `dcc` runs Engle's design (M1): his two GARCH series and five correlation paths, 1,000 steps, scored by the mean absolute error of the correlation, at `mc_standard` precision rather than his 200 repetitions.
   - Recovery is reported, not gated, unless the user sets targets (question 6).
3. **Keeps and breaks.** On input that has the feature, measure the statistic in the generated output. Examples:
   - `iid_resample` on clustered input shows near-zero ACF of |r|.
   - `block_bootstrap` keeps it at lags below the block length.
   - `garch` reproduces it.

   Each card claim must have a test. A claim without one fails acceptance 4.
4. **As a luck test's null.** Run the same battery the audit ran (false alarms with no edge, power with a planted edge, by family) so new and old can be compared row by row.
5. **Burn-in check (`garch`, `dcc`).** Rerun with the burn-in doubled, and report the change in the path statistic with its Monte Carlo error. A change beyond the error means the stated burn-in was too short, and the run is flagged (V8).
6. **Step error.** Only for any generator that is not exact. Halve the step and report the change in a path statistic (maximum drawdown) with its Monte Carlo error (P10).
7. **Linked assets.** Before any generator is called fit for linked assets, find out why the old ones failed there (M3) on the known-answer data. Write the cause, or "not found", in `BUILD_LOG.md`.

### 5.4 Realism and usefulness report

`report.py` takes:
- a fitted generator;
- the real data the user names;
- the statistics (`mc_standard.realism`);
- optionally a strategy statistic function and real stretches the generator did not learn from.

It writes, side by side:
- the real value and its stretch-to-stretch wobble (`stretch_wobble`);
- the generated values, with the generated spread;
- the strategy statistic's distribution under the generator, against the real held-out stretches.

It also flags any statistic where the real value sits outside the generated range, in either direction. The flag says so plainly when the generator makes risk look smaller than the real record (E2, INFERENCE). It never prints pass or fail; limits come from the user's plan (E1).

### 5.5 Comparison with the old generators

`compare_old.py` runs the old generators through the audit's existing adapters and the new ones through the same battery. It writes `COMPARISON.md`: per family and measure, old against new, with intervals.
- Old code is imported read-only.
- Any old run that could write a shared file uses a temporary copy (`mc_standard` acceptance 27).
- This runs the luck-test battery only. It does not rerun the whole audit.

### 5.6 `SKILL.md` and the agent trial

`SKILL.md` covers:
- which generator answers which question, in plain words;
- every argument, and who supplies it (human or spec, never invented);
- what each card's "breaks" means for reading a result;
- the refusal errors and what to do next;
- that a generator's choice comes from the human or the spec, not the agent.

A fresh agent given only `SKILL.md` and made-up tasks must pick a defensible generator for each task, or stop and ask when the task doesn't settle it. It must never pick one to make a result pass.

## 6. Edge cases

| Case | Required behaviour |
|---|---|
| Fit breaks a model constraint (alpha + beta >= 1, omega <= 0, alpha or beta < 0, nu <= 2, a matrix that is not PD, DCC a + b >= 1) | Structured refusal with the values found. No clamping. No retry with other settings |
| GJR fit whose variance can go negative for a large shock | Refuse, naming the coefficients (V4) |
| Jump fit with a negative variance estimate, or no valid root | Refuse; never zero it (P12) |
| GARCH fit without a finite fourth moment | Allowed; the card says so, and the report marks fourth-moment statistics unreliable (V1) |
| Fewer dates than assets | Covariance is singular: eigen route, rank on card (P6); DCC refuses with a clear message if it cannot fit |
| One asset given to a multi-asset generator | Works as one asset, or a clear refusal. Never a crash deep in a fit |
| Missing values (NaN) in the input | Refuse, naming the dates and assets. Filling them in is the user's decision |
| Dates outside `learning_window`, or sealed | Refuse (Q6, B3) |
| Fit does not converge | Refuse, with the optimizer's message and iterations. Never return the last iterate as a fit |
| Path length longer than the fitted history | Allowed for model-based generators. For resampling generators, the card says the paths reuse history |
| Block length at least the data length | Refuse (`mc_standard` G5) |
| Time step not uniform (gaps, holidays) | Treat returns as per row and say so on the card. Calendar effects are out of scope |
| Workers > 1 | Identical output to one worker (C rules) |

## 7. Acceptance criteria

**A. Contract**

1. Every Tier 1 generator implements `fit` or `direct`, `sample`, `card` and `fit_record`, with no defaults for judgement values. A test lists the signatures.
2. `sample` passes `check_routine_keeps_stream`, gives identical output for the same stream, and gives identical runs at 1 and 4 workers.
3. Fitting with any sealed date, or any date outside the learning window, raises the `mc_standard` failure. Tested with made-up dates.
4. Every claim in each card's `keeps` and `breaks` has a test that measures it (5.3 item 3), and the card text is generated from the same table the tests read.
5. No generator rescales output to hit target moments. A test shows output moments vary across seeds as theory says.

**B. Correctness**

6. Each law check in 5.3 item 1 passes the gate at full precision, or is reported as a failure with its numbers. No tolerance is loosened to pass.
7. Recovery results (5.3 item 2) are saved for every Tier 1 model, including near-integrated GARCH, with bias, coverage and the share of constraint refusals.
8. Each refusal in section 6 is triggered by a test and raises a structured error naming what was found.
9. The exact recursions match their closed forms. GBM's mean and median growth are tested (P4). The jump-diffusion's count per step is Poisson, and its drift form matches Merton's eq. 3.
9b. Every fit reports robust standard errors (DCC: two-step corrected), and recovery reports their coverage (V9, M1).
9c. The burn-in doubling check (5.3 item 5) runs for `garch` and `dcc`, and its result is on the card.

**C. As nulls**

10. Each Tier 1 generator has false-alarm and power results on all five families at the audit's precision. A result is inconclusive only with a reason, never shown as a pass.
11. The linked-assets investigation (5.3 item 7) is in `BUILD_LOG.md`, with the cause or "not found" and what was tried.
12. `COMPARISON.md` sets old against new on every family and measure, with intervals and the code hash.

**D. Report**

13. `report.py` on made-up data writes the real-against-generated table with wobble, the strategy-statistic comparison against held-out stretches, and the flags. It contains no pass or fail wording. Tested.
14. A generator that understates risk on made-up data (normal innovations on a t-made series) is flagged by the report. Tested.

**E. Hand-off and process**

15. `SKILL.md`'s `source:` references point to existing lines (as in `mc_standard`'s refresh test).
16. A fresh agent with only `SKILL.md` picks a defensible generator for each of the made-up tasks, states every argument from the task or stops and asks, and invents nothing. The summary is in `BUILD_LOG.md`, with doc gaps fixed and the trial rerun after the fixes.
17. Nothing outside `mc_generators/` changes. The hash check is as in `mc_standard`, with sealed files matched by name and never opened.
18. `/verify` has run in a fresh context, and its checklist is in `BUILD_LOG.md`.

## 8. Build order and unattended rules

1. `base.py` contract, and `fitting.py` with constraint checks and covariance routes.
2. Resampling generators: `iid_resample`, `permutation`, `block_bootstrap`.
3. `gbm`, `student_t`, `merton_jump`.
4. `garch`, then `dcc`.
4b. QuantGAN wrapper (5.1b): not in this build (user decision 2026-11-14). Log it as deferred.
4c. `regime_switch` (5.1a).
4d. Ranking-panel generators (5.1c).
5. Known-answer record (5.3), including the linked-assets investigation.
6. `report.py`.
7. `compare_old.py` and `COMPARISON.md`.
8. `SKILL.md`, the agent trial, and its rerun after the doc fixes.
9. `/verify`.

Rules: the same as `mc_standard` section 8, plus:
- **Kaggle:** heavy runs follow the 8-hour Kaggle rule, read per test as before.
- **Memory:** if a local run is stopped for low memory, rerun it as its own Windows process with workers sized to free memory and BLAS threads at 1, resumable.
- **Stop and write a failure report** if a source gap blocks a Tier 1 model's correct implementation (for example, a fitting step that no source in `GENERATOR_BRIEF.md` describes). Do not fill the gap from memory. The papers are in `C:\Users\User\Downloads\needed papers` (user-supplied) and the session scratchpads named in the brief. They are read there and never copied into the repo.

## 9. Decisions for the user (answer before the build starts)

**Answered 2026-11-14:**
1. Build the 8 Tier 1 generators.
2. They live in `mc_generators`.
3. Offer both `fixed` and `refit_per_path`.
4. Include ranking panels (5.1c).
5. Add regime switching from the user's `regime-switch` repo (5.1a). QuantGAN is built later.
6. Recovery is reported, not gated.
7. Use the three proposed strategy fixtures.
8. Keep 1,900 and 2,500 runs per task, with a time projection first.

The original questions follow for the record.

1. **Tier 1 list:** keep, add or drop any? In particular, is Heston needed now (P7 says it needs a discretization with measured error), and should `merton_jump` stay, given it has no volatility clustering (P9)?
2. **Where it lives:** a new package `backtest_engine2/mc_generators` (this draft), or inside `mc_standard`, which is meant to stay generator-free?
3. **Parameter uncertainty:** should a generator support `refit_per_path`, or only one fixed fit as in Brock et al.? `refit_per_path` costs a fit per path (GARCH and DCC fits are slow on 200 assets).
4. **Panels:** should generators for ranking panels (the `signal_eval` makers' kind of data) be in this build, or only price and return paths?
5. **QuantGAN:** decided 2026-11-14. It is built later as its own project (`C:\Users\User\quant_gans2`). This build skips 5.1b and logs that, but keeps the contract able to take it.
5b. **Tier 2 sources (only if you want those generators):** Barone-Adesi et al. (1999) for FHS, Nelson (1991) for EGARCH, Hamilton (1989) for regime switching. All Tier 1 sources are now in hand.
6. **Recovery targets:** should recovery (5.3 item 2) be gated against targets you set, or only reported?
7. **Strategy fixtures for the usefulness report:** which made-up strategies should the tests use? This draft proposes buy-and-hold, a 60-day sign rule (the preprint's) and a cross-sectional rank rule. They are test fixtures only.
8. **Precision:** keep `mc_standard`'s 1,900 and 2,500 runs per task? About 60 new tasks at that size need a time projection first; some may need Kaggle.

## 10. Start prompt for the build session (after section 9 is answered)

> Set the working directory to `backtest_engine2\mc_generators`. Read `SPEC.md` and `GENERATOR_BRIEF.md`, then `mc_standard/SKILL.md` and `mc_standard/AUDIT.md`. The source papers are in `C:\Users\User\Downloads\needed papers`; check any rule against them when in doubt, never against memory. The regime code to wrap is in `C:\Users\User\regime-switch` (read-only). Build stages 1 to 9 top down without stopping to ask, following section 8. Keep `BUILD_LOG.md` current. Never edit old code, `mc_standard`, `signal_eval` or `regime-switch`, and do not commit.
