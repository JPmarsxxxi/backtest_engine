# Generator selection and the Monte Carlo null in backtest-routine - build log

Build of `selection/SPEC.md`, started 2026-11-15 on branch `mc-generators-build`. Nothing is committed until the user says so.

Run tests from `backtest_engine2`: `python -B -m pytest mc_generators -q -p no:cacheprovider`, `python -B -m pytest mc_standard -q`;
in `C:\Users\User\backtest-routine`: `python -m pytest tests -q`.

Rules for this build (from the user's start prompt): never open `holdouts.json` or any file named seal / holdout / unlock;
don't edit signal_eval, `backtest/`, the old generators or regime-switch; in mc_standard add only the sequential p-value;
long record runs go in their own process (BLAS threads 1) with an 8-hour limit per task; sources are checked against
the papers' text, never memory (scans OCRed with Tesseract); papers are read where they are and never copied here.

## Stage 0 - reading and baseline (2026-11-15 14:09)

Read: `selection/SPEC.md`, `mc_generators/SKILL.md`, `mc_generators/BUILD_LOG.md`, `mc_standard/SKILL.md`, and in
backtest-routine `RUNBOOK.md`, `SPEC.md`, `prep.py`, `gate.py` and every `lib/*.py`.

Hash baseline, before any edit: `audit/hash_tree.py snapshot` (the generator build's tool, unchanged) over the repo
(git's listing minus `backtest_engine2/mc_generators/`) and `C:\Users\User\regime-switch`: **1,945 files**, saved to
`selection/audit/baseline_hashes.json`. backtest-routine is left out because this build edits it. mc_standard is
included on purpose: the final compare must show only the sequential p-value's files changed there. Sealed-named
files are fingerprinted by size and write time, never opened. `regime-switch/regime_switch` has no `__pycache__`.

## ASSUMPTIONS in SPEC section 4 - the user's answers (2026-11-15, before any code)

| # | SPEC | Assumption as written | User's answer | Rule built |
|---|---|---|---|---|
| A1 | S4 | "prices alone" = every spec input is a price series of a traded instrument (the validating sources) | **Changed** ("Venue-only test") | The recomputed-signal null runs only if the frozen signal gives output identical to the full run when given the venue quotes alone (every other input removed). If it raises or differs, (b) is not run and the reason is printed; the fixed-signal null runs. Reason for the change: under the wording as written, a second-source price stays real while the venue price is generated, so the signal could read a mix of real and generated prices. |
| A2 | S9 | resamplers and panels use the N_e chosen by `gbm`'s predictive likelihood on the same data | **Approved, with a sub-rule** ("gbm; panels on mean") | As written for price paths. For panels, `gbm` is fitted on the per-date cross-sectional mean series of the panel, because a many-stock panel's covariance is singular. |
| A3 | S13 | interactions between features are not measured by the record; a generator must be eligible on each present feature separately; the report says so | **Approved as written** | as written |
| A4 | S14 | burn-in: `with_burn_in_check` doubling from 500 rows, at most 4 doublings, then flagged | **Changed** ("last_fitted, burn-in 0") | `start='last_fitted'` (and `initial_state='last_filtered'`) with `burn_in=0`; no burn-in doubling check, since there is no arbitrary start to wash out. The card states it. Reason for the change: `garch.simulate` drops the burn-in rows after the start (`garch.py:217-223`), so a burn-in would erase the end-of-fit state the walk-forward is meant to start from. |
| A5 | S14 | fixed values: `parameter_uncertainty='fixed'`; `start='last_fitted'`, `initial_state='last_filtered'`; `singular_covariance='eigen'`; `drift_form='log_drift'`; `jump_dependence='independent'`; `nu_rule='fit'`; regime `n_starts=5`, `tolerance=1e-8`, `max_iter=2000`, `start_rule='kmeans'`, `start_seed` from the run's stream | **Approved as written** | as written (burn-in per A4) |

Noted to the user alongside (not an assumption): the S7 cap m_max = ceil(10 / alpha_K) - 1 grows with K_cum: 199 draws
at K_cum = 1, about 1.7 million per null and block at K_cum = 8,775 (n-eda-numerai). Such runs are expected to project
beyond 8 hours and stop under rule S (S17), as the spec intends.

## Stage 1 - sources (SPEC section 5)

Text and OCR extracts live only in the session scratchpad; nothing is copied here. Downloads went each into its own
new folder in the scratchpad.

| Source | Status | Where |
|---|---|---|
| Brock, Lakonishok, LeBaron 1992 (full text) | obtained, scan (34 pp., JF 47(5) 1731-1764), OCR | Kevin Sheppard's course site |
| Sullivan, Timmermann, White 1999 | obtained (45 pp., JF 54(5)) | Kevin Sheppard's course site |
| Politis & White 2004 | obtained (Econometric Reviews 23(1) 53-70) | Kevin Sheppard's course site |
| Patton, Politis, White 2009 (correction) | obtained (4 pp.) | Kevin Sheppard's course site |
| Boudoukh, Richardson, Whitelaw 1998 | obtained (13 pp., "The Best of Both Worlds") | faculty.runi.ac.il |
| Engle 1982 | obtained (JSTOR copy, 22 pp., Econometrica 50(4) 987-1007) | univ-bejaia e-learning |
| Rydén, Teräsvirta, Åsbrink 1998; Nystrup et al. 2018; Engle 2002 (scan); Lange et al. 1989; Bollerslev 1986 | in hand | `Downloads\needed papers` |
| Geweke & Porter-Hudak 1983 **or** Robinson 1995 | **not obtained**: paywalled (Wiley; Project Euclid refused the download) | user asked to supply (S20) |
| Besag & Clifford 1991 | **not obtained**: paywalled (Biometrika) | user asked to supply (S20) |
| Politis & Romano 1994 | **not obtained**: paywalled (JASA / JSTOR) | user asked to supply (S20) |
| Lahiri 1993 | **not obtained**: paywalled (Stat. Prob. Letters) | user asked to supply (S20) |

Blocked until supplied (S20): the long-memory test (S11) and its record family's rule text; the sequential p-value in
mc_standard (S7); the Lahiri rule in edge case 10 (block methods not eligible under long memory) is held as SPEC
wording until the paper is read. The stationary bootstrap already exists in `resample.py` (built in the generator
build); its weighted-start form waits only on Politis-Romano for the citation check.

### What the papers say, rule by rule (read 2026-11-15)

- **Brock et al. 1992**, sec. III and Appendix (OCR): "each model is fit to the original series to obtain estimated
  parameters and residuals"; residuals standardized and "redrawn with replacement"; the trading rules are applied to
  each simulated series; four nulls (random walk, AR(1), GARCH-M, EGARCH) reported each in its own table; 500
  replications, checked at 2,000 (sec. IV). Supports S4(b) (signal recomputed on generated prices), S5 (each null side
  by side) and `parameter_uncertainty='fixed'` (one fit). Their footnote 18: nonlinear models fitted by Gaussian
  likelihood (QML).
- **Sullivan, Timmermann, White 1999**, Appendix C and Table CI: stationary bootstrap (Politis-Romano), q "chosen a
  priori", q = 0.1 (mean block length 10, "reasonable given the weak correlation in daily stock returns"); Table CI
  reports the p-value at q = 0.01, 0.1, 0.5 (mean blocks 100, 10, 2). The wrap is circular ("if u(t) > T, reset
  u(t) = R"). Supports S14's stated rule plus a sensitivity table. S14's half and double are mc_standard's G7
  convention, not STW's x10 and /5; both are "a stated rule, shown not to drive the result".
- **Politis-White 2004 / Patton-Politis-White 2009**: the optimal block size minimises the MSE of the bootstrap
  estimate of the sample mean's variance; corrected D_SB = 2 g^2(0). `mc_standard.blocks.suggest_block_length`
  already uses the corrected constant (read). **Finding:** the record's battery (`known_answers/battery.py:36`) uses the
  Politis-White suggestion on the per-date cross-sectional mean alone; S14 uses max(hold horizon, that suggestion).
  The selector's blocks are never shorter than the record's, so they keep at least as much dependence; the record has
  no rows at exactly the selector's length. Reported in the eligibility output.
- **Rydén, Teräsvirta, Åsbrink 1998**, sec. 4.2 and 5.1: LR of d vs d+1 states has no chi-squared limit (the larger
  model is not identified under the null); parametric m-out-of-n bootstrap from the d-state ML fit, m/n -> 0; p-value
  (k+1)/(K+1); they used K = 50 and m = 800 of n = 1,700; fewer to more, stopping at the first non-rejection at 0.05.
  Their states have zero mean (series demeaned). **K and m are not fixed by the paper or the SPEC: decision needed.**
- **Nystrup et al. 2018**, eqs. 3-4 (OCR of p. 5): theta_t = argmax sum_n w_n log Pr(y_n | y_{n-1}, ..., y_1, theta),
  w_n = f^(t-n), N_eff = 1/(1-f). Supports S9/S10. They fix N_eff (260 days); choosing N_e from a grid by
  predictive likelihood is the user's rule S9, not Nystrup's (cited as such in code).
- **Engle 1982**, sec. 8: LM test = T R^2 from regressing squared OLS residuals on a constant and p lags, chi-squared
  with p degrees of freedom. **p is not fixed by the paper or the SPEC: decision needed.**
- **Engle 2002**, sec. 7 (OCR): the only "likelihood ratio" reported compares the integrated and mean-reverting
  second stages, with the warning "because these are not jointly maximized likelihoods, the distribution could be
  different from its conventional chi-squared asymptotic limit. Furthermore, nonnormality of the returns would also
  affect this limiting distribution." He gives no test of DCC against constant correlation, and under a = 0 the
  parameter b is not identified (the same problem Rydén solves by bootstrap). **S11's "LR of DCC against constant
  correlation (Engle 2002)" has no stated reference distribution in the source: decision needed.**
- **Boudoukh, Richardson, Whitelaw 1998**, "The hybrid approach is implemented in three steps": weight
  [(1-lambda)/(1-lambda^K)] lambda^(i-1) on the i-th most recent return, i.e. w_n proportional to f^(t-n), forming a
  weighted empirical distribution. Drawing rows with these probabilities samples exactly that distribution (S10).
  Drawing **block starts** with them is beyond the paper: marked INFERENCE in code.
- **Lange et al. 1989**: rule already read in the generator build (App. A.1-A.3; profile over nu); the S11 fat-tails
  rule uses the existing `not_identified` refusal and profile interval unchanged.

Values S11 needs that no source or SPEC line fixes (asked of the user with the items above): the Newey-West lag for
the slow-signal test, and the standard error for the linked-assets Fisher-z test on a *mean* of pairwise correlations
(neither Newey-West nor Fisher is in SPEC section 5). S12's graded strength values per family are also unstated.

### Decisions on the values the sources leave open (user, 2026-11-15)

The user asked how Rydén chose K and m. From the text: K = 50 was a computing budget ("As the procedure is time
consuming, the number of bootstrap replications of length m = 800 was restricted to 50"); m = 800 has no stated rule
(theory needs only m = n^b, b < 1); for the Milhøj test they set m = n "as this test in general may have relatively
low power"; McLachlan (1987), whom they follow, used full-size resamples. The user does not want fixed numbers.

| # | Value | User's decision | Rule built |
|---|---|---|---|
| V1 | Rydén bootstrap count K (regimes; also the DCC test, V3) | **Sequential, h = 10** | Besag-Clifford stop as S7: draw until 10 bootstrap LRs are at least the observed one, cap ceil(10/0.05) - 1 = 199 at alpha 0.05. Uses mc_standard's `sequential_pvalue`, so it waits on the Besag-Clifford PDF (S20). |
| V2 | Rydén bootstrap length m | **m = n** | Full-size parametric bootstrap. The report states Rydén's caveat: consistency then rests on a smoothness condition he could not verify. |
| V3 | DCC vs constant correlation, reference distribution | **Parametric bootstrap LR** | Simulate from the fitted constant-correlation model (per-asset GARCH + constant R), refit both, p = (k+1)/(m+1) with V1's sequential stop. INFERENCE from Rydén sec. 4.2 plus Engle 2002's warning; cited so. |
| V4 | ARCH LM lag p | **p = 5** | source: Engle 2002 sec. 7 (five lags for leftover volatility in squared standardized residuals); test form Engle 1982 sec. 8. |
| V5 | Newey-West lag, slow-signal test | **Lag h (hold horizon) for price specs; the spec's `score.engine.nw_lag` for score specs** | as stated |
| V6 | Linked-assets test | **Circular-shift test** (changed by the user 2026-11-15 from the plain shuffle) | Shift each asset's dates circularly by its own random offset (offsets drawn from the stream), recompute the mean pairwise correlation; p from the shifts with the sequential stop (V1). Keeps each series' own memory, breaks only same-date links, so slow unlinked assets are not flagged as linked. The Fisher-z mean is reported as the magnitude. Replaces "Fisher-z tested against 0" in S11. |
| V7 | S12 strength grids | **I propose, the user approves** before the record run, with a timed projection | pending |

### SPEC contradiction S10 vs acceptance 1 (user, 2026-11-15)

S10 makes `weights` a required argument of every `fit`; acceptance 1 says "old tests unchanged". **Decision (a):** `weights` is keyword-only with no default; every existing `fit(...)` call in the tests and in `known_answers/common.py` gains `weights=None` and nothing else. No assertion changes. Acceptance 1 is read as "unchanged except for the added argument".

## Stage 2 - S10 weighted fits (2026-11-15)

Every generator's `fit` takes a required keyword `weights` (`None` = equal weights). Shared pieces in `base.py`: `check_weights` (one finite positive weight per row, else refused), `exponential_weights(n, N_e)` (w = f^(t-n), f = 1 - 1/N_e, newest row 1; Nystrup eqs. 3-4), `weights_record` (the effective sample: sum w / max w, which tends to N_e, plus Kish's (sum w)^2 / sum w^2), `row_probabilities` / `draw_rows` (weighted row draws; uniform weights draw with `rng.integers` exactly as before).

| Generator | Weighted fit | Source / status |
|---|---|---|
| gbm | weighted mean, unbiased weighted covariance (divisor V1 - V2/V1); SEs scaled by sqrt(sum w^2)/sum w | S10 "weighted moments" |
| student_t | Lange EM with row weights in the M-step (mu = sum w u y / sum w u, Psi = sum w u r r' / sum w); weighted nu profile; weighted sandwich | Lange A.2-A.3 + S10 |
| merton_jump | weighted raw moments -> Press cumulants; weighted diffusion covariances; delta-method SEs with the weighted moment covariance | Press II.9 + S10 |
| garch | QML on sum w l; sandwich A = -sum w H, B = sum w^2 s s'; weighted nu profile and two-step nu error; resampled shocks drawn in proportion to w. The variance recursion still starts at the plain mean of squared residuals (a start value). | Bollerslev 1986, BW 1992, Nystrup eq. 3 |
| dcc | both steps weighted; S = weighted correlation; eq. 33 with weighted scores and Hessians; resampled u drawn in proportion to w | Engle 2002 + S10 |
| regime_switch | Baum-Welch (repo, unweighted) start, then L-BFGS-B on sum w l_t over (mu, log var, row logits of G), delta held at the BW fit; edge and variance-collapse refusals as unweighted. Compiled kernel `fitting.regime_step_loglik` equals `_per_step_loglik` (tested, exact). Equal weights return the BW fit (the weighted likelihood is then a multiple of the plain one, whose maximiser BW found and checked). | S10 as written |
| iid_resample, block_bootstrap, panel_date_blocks | rows / block starts drawn in proportion to w (moving blocks: renormalised over admissible starts) | BRW 1998; block starts INFERENCE |
| panel_two_way | date-weighted grand and stock means; date effects and each date's remainders drawn in proportion to w | INFERENCE (BRW applied to Menzel's date dimension) |
| permutation, panel_stock_resample | ~~unequal weights refused~~ - replaced 2026-11-18 at the user's request (see "User decisions 2026-11-18") | superseded |

A `refit_per_path` refit reuses the fit's weights. Tests: `tests/test_weights.py` (36): equal weights reproduce the unweighted record and paths to 1e-10 for all 14 cases; on made-up data with a parameter change halfway, the weighted fit is nearer the new value (gbm sd, t scale, Merton lambda, GARCH omega, DCC S, regime high-state sd, resampler and two-way path spread); refusals of bad weights; the required argument. Old suite: 220 passed, 1 skipped (only change: `weights=None` added through `tests/helpers.fit_kwargs`, `known_answers/common.window` and four direct calls). SKILL.md line references refreshed by `tests/refresh_skill.py`.

Equal-weight identity holds exactly for weights of 1. For other equal weights the closed-form fits (gbm, merton, resamplers) agree to 1e-10, but iterative fits (t EM stopping, Brent on nu, numerical-derivative SEs) agree only to about 1e-7, because rescaling the objective changes floating-point paths. The test therefore uses 1 for the iterative fits.

**Finding for the user (old code, not changed):** in `garch.fit_asset` (and dcc's second step) a trial point where the variance recursion overflows gives an infinite objective, which the `not ok` guard does not catch. L-BFGS-B then stops at the start values and reports convergence, and the start values (alpha 0.05, beta 0.90) come back as the fit. It happened at once with exponential weights; the unweighted path has the same gap but did not hit it in any test or record run. The weighted branch now treats a non-finite objective like `not ok`. Whether to add the same guard to the unweighted path (which could change old fits that hit it) is the user's call.

## Stage 3 - selection package (in progress, 2026-11-15)

Built so far (not yet with full tests):
- `selection/diagnose.py`: the S11 tests. Fat tails (student_t profile LR against the grid top, Lange 1989), clustering (ARCH LM q = 5, Engle 1982 sec. 8, R^2 as the magnitude, garch not refused), slow signal (pooled lag-h autocorrelation with Newey-West t, reusing `signal_eval.metrics.pooled_nw` by import), few assets (count). Regimes (LR statistic from the repo's Baum-Welch and the i.i.d. normal MLE), moving correlation (DCC vs constant-correlation LR, edge refusal handled) and linked assets (circular-shift draws, V6) are built up to the p-value. They report `waiting_on_source` until the sequential p-value exists (Besag & Clifford 1991). Long memory: `waiting_on_source` (GPH / Robinson).
- `selection/eligibility.py`: S13 from the record: thresholds (smallest strength with some generator's 99% interval above 5%, read on the diagnose scale), nearest strength at or above, inconclusive = not full precision, "conservative" labels with record power, tidy when nothing is present, the S19 / edge case 9 text naming the features. Undecided features block every generator, with the reason.
- `selection/settings.py`: S14 for garch/dcc (LR AR(1) vs constant on the same rows, then GJR vs GARCH with the indicator on the side with the larger fitted coefficient, since 'positive' and 'negative' are the same model with the coefficients swapped, then t if the residuals reject normal), block methods (stationary, max(hold, Politis-White), half and double), A4/A5 fixed values; regime n_states waits on the sequential p-value.
- `known_answers/families.py` + `run_record` tasks `families/...` (576 cells) and `family_magnitudes/...` (39 cells, 200 no-edge datasets each: where each strength sits on the diagnose magnitude scale, so S11 sizes map to S12 strengths).

Design changes found while building (logged, reasons given):
- **Moving-correlation family:** DCC shocks pass through each asset's GARCH(1,1) (0.10, 0.85), as in Engle 2002's simulations, at 500 rows x 5 assets. With unit-variance shocks DCC's first step is refused (nothing to fit), so no DCC magnitude exists. At 250 rows about half the fits were refused. At 500 rows, 10 of 10 fit and the strengths separate: median a = 0.024, 0.053, 0.098 for a = 0.02, 0.05, 0.10. Its panel version is dropped, since diagnose tests panels for linked assets, not moving correlation. The family therefore also carries clustering; the report says so (A3).

Projection of the family cells (2 timed repetitions each, scaled to 1,900 / 2,500): **4.37 hours on 12 workers in total, longest task 0.12 h, none over 8 h** (`known_answers/results/_projection_families.json`). The DCC family was timed before the 500-row change and is re-timed before any run.

### Open decisions for the user (asked 2026-11-15)

- **V7 strength grid** (FAMILIES in `families.py`): clustering alpha 0.03 / 0.06 / 0.10 / 0.15 at persistence 0.97; regimes sd ratio 1.5 / 2 / 3 / 4 (stays 0.98, 0.95); moving correlation DCC a 0.02 / 0.05 / 0.10 (a + b = 0.97, S = 0.3, 5 assets, per-asset GARCH); fat tails i.i.d. t with 10 / 6 / 4 / 3 degrees of freedom; slow signals phi 0.9 / 0.95 / 0.98 / 0.995 (price path and panel); few assets 2 / 3 / 5 / 10; linked assets factor sd 0.5 / 1 / 2 / 3 (200 assets, path and panel); long memory d 0.1 / 0.2 / 0.3 / 0.4 once its source is read. Planted edges as the nearest existing family's.
- **B1 several series:** one-series tests per asset (price path) or on the cross-sectional mean (panel), Sidak over assets, largest magnitude; the same Sidak rule picks shared garch/dcc settings.
- **B3 linked-assets statistic:** S11's mean pairwise correlation is about 0 on the record's own linked family (loadings have mean zero, so pair correlations take both signs; calibration at factor sd 2 gave -0.0006). Proposal: mean squared pairwise correlation (or the largest eigenvalue's share), with the same circular-shift test.
- **Unweighted garch/dcc overflow guard** (Stage 2 finding).

### User's answers (2026-11-15)
- **B1 approved:** each asset checked separately, Sidak over assets, judged by the most extreme; panels use the per-date average across stocks.
- **B3 changed to mean squared pairwise correlation** (statistic and magnitude), circular-shift test kept. Built.
- **Overflow guard: fix the old code too.** `garch.fit_asset` and dcc's second step now back off from a non-finite objective on the unweighted path as well (this can change an old fit only where the overflow happened; no test or record run hit it).
- **V7:** the user asked to see the full list of levels first (below); not yet approved, so no record run.
- **V7 approved (2026-11-15)** as in the table in `families.py` FAMILIES (long memory built only once its source is read). Record run of `families/...` and `family_magnitudes/...` started as its own process (12 workers, BLAS threads 1), log `known_answers/results/_families_run_log.txt`.

### walk_forward.py (2026-11-15)
- `fit_for_block`: guard (rows strictly before the block, none sealed; Q6 otherwise), N_e choice by predictive log-likelihood on the previous block of the same length (grid 3M..4Y in rows; longer values skipped and stated), the weighted fit, or the S16 reason.
- Predictive log-likelihoods from the end-of-fit state: gbm and t (closed form), garch (recursion from h_next, r_last), dcc (garch parts + eq. 29 continuing Q from q_next), regime (forward filter from the last filtered state, one step ahead), merton (per-asset Poisson mixture, counts truncated at a 1e-12 tail; the diffusion's cross-asset covariance is not used in this score, stated). Resamplers and panels use gbm's choice (A2; panels on the cross-sectional mean).
- Smoke check on 1,500 rows x 2 assets, block at row 1,200: every generator's fit is unchanged when all rows from the block on are replaced (acceptance 8 shape); timings gbm 0.1 s, garch 0.9 s, dcc 2.6 s, t 1.7 s, regime 60 s per block (5 grid fits plus the fit).
- Not yet: the per-block draws and p-values (need the sequential p-value), tests for these pieces.

## Stage 4 - the last four sources (2026-11-16)
Supplied by the user into `Downloads\needed papers` (read there, not copied): Besag & Clifford 1991 (text layer), Robinson 1995 "Log-periodogram regression..." (scan, OCR with Tesseract), Politis & Romano 1994 (text layer), and, in place of Lahiri 1993 (not obtainable), Hall, Jing & Lahiri 1998 "On the sampling window method for long-range dependent data", Statistica Sinica 8(4) (text layer clipped at the margin; pages 1-3 OCR'd). Note: the scratch file named `gph83.txt` from Stage 1 is in fact Jensen 1999 (wavelets), not Geweke & Porter-Hudak; GPH 1983 itself was never obtained and is no longer needed (Robinson covers it).

### What they say, rule by rule
- **Besag & Clifford 1991 sec. 2 (S7, V1):** closed scheme: sample until h values exceed u, p = h/l; if not by n - 1 draws, p = (g+1)/n "precisely as in the fixed sample size case"; under H0 pr(P <= a) = a on the support (exact). "h = 10 or 20 will be adequate for most practical purposes". Expected draws under H0 stated as 55.5 (h = 10) and 97.7 (h = 20) at n = 1000; these equal h + h * sum_{l=h+1}^{n-1} 1/l (55.56, 97.73), used as the test target. With h = c^-2 the estimate's SE is about c p (h = 16 -> 25%). Ties: range (h/l, h/l^-); "at least the observed" (S7's wording) is the upper, conservative end.
- **Robinson 1995 (S11 long memory):** regress log I(lambda_j) on (1, -2 log lambda_j), j = l+1..m (sec. 2, J = 1); 2 m^(1/2)(d_hat - d) -> N(0, pi^2/6) (Theorem 3, Remark 3); regression SE form eq. 3.6 (Remark 1); one-sided test "constructed in the obvious way". Assumes a Gaussian process (Assumption 5) and l, m -> infinity with l/m -> 0 (Assumption 6). On m and l: "there seems to be no optimality theory to guide the choice of l"; no number for m. **Open decision (asked):** m and l.
- **Politis & Romano 1994 sec. 2:** stationary bootstrap = blocks B_{I,L} with I uniform on 1..N, L geometric pr(L = m) = (1-p)^(m-1) p, data wrapped "in a circle". Matches `resample.block_indices(method='stationary')` (numpy's geometric has that pmf; starts uniform; wrap by mod n). Their theory assumes weak dependence.
- **Hall, Jing & Lahiri 1998 sec. 1 (edge case 10, replacing Lahiri 1993):** "it has been shown by Lahiri (1993) that the block bootstrap is not consistent when the observations come from certain long-range dependent processes ... 'the block bootstrap fails to capture the limit law of the normalized sample mean of long-range dependent data, whenever [it] has a non-normal limit law'. The main reason ... joining independent bootstrap blocks ... fails to reproduce the long-range dependence features". Sec. 2: the block bootstrap is consistent only when the Hermite rank q = 1. The rule "block methods not eligible when long memory is present unless the record says otherwise" stands, cited to this paper (it quotes Lahiri 1993's result).

### Built
- `mc_standard/sequential.py` (new) + exports in `mc_standard/__init__.py`: `sequential_pvalue(draw_stat, observed, *, h, max_draws, rng_stream) -> Estimate` (n = draws, method carries the stop reason "stopped: h draws ..." or "cap reached"; failed draws kept out and counted, E8), `sequential_support`, `sequential_expected_draws`. Rule ids E7 (settings) and E8 (failed draws); no new rule ids. `mc_standard/tests/test_sequential.py`: paper's 55.5 / 97.7; exact null CDF at every support point (20,000 runs, 99.9% intervals); known p = 0.02 (mean against the exact negative-binomial mean of h/L, which sits slightly above p); cap reached; ties; replay; bad settings. 11 pass. mc_standard suite: all pass except `test_audit_report::test_a_repeat_scan_finds_no_caller_missing_from_the_map`, which fails on caller lines in mc_generators files only (old-comparison logs, selection SPEC, `selection/audit/baseline_hashes.json`), not on anything in mc_standard; mc_standard may change only by the sequential p-value, so it is left and reported.
- `selection/diagnose.py`: `sequential_cap(h, alpha) = ceil(h/alpha) - 1` (S7; 199 at 5%), `run_sequential(...)` (h = 10, mc_standard streams per namespace); regimes, moving correlation and linked assets now give p-values. `moving_correlation(..., with_p_value=False)` returns the magnitude only (used by the record's magnitude calibration). `log_periodogram_d(x, *, m, trim)` (Robinson; no defaults). Check on made-up data, m = floor(sqrt(n)), trim 0: white-noise rejection 3.7% (n = 1000) and 3.6% (n = 2500); ARFIMA d = 0.3: mean d_hat 0.317 / 0.306, SE 0.137 / 0.103 against actual spread 0.129 / 0.107.
- `selection/settings.py` `regime_settings`: LR 1 vs 2, then 2 vs 3 (stop at the first non-rejection at 5%), parametric bootstrap from the fitted smaller model, sequential count, m = n (V2); at most 3 states (Ryden sec. 5.1 stopped at three). One state kept -> regime_switch not run (S15 'not identified'), stated. One series only (the repo's HMM is univariate).

### Incident: an edit reached the running record job (2026-11-16 00:43)
Wiring the sequential p-value into `diagnose.moving_correlation` made the record's magnitude task `family_magnitudes/price_path/moving_correlation@0.05` (whose fresh worker processes import the current file) start running the bootstrap as well (it normally takes 9 s). The value it records (DCC a) is computed before the bootstrap, so the result would have been the same, only slower. Fixed by `with_p_value=False` in `families._magnitude_repetition`; the run was stopped and relaunched (finished tasks skipped); the task then took 7.4 s. Rule kept from here on: no change to any function the record run calls while it runs (fat_tails, clustering, slow_signal, few_assets, regime_lr, mean_squared_correlation, train_data, moving_correlation's magnitude path).

### User's answers (2026-11-16)
- **L1 long-memory bandwidth:** m = floor(sqrt(n)), no trimming. Built in `diagnose.long_memory` (|returns|, B1 per series, Sidak, magnitude = largest d).
- **L2 long-memory family:** long-memory volatility, price path, **2,500 rows**: noise = z exp(h/2), h = 0.7 x ARFIMA(0, d, 0) (unit variance; MA(infinity) weights, burn = n), strengths d = 0.1, 0.2, 0.3, 0.4; planted edge 0.07 (0.15 at 500 rows scaled by sqrt(500/2500)). The design and the 0.7 log-volatility sd are mine (stated), as for the other approved families. Check (40 datasets each): detection 10%, 20%, 55%, 70%; median measured d of |returns| 0.004, 0.087, 0.177, 0.221 (the sign noise in z thins the memory of |returns|; the record's magnitude calibration measures this). Its record cells run after the current family run ends (rerun `run_families_outside_claude.ps1`; finished tasks are skipped).
- **R1 one state kept:** regime_switch still runs, with 2 states, and its settings carry a loud WARNING that something about the regime-switch null on this data is likely wrong (`status: chosen_with_warning`).

### Bugs found while writing tests (2026-11-16)
- `eligibility`: the few-assets strengths are written strongest first (2, 3, 5, 10 assets), so `thresholds` took the strongest failing level and `strength_at_or_above` the wrong neighbour. Fixed with `weakest_first(family)`.
- `FeatureTest.decide`: the "short of the threshold" text formatted a None p-value (few assets has no test) and used "<" for few assets. Fixed.
- Smoke (600 rows): two-state data -> 2 states (1 vs 2 p = 0.005 at the 199 cap; 2 vs 3 p = 0.081 after 123 draws), 308 s; one-state data -> 1 state (p = 0.42 after 24 draws). Linked assets p = 0.005 (199 draws), unlinked p = 0.63 (16 draws).
- `tests/test_selection.py` (new, 21 tests): S7 cap; acceptance 4 for fat tails, clustering, slow signal, linked assets, few assets and the long-memory estimator; edge cases 4, 5, 9, 11, 12; acceptance 6 on a made-up record (tidy, inconclusive, conservative, nearest strength, few-assets order); acceptance 8 truncation for gbm, garch, block bootstrap.

## Stage 5 - select, freeze, walk-forward nulls, routine wiring (2026-11-16)
- `selection/select.py`: `select` (diagnose -> eligible -> settings -> a TRAIN fit per eligible generator; a refusal drops it with the refusal, S15), `canonical`/`freeze`/`load_frozen` (sorted-key JSON, sha256; a changed file raises, edge case 2), `make_blocks` (calendar `block` after `fit_only`; D/W/M/Y; last block may be shorter, stated), `sidak_bar`, `null_variants` (block methods also at half and double, labelled sensitivity), `walk_forward_nulls` (per null and block: `fit_for_block`, then `sequential_pvalue` with h = 10 and cap ceil(10/alpha_K) - 1; streams per null/variant/block, so 1 and 4 workers give identical results, S24). Exported from `selection/__init__.py`.
- **Intraday rows (found while wiring):** mc_generators required one row per calendar date, but the routine's signal specs are hourly or finer, and S3's statistic is per bar. `base.prepare` now accepts ISO date-times (rows ordered by the full stamp; seals and the learning window checked on the date part; the card's time step in minutes). Dates behave exactly as before (all old tests pass). mc_standard's `check_sealed` takes dates only and may not change, so mc_generators passes date parts to it.
- **Few assets with one instrument:** the record's tidy price path is one series and its few-assets family is several assets at once, so `few_assets` is "not applicable" for a single-instrument price path (tidy decides). Without this every single-instrument spec had no eligible null. Also fixed: a never-harmful few-assets threshold is -inf (it was +inf, which made the feature present on all data).
- **Name clash avoided:** `lib.score` already exports `mc_tables`; the new table helper is `mc_null_tables`.
- backtest-routine (branch `signal-eval-pipe`, not switched, nothing committed):
  - `lib/montecarlo.py` (new): `train_returns` (cut, never fill), `answer_panel`, `weights_into_rows`, statistics `book_gross_stat` (the tripwire's gross per bar) / `rank_ic_stat` / `recomputed_stat` (null (b)), `reads_mid_only` (null (b) runs only when the signal reproduces its output from the venue mid alone; edge case 6), `load_selection` (sha check), `price_path_nulls`, `score_nulls` (one design per signal; stocks present on every date, stated), `mc_null_tables`, `mc_report_md` (the REPORT section, generated), `save_montecarlo`.
  - `prep.py`: `select_generators` after the window's data is prepared (TRAIN: select + freeze into `spec/montecarlo_selection.json`, sha256 into `frozen_sha256`; VAL/TEST: reuse, checked, S18), `_mc_fields` (new spec fields `montecarlo.block`, `fit_only`, `seed`, `hold_rows`, no defaults; score specs use their declared blocks, `score.engine.seed`, `score.horizon`, `score.engine.nw_lag`), S17 projection (timed fit + 20 draws per null on the last block, scaled by the cap: worst case; above 8 h -> "RULE S" and prep fails), `freeze` keeps the selection's sha across later windows, `snapshot_code` copies mc_standard, mc_generators and a read-only copy of `regime-switch/regime_switch` into `_code` (`MC_REGIME_REPO` points there in the sandbox), `--no-montecarlo` for old specs.
  - `gate.py` `check_montecarlo` (S22, runs with `montecarlo_version` in STATE only): section present, selection sha = frozen, no combined/headline key, every null x block has a p-value or a reason, eligible nulls all run, S19 wording and no p-values when none is eligible, replication labelled "calibration, not evidence", REPORT section present without verdict words.
  - `RUNBOOK.md`: STATE `montecarlo_version`; cells 2A-10, 2B-12, 2C-8 (calibration), 2D-7b; REPORT section `## Monte Carlo nulls` pasted from `mc_report_md`.
  - `specs/README.md`: the new fields. `specs/_smoke-montecarlo` (US500 1h smoke signal + montecarlo fields; prep needs MT5 on the host).
  - `tests/test_montecarlo.py` (new).
- Not done: the eda_xs and replication branches of `_mc_train` are written but untested on real data (they need the host's prepared folders); the smoke spec has not been prepped (MT5).
- Tests after Stage 5 (2026-11-16 ~02:30): mc_generators 281 passed, 1 skipped; backtest-routine 70 passed (11 new in `tests/test_montecarlo.py`: cut-never-fill returns, statistic = hand mid-to-mid gross, null (b) gate, prep freeze + VAL reuse, edge cases 2, 3, 6, 8, 13, missing fields, S24 at 1 vs 4 workers, S22 failures, score nulls with the S16 first-block reason and untouched inputs); mc_standard 309 passed, 1 failed (the audit's frozen caller map, `test_a_repeat_scan_finds_no_caller_missing_from_the_map`: new mentions of mc_standard in mc_generators and now in backtest-routine's new Monte Carlo wiring; mc_standard may change only by the sequential p-value, so the map is not edited - for the user).
- Gate fix found by the tests: the "combined/headline" key scan caught the book label `headline`; design labels are now left out of the scan, and RUNBOOK uses `delay0`.

### Hash compare against the Stage 0 baseline (2026-11-16)
1,945 files compared (engine repo outside the allowed folders, mc_standard, regime-switch); 0 missing, 7 differ:
- `mc_standard/__init__.py` - this build (the sequential p-value export; allowed).
- `backtest/costs/spread_source.py`, `backtest/engine/engine.py`, `backtest_engine2/skills/04-costs.md` - not this build: the reflog shows `merge costs-trade-rebuild: Fast-forward` at 2026-11-15 22:44:57 (commits a4e29fd, e6328a3), the files' modification time to the millisecond.
- `backtest_engine2/_SEALED_HOLDOUT.md`, `backtest_engine2/x044_sealed_test.py`, `backtest_engine2/notebooks/overnight_rf/plots/cell_06_sealed_test_equity.png` - untracked, modification times July-September (before the baseline), contents differ from the baseline's hash. Not opened (sealed/holdout names) and never edited by this build; for the user to look at.
- regime-switch: unchanged (it is only read, and copied into `_code` by prep).

### Feature recheck before each block (2026-11-16, asked by the user)
- Why: the selection is frozen on TRAIN (S1, S18). A feature absent on TRAIN but present later (e.g. clustering or regimes that start in TEST) leaves nulls that are too simple there, so a low p-value may come from the missing feature. Re-selecting on VAL/TEST would let the scored data shape the null, so this is a flag only. Regime-based splits (not built; the user's plan) would cover regimes already in history; the recheck still covers new ones and live.
- `select.feature_recheck(selection, values, dates, blocks, *, sealed_dates, workers)`: for each block, the selection's feature tests (same 5% rule, same record thresholds) on the TRAIN-length rows just before the block (`guard_rows`: strictly before, none sealed, S8), only for features absent on TRAIN (fat tails, clustering, regimes, moving correlation, long memory, linked assets). Slow signal (measures the signal, not the data) and few assets (a count) are skipped with a stated reason. A found feature gives a "WARNING: ... found in the rows before this block but not in TRAIN ..." line; under 50 rows gives a stated reason. Seeds per block from the master seed; same result at any worker count. The selection is never changed.
- Known limits: six tests at 5% per block, not adjusted across blocks, so a lone warning can be chance; repeated warnings on neighbouring blocks are the signal. Cost is a few minutes per block (the regime test's bootstrap dominates), run once per block, not per null or design.
- backtest-routine: `price_path_nulls` / `score_nulls` run it once and save it as `feature_recheck`; `mc_report_md` prints the warnings (or reasons, or "no block shows a feature TRAIN did not have"); prep's S17 projection times it on the last block and adds it.
- Tests: mc_generators `test_feature_recheck_flags_a_feature_that_appears_after_train_and_never_changes_the_selection`, `test_feature_recheck_states_why_a_block_is_not_checked`; backtest-routine `test_feature_recheck_warning_reaches_the_report`.

### Extended record finished (2026-11-16 23:28)
- Family run: all 558 first-launch tasks done 09:10; the 72 long-memory tasks (added after launch) ran 15:44-23:28 as their own process (12 workers, BLAS threads 1). 630 family results plus magnitudes, no error files. Slowest long-memory tasks: block bootstrap ~17 min, regime switch ~28 min each (2,500 rows); none near 8 h.
- `RECORD.md` (via `build_record.families_section`) and `COMPARISON.md` (`compare_old.table`, same tables; old generators are not run on new families, S12 names the Tier 1 generators) now include every family, strength and Tier 1 generator: false alarms judged against 5%, power reported, exact 99% intervals, the measured size per strength and the resulting threshold. A cell with short precision (refused fits) is shown as inconclusive with the first refusal, the same rule as eligibility (which never counts such a cell) and the old COMPARISON cells. The earlier part of RECORD.md is unchanged except the code-hash list.
- Code hashes: the hash covers every .py in mc_generators, so this build's edits in `selection/` (not used by the generators) changed it during the run; the result files carry 21 hashes. The only generator-side change during the run was `base.prepare` accepting date-times, which leaves date-only rows exactly as before (all old tests pass).
- Thresholds from the real record:
  - price path: slow signal 0.895 (strength 0.9, the weakest tested: iid_resample, permutation, block_bootstrap, gbm, regime_switch above 5%) - the true threshold may lie below the grid; few assets -inf; fat tails, clustering, regimes, moving correlation, linked assets, long memory +inf (no generator above 5% at any strength, so these features never exclude a generator).
  - panel: few assets 5 (stock and two-way resamples above 5%), linked assets 0.0068 (strength 0.5, the weakest tested); slow signal +inf.
- Many refusals: dcc refuses one-asset data (by design); garch, merton_jump, student_t and regime_switch refuse a share of fits on several families (boundary maxima, negative cumulant variance, 200-asset data), so those cells are inconclusive and those generators are not eligible there.

### Tests added after the fresh-context /verify (2026-11-17)
The /verify found these acceptance gaps; tests now cover them:
- Acceptance 4: `test_regimes_detected_and_not` (sd ratio 3 vs one state), `test_moving_correlation_detected_and_not` (DCC a 0.10 vs 0, same per-asset GARCH), `test_long_memory_feature_detected_and_not` (the feature test `diagnose.long_memory`, record family d 0.4 vs i.i.d.).
- Edge case 5: `test_edge_case_5_planted_future_row_raises_before_any_fit` (a row dated on the block's first date planted before it, and a sealed fit row, through `walk_forward_nulls`: Q6 before N_e or any fit).
- Edge case 7: `test_edge_case_7_cap_reached_shows_draws_in_table_and_report` (routine table and REPORT section show p = 1/200, draws 199, "cap reached").
- Edge case 10: `test_edge_case_10_long_memory_and_block_methods` (record decides when it has the long-memory family: eligible at 0.2, not at 0.4 where it fails; without the family, Lahiri reason). Note: the real record's long-memory threshold is +inf, so long memory is never "present" on price paths and block methods stay eligible ("the record says otherwise").
- Edge case 14: `tests/test_score.py::test_edge_case_14_monte_carlo_nulls_leave_signal_eval_monte_carlo_unchanged` (signal_eval's Monte Carlo rerun after `score_nulls` equals the run without it to 1e-12; inputs untouched).
- Acceptance 9: `test_acceptance_9_fixed_signal_null_false_alarms_at_5pct_over_the_record_count` (1,900 no-edge price paths, the smoke signal's book, `price_path_nulls`; gbm and iid_resample each pass mc_standard's gate at 5%).
- Acceptance 11 (prep side): `test_acceptance_11_two_preps_give_the_same_selection_file`.
Still open (for the user): acceptance 1 (mc_standard audit caller map), 7 (permutation and panel_stock_resample refuse unequal weights - my decision, not approved; equal-weight identity tested at weights 1), 10 (smoke run needs MT5; the smoke spec covers one spec type, not four).

### User decisions 2026-11-18
- **Audit caller map (acceptance 1): update it.** Reran `mc_standard.audit.connection_scan` (sealed files skipped by the scan's own guard: 4 listed in `connection_not_read.json`, none opened) and rebuilt `AUDIT.md` with its template. 1,196 caller lines (was 924); the new ones are this and the generator build's comparison results, baseline hashes and routine wiring. The two hand-written counts in `audit/AUDIT_template.md` were updated to match (140 engine/routine lines, 879 others). mc_standard: 310 passed.
- **Weighted draws for permutation and panel_stock_resample (acceptance 7, S10): built.** Permutation: rows drawn one at a time without replacement, each with probability proportional to its weight among rows not yet drawn (`resample.draw_without_replacement`; INFERENCE: BRW's rule applied without replacement); a full-length path still uses every row once. Stock resampling: with unequal weights a shorter path takes its stretch of consecutive dates from a start drawn in proportion to the start date's weight, renormalised over starts that fit (as moving blocks; INFERENCE); without weights or with equal weights it starts at the first date as before, so equal weights still give the unweighted result exactly (edge case 15), at the cost of a jump between "equal" and "almost equal" weights. Tests: both track a volatility change; no repeated rows; first and second draws match the sequential rule. `refuse_unequal` removed (no user left).
- **Smoke runs on made-up data (acceptance 10):** see the report to the user; signal and eda_xs prep are hard-wired to FTMO MT5 quotes, so made-up data needs a quote source other than FTMO in prep.

### Constant series (found 2026-11-18 by the routine's score smoke prep)
A panel of bucketed answers with fixed shares on every date has the same cross-sectional mean every date. `diagnose`
fed it to the regime test and regime-switch's EM divided by zero (this path had only been run with a hand-made
selection before). `TrainData.series()` now leaves out a series that never changes; when none is left, the four
series tests (fat tails, clustering, regimes, long memory) are "not applicable" with that reason. The feature recheck
skips them too (it rechecks only features that were not "not applicable" on TRAIN). Test:
`test_a_panel_whose_mean_never_changes_has_no_time_series_feature`.

## 2026-11-21 - SPEC_ENGINE (backtest-routine) changes in the engine repo
- **E4:** `mc_generators/engine.py`: `MonteCarloEngine` (from the routine's lib/montecarlo.py, made generic: the
  price input's name is the caller's `price_key`), exported lazily as `mc_generators.MonteCarloEngine`. SKILL.md
  section 1 documents it; selection/SPEC.md's lib/montecarlo.py row points to it.
- **E3:** `MonteCarloEngine.realism`: per selected null, fitted with equal weights on all rows, `draws` generated
  series against the real ones through `mc_standard.realism.check_realism` (the tail SHAPE xi of block maxima
  decides, kurtosis shown; limits = the real data's own range of xi across equal stretches). Never a stop. The shape,
  not the tail index, is compared: a normal-like tail has xi <= 0 and no finite index, and comparing indexes made
  normal data against a normal null read "not matched" (seen in the first smoke rerun; check_realism's median also
  drops non-finite values). Second correction from the eda-xs smoke rerun: a full-length real shape (DOT -0.111) lay
  outside the range of its own quarter-length stretches (-0.211 to -0.128) - shape estimates from fewer maxima run
  lower - so full-length generated medians were judged against biased limits. Now each generated series is one
  stretch long (like for like) and the routine uses 8 stretches: a null whose tails truly match falls outside with
  probability 2 x 0.5^8 (0.8%); 0 of 60 normal series were flagged against a normal null. The smoke runs were rebuilt.
- Tests: `tests/test_engine.py` (10, incl. the moved record-count false-alarm test). mc_generators: 301 passed, 1
  skipped (was 291 + the 10 moved/new).
- **Part D (backtest/simulation removed):** `backtest/engine/batch.py` (moved unchanged with `MonteCarloResult` and
  `panel_from_returns`; its 14 tests moved to `backtest/engine/batch_test.py`); `mc_standard/audit/old_simulation/`
  (byte-identical copy, hashes = the audit baseline, `READ_ONLY.md`, `HASHES.json`, files read-only) loaded by
  `mc_standard/audit/old_code.py` under the old name in the audit's process only; adapters, structure_checks,
  run_audit, run_old_tests (`-p mc_standard.audit.old_code --import-mode=importlib`), build_report, doc_checks,
  compare_old point at it; `mc_standard/audit/conftest.py` keeps the copy's own tests out of mc_standard's suite;
  connection_scan classifies `MonteCarloEngine` / mc_generators lines and the moved batch file as not the old code.
  `backtest/simulation` and `build/lib/backtest/simulation` deleted; `import backtest.simulation` fails.
- Live references switched: `tfg_cell_12_mc.py` (ported to MonteCarloEngine; not run - its data is in the off-limits
  D: folder), `examples/_build.py` section 8 (rebuilt and executed top to bottom), skills 00/02/10 (10 rewritten),
  backtest_engine2/README.md, PROTOCOL.md, MC_DESIGN.md (historical note), prd.md, mc_standard/SKILL.md status.
  Notebooks (E2) got a note at the top, code unchanged: x049_btc_propagation, x049_btc_propagation_TEST, x101,
  pmm_strategy.ipynb, trend_following_gold.ipynb (markdown cell first); arhmm_oil_faithful/run_mc.py, x045 cell_09*,
  x049 cell_21/26, x101 cell_15 (comment block on top); x102/x103/x105 (MC_NOTE.md beside the provided alpha log, which
  stays as it is). signal_eval docs (MODULE_WALK.md, SPEC.md, BUILD_LOG.md, MONTE_CARLO_NOTES.md) are off-limits and
  left as they are.
- Engine (`backtest/`): 297 passed, 1 skipped (was 277: + 6 Swap.at_rollover tests, + 14 moved batch tests).
- **Found and fixed in mc_standard (2026-11-21, by the first smoke rerun's tail check):** `realism.tail_index` fitted
  the GEV on raw block maxima, and scipy's fit stalls on small numbers: hourly returns near 0.005 gave a shape of about
  0.77 (tail index ~1.3) for normal and t(3) data alike, and every stretch of the real data looked the same, so the
  check's limits were about 0.01 wide. `_gev_shape_and_se` now divides the maxima by their standard deviation first
  (the shape is scale-free); normal returns now show no finite index and t(3) about 3-4 at any scale. Nothing else
  called `tail_index` (SPEC_ENGINE 6b), so no saved result changes. Test:
  `test_tail_index_does_not_depend_on_the_size_of_the_numbers`. The smoke runs were rebuilt on the fixed code.
- `mc_standard/audit/conftest.py` keeps the old copy's tests out of mc_standard's suite; the audit caller map and
  AUDIT.md were regenerated (805 lines; 42 engine/routine lines, none importing `backtest.simulation`; template
  counts updated); `compare_old table` reproduces COMPARISON.md exactly (line endings aside) and still reports every
  old rerun matching the audit's saved counts; `old_code check`: 19 files match the audit baseline hashes.
