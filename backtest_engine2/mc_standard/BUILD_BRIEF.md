# Monte Carlo standard - build brief

Written 2026-11-09. Input to `/spec`; nothing here is approved. Every rule below comes from text fetched and read in this
session, except lines marked INFERENCE, which are my reasoning and need the user's call. No Monte Carlo code was read before
writing this, on purpose, so the standard is not shaped by what the code already does.

## What we're building

A written standard for how Monte Carlo is done in this project, derived from established sources, then an audit of the two
existing builds against it (`backtest/simulation/`, `backtest_engine2/signal_eval/simulation/`), then patches or rebuilds as the
user decides.

**Strategy-agnostic (user's requirement, 2026-11-09).** It works for any strategy or signal, like the rest of the engine. No
named strategy appears in defaults, thresholds, logic or acceptance criteria. Specific strategies may appear only as test
fixtures or worked examples.

**Room to grow (user's requirement, 2026-11-09).** The engine and the strategies keep getting more complex. Derivatives-pricing
methods are not out of scope: they can be built now or kept as reference for a bigger build (see section P). Interfaces should not
assume today's simple path models or estimators.

## Sources and how far each was read

| Source | Used for | Access |
|---|---|---|
| Morris, White, Crowther (2019), *Using simulation studies to evaluate statistical methods*, Stat. Med. 38(11) | Planning, seeds, performance measures, MC error, reporting | Read: sections 1 to 7.1 (arXiv v3) |
| Owen, *Monte Carlo theory, methods and examples* | MC error, probabilities, quantiles, failure modes, RNG, variance reduction | Read: 2.4, 2.5, 2.8, 3.2, 8.1, 8.2, start of 8.6. Other chapters only keyword-searched |
| Cont (2001), *Empirical properties of asset returns*, Quant. Finance 1 | What realistic returns look like, unreliable checks | Read: sections 1 to 6 and conclusion (author copy over plain http; the https certificate failed) |
| Politis, *The impact of bootstrap methods on time series analysis* (undated author copy, cites work up to 2002) | Block methods, failures, block size, non-stationarity | Read in full |
| Politis and White (2004), *Automatic block-length selection* | Block methods, block-size estimator | Read to section 3.3, pre-publication author copy dated Feb 2003 |
| Patton, Politis, White (2009), *Correction* | Corrects the above | Read in full |
| Hesterberg (2015), *What teachers should know about the bootstrap* | What the bootstrap can and cannot tell you, resample counts | Read: parts of 3 only |
| Sullivan, Timmermann, White (1999), *Data-snooping, technical trading rule performance, and the bootstrap* | Bootstrap applied to trading rules | Read: Appendix C and one passage of working paper dp303, not the journal version |
| Cameron and Miller (2015), *A practitioner's guide to cluster-robust inference* | Resampling whole units such as stocks | Read: pairs cluster bootstrap section; rest keyword-searched |
| Phipson and Smyth (2010), *Permutation p-values should never be zero* | Monte Carlo p-values | Read: abstract and keyword hits only |
| Koehler, Brown, Haneuse (2009), *On the assessment of Monte Carlo error* | Estimating MC error, choosing run count | Second-hand: a fetch tool's summary of the PMC page, with garbled equations. Check before relying on it |
| Glasserman (2003), *Monte Carlo Methods in Financial Engineering* | Bias, efficiency, streams, moment matching, QMC, VaR, heavy tails | User-supplied copy. Read: 1.1 to the start of Example 1.1.3, skipping ahead in 2.1, 4.2, 4.5 start, 4.7, 5.4, 5.6 start, one passage of 5.5, 9.1 start, 9.3 start. The rest is mapped from its contents only |
| Brock, Lakonishok, LeBaron (1992), *Simple technical trading rules*, J. Finance 47 | Running trading rules on simulated null series | Read: section III to the GARCH-M definition. The appendix was not read. Copy from a third-party site |
| MacKinnon (2007), *Bootstrap hypothesis testing*, Queen's WP 1127 | Bootstrap tests, Monte Carlo tests, block weaknesses | Read: section 2 opening and the block bootstrap passage |
| *Stopping rules for Monte Carlo methods: a review* (2025), arXiv 2510.22688 | Stopping a run early | Read selected passages: 2.5, 2.8, 3.7, the practical checklist, one numerical result. Preprint |
| Yuan and Shou, *A rigorous and versatile statistical test for correlations between stationary time series*, PLOS Biology (pbio.3002758) | Null tests for autocorrelated series | Read: abstract, keyword-selected paragraphs of the introduction and results. Proofs in S1 Text not read. Author list taken from XML; publication year not confirmed |
| Schreiber and Schmitz (1999 preprint), *Surrogate time series* | Rank tests, surrogate artefacts | Read: abstract and short passages only |

Licence: Owen's PDFs say "do not distribute or post electronically without author's permission", and Glasserman is a copyrighted
book. Do not commit them, publish them or upload them to a shared service without checking the terms. Local copies are only in this
session's scratchpad. Rules below paraphrase them.

## The standard, as extracted

### A. Plan before running

- **A1.** Write the plan before execution: Aims, Data-generating mechanisms, Estimands, Methods, Performance measures (ADEMP). A
  written plan is largely the methods section afterwards. [Morris 3, 6.1]
- **A2.** State whether the study is a proof of concept or tries to break the method. Both are legitimate; they answer different
  questions. [Morris 3.1]
- **A3.** A data-generating mechanism is either parametric or resampling. Parametric simulation can explore many mechanisms.
  Resampling typically explores one, the one implied by this dataset. [Morris 3.2]
- **A4.** Vary the factors that matter, usually sample size and the true effect including zero. Factorial is better than
  one-at-a-time where affordable. [Morris 3.2]
- **A5.** Include methods with known properties, so that a wrong result reveals a coding error. Build up from one repetition with
  checks. [Morris 4.2]

### B. Four traps when generating data [Morris 3.2]

- **B1.** Resampling answers questions about an infinite population shaped exactly like this dataset. Morris's example: a trial
  with a non-significant result still has a non-zero effect in its resampled world.
- **B2.** Repeating a simulation at one fixed parameter value is a frequentist exercise. It does not say how likely that value is.
- **B3.** Keep what the simulator knows separate from what the method being tested may know. INFERENCE: a generator fitted on data
  later used to judge the strategy, or on sealed dates, breaks this.
- **B4.** Forcing a sample to hit a target exactly, for example rescaling residuals to reach a chosen R-squared, has unintended
  side effects on other statistics.

### C. Random numbers

- **C1.** Set the seed once. Store the generator state at the start of each repetition and once at the end, so any failed
  repetition can be replayed and a run can be extended. [Morris 4.1]
- **C2.** Do not seed each repetition from consecutive outputs of the same stream. Morris shows repetitions then overlap. Owen
  describes the same kind of failure: simulated baseball games, seeded by consecutive outputs of a second generator, had the 15th
  batter hitting over 50% of the time in the first 25 teams, with batting averages near 0.250. [Morris 4.1; Owen 3.2]
- **C3.** In parallel runs, use a generator designed for independent streams. Consecutive integer seeds work only if the generator
  was designed for them. [Owen 3.2; Morris 4.1.1]
- **C4.** Check that no called routine resets the seed internally. Morris gives a test: compare the generator's state across two
  calls. [Morris 4.1.1]
- **C5.** Do not seed from the system clock. It destroys reproducibility. [Owen 3.2]

### D. Separate three kinds of error

- **D1.** Monte Carlo error comes from finite repetitions. It shrinks with more runs. [Morris 5.2; Owen 2]
- **D2.** More resamples reduce Monte Carlo variation but do not fundamentally change the bootstrap distribution, and that variation
  is much smaller than the variation from having one original sample. [Hesterberg 3.1]
- **D3.** A bootstrap distribution centres on the sample statistic, not the true value, so it informs spread and shape. It cannot
  by itself correct the centre. [Hesterberg 3.1]
- **D4.** Model error is separate. Most existing models fail to reproduce all the stylized facts at once. [Cont 8]

### E. Report simulation error on every number

- **E1.** Performance estimates are themselves estimates, so give each its Monte Carlo SE, and print no more digits than that SE
  justifies. [Morris 3.5, 6.2]
- **E2.** Formulas: bias `sqrt(var/n_sim)`; coverage, power, type I error and any pass rate `sqrt(p(1-p)/n_sim)`; empirical SE
  `EmpSE/sqrt(2(n_sim-1))`, which assumes normal estimates. [Morris Table 6]
- **E3.** Choose `n_sim` from the SE you need, and write the reason down. For an SE of 0.5 percentage points: 1,900 runs if p is
  95%, 10,000 at the worst case of p = 50%. [Morris 5.3]
- **E4.** A pass rate is a binomial proportion. Near 0 or 1 the normal interval misbehaves: with zero events it gives 0 to 0.
  Use exact or Agresti intervals; zero events in n gives about [0, 3/n] at 95%. Example: 0 failures in 200 runs still allows a
  failure rate up to 1.5%. [Owen 2.4]
- **E5.** Sample quantiles (VaR, percentile bands) need their own intervals, using the binomial order-statistic method. Their
  variance depends on the density near the quantile, so the `sigma/sqrt(n)` formula is wrong for them. [Owen 2.5]
- **E6.** For the Monte Carlo SE of a bootstrap quantile, bootstrap the replicates. Tail estimates are noticeably variable: 1,000
  resamples for rough work, 10,000 or more when accuracy matters, about 15,000 to get a 2.5% p-value within 10%. [Hesterberg 3.1, 3.6]
- **E7.** Monte Carlo p-values must never be zero. Add 1 to numerator and denominator. Estimating them naively understates them by
  about 1/m and can inflate type I error, which matters under multiple testing. [Phipson-Smyth abstract, 2; Hesterberg 3.6]
- **E8.** Count and investigate failed repetitions first. They are unlikely to be random, and even 1% missing can matter. Record
  them as missing with reasons. [Morris 4.2, 5.1]
- **E9.** Plot raw estimates before summarising. A method can be unbiased with almost no estimate near the truth. [Morris 5.1]

### F. When the normal-error shortcut fails

- **F1.** Infinite mean: the running average never settles. Infinite variance: it still converges, but `sqrt(n)` rate and CLT
  intervals are lost. Finite variance but infinite fourth moment: the CLT holds, but the sample variance is a slower, less reliable
  estimate. [Owen 2.8]
- **F2.** Monte Carlo cannot prove these moments exist; plots only hint. A well-behaved sample can miss a small region that matters.
  [Owen 2.8]
- **F3.** Ratios can have infinite means when the denominator can get near zero. [Owen 2.8] INFERENCE: this applies to Sharpe-like
  and Calmar-like metrics on paths with near-zero volatility or drawdown, so check them individually.
- **F4.** Block bootstrap of a mean is consistent essentially only when the limit is Gaussian. [Politis 2.2]
- **F5.** The bootstrap fails altogether for the sampling distribution of `max(x)`, and is poor for the median of small samples.
  [Hesterberg 3] INFERENCE: treat worst-case statistics such as worst-path drawdown with suspicion until tested.

### G. Resampling dependent data

- **G1.** Plain iid resampling or shuffling destroys dependence and gives invalid standard errors when data are dependent.
  [Politis 2]
- **G2.** Block methods assume stationary, weakly dependent data. "Stationary bootstrap" means its output is stationary, not that it
  handles non-stationary input. Mild non-stationarity does not break them; seasonal and local cases need their own designs. [Politis 2.2, 2.3]
- **G3.** Methods: moving block (Kunsch 1989; Liu and Singh 1992), circular, stationary with geometric lengths. [Politis 2.2;
  Politis-White 3.1]
- **G4.** Asymptotically, circular has lower error than stationary: efficiency ratio 0.76. Use the correction. The 2004 paper's
  bound and Tables 1-4 are superseded. The stationary method is less sensitive to a wrong block size. [Patton et al.; Politis-White 3.1]
- **G5.** Block size controls a bias-variance trade-off: bias about 1/b, variance about b/N. Optimal size grows as N^(1/3). So a
  fixed length does not carry across datasets. [Politis-White 3.1, 3.2]
- **G6.** Use the Politis-White estimator with the corrected constant `D_SB = 2 g^2(0)`. [Patton et al.]
- **G7.** The estimated block size is itself noisy: spread of estimate/true from 0.24 up to 0.94 in the corrected tables. Fixing a
  value in advance and showing sensitivity is established practice: Sullivan et al. chose mean length 10 a priori and reported 2, 10
  and 100. [Patton et al. Table 2; Sullivan App. C]
- **G8.** Seasonal data: use block length in multiples of the period, sampled from aligned starts. [Politis 2.3]

### H. Resampling across units such as stocks

- **H1.** Resample whole units, never individual observations. Some units will appear several times and others not at all.
  [Cameron-Miller, pairs cluster bootstrap]
- **H2.** With few units, standard cluster inference over-rejects and the pairs bootstrap has pitfalls. [Cameron-Miller VI]
- **H3.** INFERENCE: whole-stock resampling keeps each stock's history but treats stocks as independent. Shocks hitting all stocks
  on the same date are not treated as a source of variation, so bands from stock resampling alone may be too narrow. Cameron-Miller
  discuss within-firm and across-firm correlation; the fit to our setting is unverified.

### I. Checking generated data is realistic

- **I1.** Cont's list is the checklist for returns: no linear autocorrelation (beyond very short scales), heavy tails, gain/loss
  asymmetry, aggregational Gaussianity, intermittency, volatility clustering, conditional heavy tails, slowly decaying
  autocorrelation of absolute returns, leverage effect, volume/volatility correlation, time-scale asymmetry. [Cont 2]
- **I2.** These are qualitative and may not be precise enough to tell parametric models apart, so passing is necessary, not proof.
  [Cont 1, 8]
- **I3.** Kurtosis is a weak check: tail indices are often near 4, so the fourth moment is not numerically stable. Even a known
  4-degree Student t shows large swings as the sample grows. [Cont 4.1, 5.3]
- **I4.** Autocorrelation of squared returns is also unreliable under heavy tails: confidence bands widen and convergence slows.
  Volatility correlations depend on the model, whereas correlations of absolute returns are directly computable. [Cont 5.2, 5.3]
- **I5.** Returns change shape with time scale, so check at the scale the strategy uses. [Cont 2]
- **I6.** Normal or Gaussian-based simulation cannot match these facts on its own. Cont's tail evidence excludes the normal. [Cont 2]
- **I7.** Stationarity and ergodicity are assumptions behind any comparison with history and may be hard to verify. [Cont 3.1, 3.2]
- **I8.** INFERENCE: Cont's facts describe asset returns. They do not apply directly to rank scores or bucketed answers, so each data
  type needs its own realism checks.

### J. Variance reduction and comparing methods

- **J1.** Compare methods on the same simulated data. Monte Carlo error then affects them alike. [Morris 4.3, 5.4]
- **J2.** Common random numbers help only if outputs correlate positively, which is not guaranteed, and only while the simulations
  stay synchronized. [Owen 8.6, 3.2]
- **J3.** Antithetic sampling can do anything from an exact answer to doubling the variance. It helps odd-shaped functions and hurts
  even ones. Monotonicity is a guarantee of some benefit, not of much. [Owen 8.2]
- **J4.** Antithetic pairs are dependent, so analyse them as n/2 pair averages. Treating them as n independent values gets the error
  wrong. [Owen 8.2]
- **J5.** Judge a variance reduction by efficiency, including run cost and programming time, not variance alone. Some methods raise
  variance in unfavourable cases. [Owen 8.1]

### K. Reporting

- **K1.** Report in ADEMP order, with `n_sim` and how it was chosen, and any dependence among simulated datasets. [Morris 6.1]
- **K2.** Place competing methods side by side. Show Monte Carlo SEs. Publish the code. [Morris Table 1, 6.2]

### L. What running a strategy on simulated paths can establish

- **L1.** There is peer-reviewed precedent. Brock et al. fit null models (random walk, AR(1), GARCH-M, EGARCH) to the real series,
  resample the residuals, build new series, apply the trading rules and compare the real result with the simulated distribution.
  They used 500 replications. [BLL III]
- **L2.** The question that answers is narrow: could this null model produce the rule's result? They also call it a specification
  test of the models. [BLL III]
- **L3.** Its limits, stated by the authors: it covers only the volatility forms chosen, and with GARCH-type models it goes beyond
  what bootstrap theory had proved. Sullivan et al. add that it gave no comprehensive test across all rules tried. [BLL III fn 14-15; Sullivan intro]
- **L4.** A second established use is risk: simulate market scenarios from a stated model and map them to the distribution of
  portfolio losses. The standard setup assumes fixed portfolio composition and looks at the net loss over the horizon. [Glasserman 9.1.1]
- **L5.** Lead only, not established: one preprint reports GANs that reproduce stylized facts yet produce extreme, implausible
  results in a momentum backtest. If it holds, passing realism checks does not make a generator fit for strategy testing. [arXiv 2601.12990, single index, intro only]
- **L6.** INFERENCE: nothing read supports treating the spread of a strategy's metrics across generated paths as a forecast or as
  evidence of an edge. The defensible reading is conditional: "if the market behaved like generator G, this metric would be
  distributed like this". Outputs should say so and name G.
- **L7.** INFERENCE: for a strategy that fits parameters, it is unclear whether each path should re-run the fitting. No source read
  addresses this; it decides what the distribution means.

### M. Null tests

- **M1.** Bootstrap samples should satisfy the null hypothesis where possible. If they do not, the bootstrap statistics cannot be
  calculated in quite the same way as the real one. [MacKinnon 2]
- **M2.** A Monte Carlo test is exact only if the statistic is pivotal and alpha(B+1) is an integer. Example: B = 999 at 1% rejects
  when the real statistic is among the 10 largest. Small B loses power and depends on the random numbers: at p = .05 the SE of p is
  0.0219 for B = 99, 0.0069 for B = 999, 0.0022 for B = 9,999. Going below 999 looks dangerous when run cost allows more. [MacKinnon 2]
- **M3.** Shuffling autocorrelated series destroys the autocorrelation. Random correlations come out artificially weak, so false
  positives rise. [Yuan-Shou intro]
- **M4.** Surrogate methods each have conditions. Random-phase needs a stationary Gaussian process. In one benchmark, every surrogate
  method tested except one failed in at least one stationary system, including stationary block bootstrap and cyclic permutation. [Yuan-Shou intro, results]
- **M5.** The truncated time-shift test: shift one series against the other, count shifted correlations at least as strong as the
  real one (B), and use `u = B/(r+1)` with truncation radius r. If the shifted series is stationary and the null is independence,
  then `P(u <= alpha) <= alpha`. It works with any statistic and is conservative. The naive `B/(2r+1)` can overstate significance up
  to twofold, and common variants by more. Deterministic trends need detrending first. [Yuan-Shou results]
- **M6.** Use rank-based significance, not "number of sigmas outside the error bar", which assumes a Gaussian distribution.
  [Schreiber-Schmitz 3]
- **M7.** Wrap-around surrogates can create spurious rejections when a series' start and end do not match. [Schreiber-Schmitz 4.5]
- **M8.** Block bootstrap has two unavoidable problems: dependence breaks at each join, and long blocks make samples look too much
  like the original. Finite-sample properties are generally not very good. [MacKinnon, block bootstrap]
- **M9.** Multiple tests invalidate ordinary p-values. [MacKinnon 6, opening; Sullivan intro]
- **M10.** INFERENCE: time-shift nulls test independence of whole series. In a panel, a persistent stock trait can keep signal and
  answer aligned through a shift, so a high null score may not mean the score is luck. The panel case is not covered by what was
  read. Any null we adopt must first pass a simulation study on data with a known answer (A5), including persistent signals with zero
  true effect. A stock-relabel null has no source yet and must pass the same test.

### N. Stopping a run early

- **N1.** Continuous monitoring is vulnerable to early underestimates of variance and premature stopping, and the resulting loss of
  coverage is documented. [Stopping review 3.7, checklist step 4]
- **N2.** A two-stage design avoids this: a pilot sets the run length, and a separate independent sample produces the estimate, at
  the cost of extra runs. Glasserman describes the same two-stage idea for ordinary Monte Carlo. [Stopping review 2.8; Glasserman 5.5]
- **N3.** Rules that stop when a running estimate stops moving are risky. Glasserman shows a QMC running average plateau far from the
  true value, with the true value not crossed until much later. [Glasserman 5.5]
- **N4.** No universal pilot size exists. A bigger pilot can help under moderate skew: lognormal variance 1 went from 93.3% coverage
  with pilot 20 to 98.7% with pilot 1,000. It does not always help: at variance 4, coverage stayed near 84% whatever the pilot. [Stopping review 2.5, numerical section]
- **N5.** With only finite mean and variance known, uniformly valid fixed-width guarantees are impossible in general. They also remain
  limited under dependence that cannot be characterized. [Stopping review, checklist steps 3, 5]
- **N6.** Pass rates are bounded, so Hoeffding-type bounds give a fixed run length in advance with no stopping rule. They are
  distribution-free but conservative. [Stopping review, checklist step 3]
- **N7.** For a yes/no test, stopping is safer when the decision cannot plausibly change. With B = 19 and at least 5 exceedances, the
  test will not reject at 5%. [MacKinnon 2, Davidson-MacKinnon procedure]
- **N8.** INFERENCE: a fixed run length chosen from a pilot is the safe default. Any adaptive rule must report coverage from a simulation
  study of that rule. A rule keyed to one metric gives no assurance for the others.

### O. Further rules from Glasserman

- **O1.** Compare unbiased estimators on variance per replication times expected computing time per replication. This does not change
  if replications are bundled. [1.1.3]
- **O2.** Reducing variance is pointless if the run converges faster to a wrong value. Some bias does not shrink with more
  replications: model discretization, payoff discretization, and nonlinear functions of means. [1.1.3]
- **O3.** A maximum read from discrete dates almost surely underestimates the continuous maximum. [1.1.3, Example 1.1.2] INFERENCE: drawdown
  or stop-loss evaluated on coarse paths may be understated, so the path frequency must match what the strategy reacts to.
- **O4.** Arbitrary seeds can produce overlapping subsequences. Careful stream splitting is essential in parallel runs. To compare
  settings, reuse random numbers for the same purpose, for example one dedicated subsequence per asset. [2.1.3]
- **O5.** Antithetics: reduces variance only if paired outputs have negative covariance. Monotone mappings suffice, though these are
  rarely exact. The confidence interval uses pair averages. It rarely gives much reduction, and harm is possible but not common. [4.2, 4.7]
- **O6.** Moment matching changes the law of the simulated process and typically adds bias of order 1/n. It also makes observations
  dependent, which complicates error estimates. One fix is k independent batches, each matched separately. Scaling increments preserves
  independent increments where scaling levels does not. [4.5] This refines B4.
- **O7.** Plain QMC lacks a simple error estimate. Randomized QMC run as independent replications gives valid intervals. Sobol is
  reported as the most effective QMC for finance, and early coordinates should go to the most important randomness. [5.4, 5.6]
- **O8.** VaR is a quantile. Its CLT depends on the density at that quantile. Interpolating the empirical distribution generally improves
  the estimate. VaR is not always subadditive, whereas the conditional excess avoids that problem. [9.1]
- **O9.** Pure historical simulation has gaps in the tails. Fitting or smoothing the tail avoids that artefact. [9.1.2]
- **O10.** Risk uses the real-world probability measure, while pricing uses risk-neutral. Historical data bears directly on the former.
  [9.1.1] Each generator must declare which it represents.
- **O11.** Kurtosis is an incomplete tail measure. A normal mixture can reach arbitrarily high kurtosis without genuine heavy tails.
  Finite data cannot settle questions about extremes. [9.3.1] This supports I3. Sources differ on the tail index: Cont reports about 2-5,
  Glasserman 3-7, so do not hard-code a target.

### P. Reference tier for a bigger build

These come from Glasserman's table of contents and have not been read. They are not rules yet. Read the chapter before building from it.

| Area | Where | Possible use later |
|---|---|---|
| Path models: jumps, square-root diffusions, Gaussian short rates, forward rates | Ch 3 | New generators, more asset classes |
| Control variates, stratification, Latin hypercube, importance sampling | Ch 4 | Faster runs, rare losses |
| Discretization, barrier and extreme interpolation | Ch 6 | Path-dependent strategies, intraday stops |
| Sensitivities: finite difference, pathwise, likelihood ratio | Ch 7 | Greeks, parameter sensitivity of a strategy |
| American options | Ch 8 | Optional exercise, including early-exit decisions |
| Delta-gamma risk, heavy-tail risk, credit | Ch 9 | Options books, tail and credit risk |

INFERENCE on what this asks of the design: a generator should declare its probability measure, time step and discretization. An estimator
should declare its known bias. New models should then plug in without changing how results are scored or reported.

## Where this contradicts what we've been saying

- **My chat answer** said the pass rate from reshuffling time mostly restates the score. D3 and B1 support this: draws centre on the
  sample. The exact pass-rate claim is still INFERENCE until simulated.
- **The pasted chat** recommends checking kurtosis and autocorrelation of squared returns. I3 and I4 say both are unreliable under
  heavy tails. Absolute returns and tail estimates with intervals are better supported. It also implies block bootstrap has few
  assumptions; G2 and B1 list several.
- **`MONTE_CARLO_NOTES.md`** fixes block length at 12 Fridays. For a strategy-agnostic build that cannot be built in: G5 says length
  should scale with the data, and project rules forbid hidden defaults. Fixing a length in advance for one study remains legitimate
  under G7, as an explicit argument with sensitivity shown.

## Questions the audit must answer (for both builds)

Not answered yet, because no Monte Carlo code has been read.

1. Does every run declare ADEMP, or can the plan be reconstructed? (A1)
2. Is the seed set once, with state stored per repetition and real independent streams? (C1-C5)
3. Does every reported number carry a Monte Carlo SE? Do pass rates, quantiles and p-values use the right formula? (E2-E7)
4. Are failed repetitions counted and reported? (E8)
5. Do metric distributions handle ratios and worst-case statistics? (F3, F5)
6. Are block length and method explicit, and is the corrected constant used if automatic? (G4-G7)
7. Are antithetic paths analysed as pairs? (J4)
8. Do any generators force a sample to hit target moments? (B4)
9. Does the validator rely on kurtosis or squared-return autocorrelation, or test the wrong time scale? (I3-I5)
10. Are generators fitted on data the strategy is then judged on, or on sealed dates? (B3)
11. Are there methods with known answers in the tests? (A5)
12. Is anything specific to one strategy built into defaults, thresholds or logic? (Strategy-agnostic requirement)
13. Do outputs say which generator they are conditional on, and avoid reading as a forecast? (L6)
14. Does every null satisfy the null it claims, and was it tested on known-answer data? (M1, M10)
15. Does any stopping rule monitor a running SE, and was its coverage tested? (N1, N8)
16. Is a matched-moment run's error estimated correctly? (O6)
17. Does each generator declare its probability measure and time step? (O3, O10)
18. Can a new path model or estimator be added without changing scoring and reporting? (Room-to-grow requirement)

## Decisions for /spec

- **What a "strategy check" estimates.** The sources support resampling for spread and shape. Must the output be a band around the
  observed number rather than a pass rate that reads like a probability the edge is real?
- **What gets resampled.** Sullivan et al. resample the rule's returns. Brock et al. and, per the notes, the engine re-run the strategy
  on generated series. These are different data-generating mechanisms, so the standard must say which applies when.
- **Purpose of generated-path runs.** Null test, stated-model risk distribution, or both? See L1-L6.
- **Null tests versus spread estimates.** Are they one module or two, and which nulls qualify after a known-answer test? See M10.
- **Run length.** Fixed from a pilot, or adaptive with a tested rule? See N8.
- **Pricing methods.** Which of section P, if any, gets built now, and which stay reference?
- **Shared standard or shared code.** One standard with two builds, or a common library? Engine files are currently off limits to
  signal_eval, so this needs a call.
- **Which sealed or spent data may be used.** Project rules stay in force.

## Not checked (flagged, not assumed)

- **Glasserman chapters beyond those listed:** see section P. The book targets pricing and risk. Its index has no strategy backtesting
  entry in what was searched, and a keyword search found no block-bootstrap or backtest methods.
- **Primary papers not obtained:** Politis and Romano (1994); Kunsch (1989), behind a stub page; Bollerslev (1986), the working-paper
  file holds only a cover page; Engle (2001), blocked. Block methods are described here through Politis, Politis-White and MacKinnon.
  GARCH appears only through Cont, Brock et al. and Glasserman, with no primary source.
- **Hall and Wilson (1991), guidelines for bootstrap tests:** the hosted copy returned 404. M1 rests on MacKinnon instead. A search summary
  says a later paper disputes the first guideline, which was not read.
- **Bailey et al., *The probability of backtest overfitting*:** the download was blocked. It may bear on section L.
- **Evidence for reading strategy metrics across generated paths as evidence of an edge:** I found none, but the search was limited to a few
  queries. Absence here does not prove none exists. Preprints arXiv 2209.04895, 2007.04838 and 1811.06766 remain unread.
- **Stopping rules cited through a review:** Singham (2014), Chow and Robbins, and Glynn and Whitt (1992) were not read directly. The review
  is a preprint. Its section on multiple outputs was not read.
- **Null tests on panels:** nothing read covers time-shift or relabel nulls for stock-by-date panels. The time-shift proof itself was not read.
- **Quasi-Monte Carlo:** Owen's QMC book was not fetched. QMC here rests on parts of Glasserman 5, a book from 2003, so later results are unchecked.
- **Multi-asset blocks:** keeping dates aligned across assets while resampling is not covered by what was read.
- **Owen chapters 4, 5, 6, 9, 10:** not read beyond keyword search. Jump, heavy-tail and copula generation methods are untested against
  any source.
- **Koehler's survey count:** one route reports 8 of 223 articles, another 8 of 323. Not cited here.
- **Citation pages:** Politis-White and Sullivan were read from pre-publication versions. Check against published text before quoting
  page numbers.

## Source locations (fetched 2026-11-09)

- Morris et al.: https://arxiv.org/abs/1712.03198 (open access published version: PMC6492164)
- Owen: https://artowen.su.domains/mc/
- Cont: http://rama.cont.perso.math.cnrs.fr/pdf/empirical.pdf
- Politis review: https://mathweb.ucsd.edu/~politis/impactBOOT.pdf
- Politis-White: https://mathweb.ucsd.edu/~politis/SBblock-revER.pdf
- Patton, Politis, White: https://public.econ.duke.edu/~ap172/Patton_Politis_White_2009.pdf
- Hesterberg: https://arxiv.org/abs/1411.5279
- Sullivan et al.: https://www.fmg.ac.uk/sites/default/files/2020-11/dp303.pdf
- Cameron-Miller: https://cameron.econ.ucdavis.edu/research/Cameron_Miller_JHR_2015_February.pdf
- Phipson-Smyth: https://arxiv.org/abs/1603.05766
- Koehler et al.: https://pmc.ncbi.nlm.nih.gov/articles/PMC3337209/
- Glasserman: https://link.springer.com/book/10.1007/978-0-387-21617-1 (read from a user-supplied copy)
- Brock et al.: https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1992.tb04681.x (read from http://technicalanalysis.org.uk/support-and-resistance/BrockLakonishokLeBaron1992.pdf)
- MacKinnon: https://ageconsearch.umn.edu/record/273603/files/qed_wp_1127.pdf
- Stopping rules review: https://arxiv.org/abs/2510.22688
- Yuan and Shou: https://journals.plos.org/plosbiology/article?id=10.1371/journal.pbio.3002758
- Schreiber and Schmitz: https://arxiv.org/abs/chao-dyn/9909037
- Generator preprint (lead only): https://arxiv.org/abs/2601.12990
