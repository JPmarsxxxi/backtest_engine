# Generator brief: what the sources say

Written 2026-11-13 and updated 2026-11-14 with the primary papers (see "Added 2026-11-14"), for the generator rebuild. It is extracted from the source text, not from memory: every rule cites where it was read. Lines marked **INFERENCE** are reasoning from those sources, not sourced fact. `SPEC.md` (this folder) cites these rule IDs.

This brief adds to `mc_standard/BUILD_BRIEF.md` and does not repeat it. Rules from there that bind every generator are listed in section 0. The local source copies are in session scratchpads and are not committed. Glasserman is a copyrighted book, and Owen's chapters say not to redistribute, so the rules below paraphrase them.

## Sources and how far each was read

| Source | Used for | Access |
|---|---|---|
| Glasserman (2003), *Monte Carlo Methods in Financial Engineering* | Path models, exactness, multi-asset, heavy tails, discretization | User-supplied copy. Read: ch. 3 intro; 3.1.1 to the random-walk construction; 3.1.2 opening; 3.2 opening, 3.2.1, 3.2.3 opening; 3.4 opening; 3.5 opening, 3.5.1 (keyword passages after the model), 3.5.2 opening and the stable-law passage; 2.3.3 keyword passages on Cholesky and the semidefinite case; 6.1.1, 6.1.2 opening; 9.3.1 |
| Owen, *Monte Carlo theory, methods and examples*, ch. 6 (processes) | SDE discretization, strong and weak order | Author PDF. Keyword passages from 6.5 only |
| Cont (2001), *Empirical properties of asset returns* | What a realistic return series shows | Re-read this session: section 2 (all 11 facts) and keyword passages on GARCH, ergodicity and multifractals |
| Ratliff-Crain, Van Oort, Bagrow, Koehler, Tivnan (arXiv 2311.07738v2, 2024), *Revisiting Cont's stylized facts* | Which facts hold for which data | Preprint. Read: abstract, introduction, section 5 discussion |
| Brock, Lakonishok, LeBaron (1992), J. Finance 47 | Fitted null models for trading rules | Read: section III with footnotes 13-19, Table V |
| Engle (2001), *GARCH 101*, J. Econ. Perspectives 15(4) 157-168 | GARCH(1,1) form, constraints, fat residuals, asymmetry | Downloaded this session (copy hosted by the University of Houston). Read: pages 159-165 |
| Engle and Sheppard (2001), NBER WP 8554, *Theoretical and empirical properties of DCC multivariate GARCH* | Time-varying correlation across assets | Downloaded this session from nber.org. Read: abstract, section 2, section 5 opening, section 7 Monte Carlo passage |
| Schreiber and Schmitz (1999 preprint), *Surrogate time series* | Typical vs constrained realisations; AAFT/IAAFT; end effects | Read: 3.1, 4.1-4.3, the end-point passage, the accuracy passage in section 6 |
| Zhang et al. (arXiv 2601.12990, 2026), *Beyond visual realism* | Generators that pass realism checks yet fail in backtests | Preprint, 5 pages, read in full |
| Audit of the old builds (`mc_standard/AUDIT.md`) | What the 11 old generators actually do | This project's own measured results, 2026-11-10 to 11 |

**Added 2026-11-14** (user-supplied copies in `C:\Users\User\Downloads\needed papers`, others downloaded; text extracted, scanned pages read by OCR):

| Source | Used for | Access |
|---|---|---|
| Bollerslev (1986), *Generalized autoregressive conditional heteroskedasticity*, J. Econometrics 31, 307-327 | GARCH definition, constraints, stationarity, moments, start-up, ML fit | User-supplied. Read in full (sections 1-7, appendix) |
| Bollerslev and Wooldridge (1992), *Quasi-maximum likelihood estimation and inference in dynamic models with time-varying covariances*, Econometric Reviews 11 | Fitting when returns are not normal; standard errors; small-sample bias | User-supplied working-paper copy (49 pp). Read: abstract, section 1, section 2 regularity passage, section 4 |
| Engle (2002), *Dynamic conditional correlation*, JBES 20(3), 339-350 | DCC model, two-step fit, known-answer design, fitted values | User-supplied scan, OCR. Read in full |
| Glosten, Jagannathan, Runkle (1993), J. Finance 48(5), 1779-1801 | The GJR asymmetry term | Course-hosted copy (faculty.washington.edu). Read: abstract, model section, Table III, estimation passage, conclusion |
| Lange, Little, Taylor (1989), *Robust statistical modeling using the t distribution*, JASA 84, 881-896 | Fitting the multivariate t, including its degrees of freedom | User-supplied. Read: sections 1-2.1, Appendix A.1 |
| Press (1967), *A compound events model for security prices*, J. Business 40, 317-335 | Normal jumps in log returns: model, fitting, how unstable the fit is | User-supplied scan, OCR. Read in full |
| Merton (1980), *On estimating the expected return on the market*, NBER WP 444 (J. Financial Econ. 8) | How well drift and volatility can be estimated | nber.org. Read: Appendix A, the observation-interval passage of section IV |
| Wiese, Knobloch, Korn, Kretschmer (2020), *Quant GANs: deep generation of financial time series*, arXiv 1907.06673 | The user's QuantGAN repo (learned generator) | arXiv. Read: abstract, introduction, 5.2-5.3, Remark 6.1, 7.4.3, section 8 |
| Merton (1976), *Option pricing when underlying stock returns are discontinuous*, J. Financial Econ. 3, 125-144 | The jump-diffusion as Merton wrote it: real-world drift, exact solution, jumps across stocks | User-supplied. Read: sections 1-3, the lognormal special case, the mis-specification passage |
| Course chapter 18, *GARCH models* (faculty.washington.edu/ezivot/econ589; author not shown on the copy) | One worked burn-in example only | Course copy. Read: the burn-in passage only |

**Still not obtained, so nothing below rests on them:**
- Barone-Adesi, Giannopoulos and Vosper (1999), filtered historical simulation. The download hit a JavaScript wall.
- Nelson (1991), EGARCH, known only through Brock et al. and GJR's use of it.
- Hamilton (1989), regime switching. Not attempted.
- Heston (1993), known only through Glasserman 3.4.
- Any source on exact simulation of Heston's price.
- No source gives a rule for GARCH burn-in length. V8 records what the sources do say.

## 0. Rules already in force (from `mc_standard`)

Every generator must still meet these. They are enforced by `mc_standard`'s checks and are not re-derived here:

- **Seeds and streams:** one master seed, and streams designed for independence (C1-C5). A generator draws only from the `rng` it is handed and never seeds itself.
- **The card:** every generator carries a `GeneratorCard` declaring measure, time step, discretization, what it keeps and breaks, known bias and learning window (O3, O10, L6). Risk-neutral generators may not be used in a luck test or what-if risk.
- **No sealed dates,** not even to fit or to check realism (Q6, B3).
- **No forcing a sample to hit target moments** (B4, O6).
- **Realism:** use Cont's list as a checklist, at the strategy's own time scale (I1-I8). Kurtosis and squared-return autocorrelation alone are not enough (I3, I4). Passing realism is necessary, not proof (I2).
- **Resampling:** plain i.i.d. resampling destroys dependence (G1). Block methods assume stationary, weakly dependent data, and their block length comes from Politis-White with sensitivity checks (G2-G8). Panels are resampled by whole units (H1-H3).
- **Reading results:** a result is conditional on the generator and is not a forecast (L1-L7). A maximum read from discrete dates understates the continuous one (O3).

## P. Path models

- **P1. What "exact" means.** A method is exact when the joint distribution of the simulated values equals the continuous-time process's on the simulation grid. That is possible only for tractable models; the rest need discretization. [G ch. 3 intro]
- **P2. Exact only on the grid.** Exact recursions are exact at grid points only. No deterministic interpolation between grid points gives the right joint law. An Euler step with time-varying coefficients has error even at the grid points, because the increments' mean and variance come out wrong. [G 3.1.1]
- **P3. Multi-asset Brownian motion.** `BM(mu, Sigma)` is built as `mu t + B W(t)` with `B B' = Sigma`, and its law depends on `B` only through `B B'`. Sigma may be positive semidefinite. [G 3.1.2]
- **P4. GBM's drift is ambiguous.** "`dS/S = mu dt + sigma dW`" gives `d log S = (mu - sigma^2/2) dt + sigma dW`, so "mu" means different things in two common ways of writing the model. Under the second, `E[S(t)] = e^{mu t} S(0)`, while each path grows at `mu - sigma^2/2` and goes to zero when that is negative, even as the mean grows. The exact recursion is `S_{i+1} = S_i exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z)`. [G 3.2, 3.2.1]
  - **INFERENCE:** a card or fit that says only "drift" is ambiguous. The generator must state which drift it means, log or arithmetic.
- **P5. Multi-asset GBM.** `Sigma_ij = sigma_i sigma_j rho_ij`. Simulate with `A A' = Sigma` (Cholesky) and use `mu_i - sigma_i^2/2` for each asset. This is exact at grid dates. [G 3.2.3]
- **P6. Singular covariance.** Cholesky needs a positive-definite matrix. On a semidefinite one it is "extremely sensitive to round-off error". Reduce to a full-rank subvector, or factor by eigenvectors (principal components). Singular covariances arise from factor models. [G 2.3.3]
  - **INFERENCE:** with more assets than dates, as on a 250 × 200 panel, the sample covariance is singular. The generator must detect that and use a stated route, never a silent jitter.
- **P7. Square-root diffusion and Heston.**
  - `dr = alpha(b - r) dt + sigma sqrt(r) dW` never goes negative when `r(0) > 0`, and stays strictly positive if `2 alpha b >= sigma^2`.
  - Heston's stochastic volatility uses that process for the variance `V`, with a price Brownian motion correlated to the variance's.
  - Euler can go negative and needs a positive-part fix. Sampling the exact transition law avoids that "along with any other discretization error". [G 3.4]
  - Exact joint simulation of Heston's price was not read, so a Heston generator would need a stated discretization and its error measured (P10).
- **P8. Jumps.**
  - Jumps make log returns leptokurtic. [G 3.5]
  - Merton's jump-diffusion is `dS/S(t-) = mu dt + sigma dW + dJ`, with compound Poisson `J` and positive multiplicative jump sizes, so the price stays positive.
  - It is exact at fixed dates by drawing a Poisson count of jumps per step.
  - The compensated drift `E[Y] - 1` belongs to the risk-neutral form; a real-world drift is a separate, stated choice. [G 3.5.1]
  - **Merton's own statement** [Merton 1976, sec. 2]:
    - Real-world form: `dS/S = (alpha - lambda k) dt + sigma dZ + dq`.
      - `alpha` is the instantaneous *expected* return.
      - `k = E(Y - 1)`.
      - `q` is a Poisson process with rate `lambda`, independent of `Z`.
    - The `- lambda k` term is in the real-world model too. It makes the unanticipated part a martingale, so `alpha` stays the expected return. [eq. 2]
    - Exact at fixed dates: `S(t)/S = exp[(alpha - sigma^2/2 - lambda k) t + sigma Z(t)] Y(n)`, with `n ~ Poisson(lambda t)` and `Y(n)` the product of `n` i.i.d. jumps. [eq. 3]
    - With lognormal `Y`, the result is lognormal with a Poisson-distributed variance, "similar to those used by Press (1967)". [eq. 3 passage]
    - `Y >= 0` keeps the price positive. [sec. 2]
    - Jumps are taken as firm-specific, so uncorrelated with the market. Merton: "there have been no empirical studies of the correlation between the jump component of stocks' returns and the market return". [sec. 3]
    - The alternative derivation assumes jumps are "contemporaneously independent" across stocks. That can be weakened to dependence within groups such as an industry. [sec. 3, fn. 15]
    - A model fitted without jumps cannot be fixed by raising its variance: "there is no finite variance rate that could have been used in the formula to 'protect' the writer against the losses from a jump". [sec. 3]
  - **INFERENCE:**
    - The `merton_jump` card states which drift it holds: `alpha` (expected return, compensated as in eq. 2), or the log drift `alpha - sigma^2/2 - lambda k`.
    - For several assets, jumps are either independent per asset (Merton's untested hypothesis) or shared (Press III's market-wide jumps). That is an explicit argument with no default.
- **P9. Lévy models have no volatility clustering.**
  - Lévy processes have stationary independent increments.
  - Pure-jump ones (variance gamma, NIG, stable) can be simulated only as increments on a fixed grid.
  - Stable laws with index below 2 have infinite variance, and "may be too heavy for market data". [G 3.5.2]
  - **INFERENCE:** GBM, Merton and every Lévy model give i.i.d. log returns on a grid, so none can show volatility clustering (Cont fact 6). Among the chapter 3 equity models, only Heston makes volatility move over time.
- **P10. Discretization error is a separate budget.**
  - Euler-Maruyama has strong order 1/2 and weak order 1. Milstein has strong order 1 but the same weak order, and Euler is "usually preferred" for its simplicity. [Owen 6.5; G 6.1.2]
  - Weak error compares distributions and is the measure that matters for pricing. [G 6.1.2]
  - Step bias shrinks with steps while Monte Carlo error shrinks with repetitions, so the two must be budgeted separately. [Owen 6.5]
  - **INFERENCE:** a strategy reads the whole path, so error must be measured on the strategy's own statistic (for example drawdown) by halving the step, not on one-step moments alone.
- **P11. Fitting GBM: drift is nearly unknowable, volatility is not.**
  - With constant drift and variance, the sample mean of log returns is unbiased for the log drift, and its variance is `sigma^2 / h`, where `h` is the total calendar length of the data. It "depends only upon the total length of the observation period ... and not upon the number of observations". [Merton 1980, App. A, eqs. A.2-A.3]
  - The variance estimator's accuracy depends on the number of observations, so finer sampling helps it. A variance estimator that ignores the mean has trivial bias at daily or monthly steps. [Merton 1980, App. A, A.4-A.5 and the worked example]
  - Very short intervals add a different error (the true time between trades is unknown), which "will swamp the benefit" long before the continuous limit. [Merton 1980, App. A]
  - Expected returns taken "directly from the sample will be subject to so much error as to be almost useless". [Merton 1980, App. A]
  - In the multivariate jump model, the parameters start from the sample mean vector and the unbiased sample covariance matrix. Under the normal-increment model, the sample mean is the least-squares and maximum-likelihood estimate of the trend. [Press 1967, III.3 eq. III.7; II.3 fn. 3]
  - The average log return estimates `mu - sigma^2/2` in the notation of P4, not `mu`. [G 3.2.3 with P4]
  - **INFERENCE:** the `gbm` card must report the drift's standard error, `sigma / sqrt(years)`, next to the drift. A known-answer test checks that coverage. Where drift matters to a result, the result is conditional on a number that the data barely pin down (L6).
- **P12. Fitting normal jumps in log returns (Press 1967).**
  - Model: the log-price change per step is `sum_{k=1}^{N} Y_k + e`, with `N ~ Poisson(lambda)`, `Y_k ~ N(theta, sigma2^2)` and `e ~ N(0, sigma1^2)`, all independent. Increments are i.i.d. In this model the mean change is `theta * lambda`, with no separate drift. [Press II.1-II.2]
  - It is leptokurtic, skewed with the sign of `theta`, and more peaked than a normal. Its density can be multimodal, for example at `(lambda, theta, sigma1^2, sigma2^2) = (1.0, 0.1, 0.1, 5.0)`. [Press II.2, Lemmas 3-7, fn. 2]
  - Maximum likelihood gives no explicit estimators. Press matches the first four cumulants instead. The method is consistent but not always efficient. [Press II.3]
  - With too few observations, the variance estimates come out negative. Press set them to zero. [Press II.3 fn. 5; V.1]
  - On 299-419 monthly observations per stock, the fitted jump rate moved a lot between overlapping periods (General Motors: 11.5, 27.9 and 14.0). Press: "the sample sizes may be much too small to provide efficient estimators". [Press, summary and Table 1]
  - Multivariate version: market-wide jumps (one Poisson count, multivariate normal sizes), per-security jumps and independent Brownian parts. It is fitted by matching cumulants up to order 6. [Press III]
  - Same law as Merton's lognormal jumps in log terms (P8). Merton adds a separate drift. [G 3.5.1; Press II.1]
  - **INFERENCE:** a jump fit that gives a negative variance must be refused, not zeroed (Press zeroed; this build never clamps). Because the jump rate is poorly identified, the recovery tests must report its spread, and the card must say the jump settings are uncertain.

## V. Volatility models

- **V1. GARCH(1,1).**
  - `h_{t+1} = omega + alpha eps_t^2 + beta h_t`. The long-run variance is `omega / (1 - alpha - beta)`.
  - It "only works if alpha + beta < 1" and "only really makes sense if" omega, alpha and beta are all positive.
  - It is mean reverting, with a constant unconditional variance.
  - It is fitted by maximum likelihood, with the starting variance often set to the sample variance. [Engle 2001, pp. 159-160]
  - The original constraints are `omega > 0`, `alpha >= 0`, `beta >= 0`. Engle's "all positive" is slightly stricter. [Bollerslev 1986, eqs. 2 and 8]
  - **Theorem 1:** GARCH(p,q) is wide-sense stationary, with variance `omega / (1 - alpha - beta)`, if and only if `alpha + beta < 1`. [Bollerslev 1986, sec. 2]
  - The fourth moment exists only if `3 alpha^2 + 2 alpha beta + beta^2 < 1`. The process is then leptokurtic, with a closed-form kurtosis. [Bollerslev 1986, sec. 3, Theorem 2]
  - **INFERENCE:** a fit with `alpha + beta < 1` but the fourth-moment condition broken has infinite kurtosis. Then any statistic that uses fourth moments (for example a kurtosis realism check) is unreliable on its output. The card must say whether the condition holds.
- **V2. Fitted persistence sits close to 1.** Engle's example has alpha + beta = 0.077 + 0.905 = 0.98 ("only mean reverts slowly"), and Brock's Dow fit has 0.094 + 0.896 = 0.99. [Engle 2001, p. 162; Brock Table V]
  - **INFERENCE:** a fit at or above 1 is likely on some data, and V1 then gives no long-run variance. The generator must refuse it, never clamp it silently.
- **V3. GARCH residuals are still fat-tailed.** Standardized residuals are "not very close to a normal distribution": the 1% quantile is 2.844, against 2.327 for a normal. [Engle 2001, p. 163; Cont fact 7]
  - **INFERENCE:** normal innovations understate the tails, so the innovation law (normal, Student t, or the fitted standardized residuals resampled) must be a stated choice.
- **V4. Asymmetry.**
  - Declines forecast higher volatility than rises, "particularly for broad-based equity indices and bond market indices". [Engle 2001, p. 165]
  - EGARCH and GJR/TARCH capture this. Brock's EGARCH fit has a significantly negative sign term. [Brock III, Table V]
  - Leverage does not show for single stocks intraday, and its sign varies by stock and time scale. [Ratliff-Crain 5]
  - So asymmetry is an option, not a default.
  - **The GJR term as published:** `v_t = b0 + b1 v_{t-1} + g1 e_{t-1}^2 + g2 e_{t-1}^2 I_{t-1}`, with `I = 1` when the shock is **positive**, and 0 otherwise. [GJR 1993, eq. 9]
  - In their monthly fit, `g2` is negative (-0.340 against `g1 = 0.257`, Model 2), so good news *lowered* variance. "The expected impact of a positive unexpected return is negative." [GJR, Table III; IV]
  - Monthly persistence was low, against high persistence in Nelson's daily data. [GJR, IV]
  - They fitted by normal likelihood and used Bollerslev-Wooldridge robust standard errors. [GJR, C.2]
  - **INFERENCE:** the sign convention must be stated on the card. Many later texts put the indicator on negative shocks, but this build cites only the GJR text. With a negative coefficient, the variance recursion can go negative after a large shock. So a fitted GJR model must be checked to keep the variance positive for every shock size, and refused otherwise.
- **V5. The fitted-model bootstrap (Brock et al.).**
  1. Fit the model to get parameters and residuals.
  2. Standardize the residuals.
  3. Redraw them with replacement.
  4. Rebuild the series from the fitted parameters.

  Residuals need not be Gaussian. GARCH-type models are still fitted by Gaussian likelihood, which Bollerslev and Wooldridge show is consistent "for certain cases". With GARCH this "clearly" goes "beyond what has been proved", so the authors give "computer proofs" of convergence instead. [Brock III, fn 15-16]
  - **INFERENCE:** a generator built this way must ship its own known-answer evidence, because no theorem covers it.
- **V6. The four classic nulls.** Brock et al. used four: (1) i.i.d. resampling of actual returns, which keeps drift, volatility and the unconditional distribution but is i.i.d. by construction; (2) AR(1) fitted by OLS with residuals resampled; (3) GARCH-M; (4) EGARCH. Models were chosen by Schwarz's criterion, each fitted once, and run for 500 replications. [Brock III, fn 17-18]
- **V7. Squared-return autocorrelation is a poor fitting target.** Mikosch and Starica show that the ACF of squared returns from GARCH(1,1) "can have non-standard sample properties and generate large confidence bands". [Cont, quoting]
  - Volatility clustering is "a model-free property of returns which does not rely on the GARCH hypothesis". [Cont]
- **V8. Start-up and burn-in.**
  - Bollerslev's theorems assume "the process starts indefinitely far in the past". [Bollerslev 1986, fn. 2 and App. A.2]
  - The fit conditions on pre-sample values. The variance recursion is started with the sample mean of squared residuals. [Bollerslev 1986, sec. 5, fn. 4-5]
  - In the appendix, the conditional expectation `k` steps ahead is `(I + C + ... + C^{k-1}) d + C^k w`. For the variance (`m = 1`), `C = alpha + beta`, so the start value's effect on the expected variance falls as `(alpha + beta)^k`. [Bollerslev 1986, App. A.2, eqs. A.9-A.10]
  - The median lag of the variance equation is `-log 2 / log beta`. [Bollerslev 1986, sec. 3]
  - In their simulation study, Bollerslev and Wooldridge discarded the first 100 observations of each run "to avoid startup problems". [B-W 1992, sec. 4]
  - A course chapter discards 10 of 100 steps from an ARCH run started at 0. [Course ch. 18, Fig. 18.2]
  - **INFERENCE:** no source gives a rule for the length. The decay rate `(alpha + beta)^k` is sourced. With `alpha + beta = 0.98`, the start effect halves about every 34 steps, so 100 steps leaves about 13% of it. A fixed 100 is therefore not enough for persistent fits. The burn-in is a stated argument, and the known-answer suite checks it by doubling (V8 check in SPEC 5.3).
- **V9. Fitting by normal likelihood when returns are not normal.**
  - If the conditional mean and variance are correctly specified, the normal-likelihood (QML) estimator is consistent and asymptotically normal even when the errors are not normal. The standard errors must then use the "robust" sandwich form. [B-W 1992, abstract and sec. 2; Bollerslev 1986, sec. 5, eq. 25]
  - The regularity conditions must be checked "on a case-by-case basis". For GARCH(1,1) and IGARCH(1,1), some were verified by Lumsdaine (1990). [B-W 1992, sec. 2]
  - With t-distributed errors and 400 observations, a nominal 5% test on `alpha` using non-robust (Hessian or outer-product) standard errors rejected 21.1% of the time. The robust form was much closer to 5%. [B-W 1992, sec. 4]
  - Small-sample bias: the estimate of `alpha` is slightly biased up and `beta` down, which leaves `alpha + beta` slightly biased down. Both bias and variability grow with heavier tails. [B-W 1992, sec. 4]
  - **INFERENCE:** the `fit_record` reports robust standard errors, and the recovery tests report their coverage. Because of the downward persistence bias, a fitted generator may cluster volatility a little less than the data. The card's `known_bias` says so.

## M. Several assets

- **M1. DCC.**
  - Returns are `r_t ~ N(0, D_t R_t D_t)`, with `D_t` holding per-asset univariate GARCH volatilities (lags may differ by asset) and `R_t` the correlation matrix.
  - `Q_t = (1 - a - b) Qbar + a eps eps' + b Q_{t-1}` and `R_t = Q*^{-1} Q_t Q*^{-1}`.
  - Fitting is in two stages: univariate GARCH first, then correlation. Normality is not needed for consistency; with fat tails it is quasi-maximum likelihood.
  - It was estimated on up to 100 assets.
  - `R_t` is positive definite when `Q_t` is.

  [Engle-Sheppard 2001, section 2, section 5]
  - **Checked against the published version** (Engle 2002):
    - In the published form, `Q_t = S(1 - a - b) + a e_{t-1} e_{t-1}' + b Q_{t-1}`, with `S` the unconditional correlation matrix of the standardized residuals. [eq. 23]
    - It is mean reverting while `a + b < 1`. With `a + b = 1` it becomes the integrated model (an exponential smoother). [sec. 3]
    - `R_t` is positive definite because `Q_t` is a weighted average of a positive definite and a positive semidefinite matrix. [sec. 3]
    - Per-asset volatilities are univariate GARCH, and "nothing would change if this were generalized". [eq. 25]
  - **Two-step fit:** first each asset's GARCH, then the correlation part with the first-step values held fixed. The second step is consistent if the first is. Its standard errors need the two-step correction, eq. 33 (Newey-McFadden Theorem 6.1); naive ones are wrong. A likelihood-ratio statistic between two second-stage fits does not have its usual chi-square limit. [Engle 2002, sec. 4, App. A note]
  - **Fitted values** on daily stock, bond and currency pairs: `a` from 0.030 to 0.099 and `b` from 0.864 to 0.964, with `a + b` from about 0.96 to 0.99. [Engle 2002, App. A]
  - **Real data:** "all these models are misspecified", and "real data are more complicated than any of these models". Currency correlations showed "pronounced apparent structural changes". [Engle 2002, 7.3-7.4]
  - **Known-answer design used by Engle:**
    - Two Gaussian GARCH series: one persistent, `h = .01 + .05 r^2 + .94 h`; one not, `h = .5 + .2 r^2 + .5 h`.
    - Correlation paths: constant 0.9; sine `.5 + .4 cos(2 pi t / 200)`; fast sine (period 20); a step from 0.9 to 0.4 at t = 500; a ramp.
    - 1,000 observations, 200 repetitions, scored by the mean absolute error of the correlation. A t(4) variant gave similar results. [Engle 2002, sec. 5-6]
  - **INFERENCE:** these paths are a ready known-answer battery for `dcc`. The DCC model is wrong on most of them by construction, so the test measures tracking error, not recovery.
- **M2. Multivariate t and t-copula.**
  - A multivariate t is a multivariate normal with a randomly scaled covariance. With an identity matrix its parts are uncorrelated but not independent, because they share the denominator.
  - Every margin has the same degrees of freedom. The t-copula allows different margins, keeps Spearman rank correlation but not Pearson, and is fitted margins first, then correlation.
  - Studies put the tail index at about 3-7. [G 9.3.1]
- **M4. Fitting the multivariate t (Lange, Little, Taylor 1989).**
  - With scale matrix `Psi`, `cov(y) = nu / (nu - 2) Psi` for `nu > 2`, and the mean exists only for `nu > 1`. [Property 2]
  - `nu` can be estimated by maximum likelihood "with sufficient data". For small samples another option is to fix `nu` at a sensible value. The authors found `nu = 4` "worked well in many of our applications", which were not market data. [sec. 1]
  - Algorithms: quasi-Newton, scoring, or EM. Start `nu` from the kurtosis of the normal fit's residuals, or from a grid search. "Multiple maxima of the likelihood seem possible, particularly when `nu` is small." [App. A.1]
  - ML estimation of `nu` "is not advisable when `nu` goes much below 1". [sec. 2.1, Example 2]
  - In small samples, profile-likelihood plots may give better intervals than asymptotic theory. [sec. 1]
  - The mean is asymptotically uncorrelated with the scale and `nu`. [sec. 1, App. B]
  - Limits: the model does not handle asymmetric errors, different tail weights per variable, or extreme outliers well. One remedy is a separate `nu` per variable. [sec. 1]
  - **INFERENCE:**
    - `nu = 4` is the authors' experience on non-market data, so it is not a default here.
    - The fit reports a profile likelihood over `nu` and refuses `nu <= 2`, because there is no covariance to match.
    - Rows are treated as independent units, so the `student_t` generator assumes i.i.d. days and its card says it breaks clustering.
- **M3. Linked assets are where the old generators failed.** None has an explained result. [AUDIT 3.1]
  - Per-asset generators were too cautious (1.3% false alarms).
  - Block and jump overlays held 0.0% false alarms but had 3.8% power.
  - `MultivariateGenerator` had 0.0% false alarms and 3.3% power.
  - GARCH failed at 36.7%; it pools one variance across assets (`generators.py:368-370`).
  - **INFERENCE:** the next build must find the cause on the known-answer data before claiming a fix.

## R. Resampling and surrogates

- **R1. Two ways to make null data.** [Schreiber-Schmitz 3.1]
  - **Typical realisations:** fit a model and run it. They are powerful "provided the model equations can be extracted successfully", and choosing the model class, its order and its parameters is "very delicate".
  - **Constrained realisations:** impose the wanted structure directly on randomised data. They suit hypothesis tests, but only structures that can actually be imposed.
  - A shuffle (without replacement) is a constrained i.i.d. null; resampling with replacement is a typical one.
- **R2. AAFT and IAAFT.** AAFT surrogates have a bias toward a flatter spectrum unless the data are long and weakly correlated. IAAFT corrects this by iterating between the data's Fourier amplitudes and its exact values. [Schreiber-Schmitz 4.1-4.3]
- **R3. End effects.** A mismatch between the first and last values creates spurious structure in Fourier surrogates and false rejections. [Schreiber-Schmitz, end-point passage]
- **R4. Too much accuracy causes false rejections.** Sharper constraints lower an estimator's variance, which can produce false rejections on tiny differences. [Schreiber-Schmitz 6]
  - **INFERENCE:** Fourier surrogates keep linear autocorrelation and the marginal distribution but destroy volatility clustering. They are nulls for "any nonlinear structure", not market generators.

## K. Ranking panels (stock by date)

Sources: `mc_standard/BUILD_BRIEF.md` G and H rules; Menzel (2017), *Bootstrap with clustering in two or more dimensions*, arXiv 1703.03043v3 (read: abstract, sec. 1, Example 1.5, the parts of sec. 1.1 and Remark 4.3 on why the naive method fails); MacKinnon, Nielsen, Webb (2017), *Bootstrap and asymptotic inference with multiway clustering*, QED WP 1386 (read: abstract, introduction, conclusion); `signal_eval/MONTE_CARLO_NOTES.md` (this project's measured results).

- **K1. Resample whole dates in blocks** to keep same-date links between stocks and the time structure inside a block (G1-G8). `signal_eval`'s makers already have `block_resampled` and `window_replay` (reuse candidates).
- **K2. Resample whole stocks** (H1). This treats stocks as independent, so bands can be too narrow when shocks hit every stock on the same date (H3).
- **K3. Clustering in both directions.**
  - With dependence across stocks *and* across dates, "there exists no procedure for estimating the limiting distribution of the sample mean under two-way clustering that achieves uniform consistency".
  - Menzel gives an adaptive bootstrap that is pointwise consistent, and an alternative that is uniformly consistent except in the "dependent but uncorrelated" case. Together they give "uniformly valid, but conservative" inference. [Menzel, abstract]
  - For an additive model `Y_it = mu + a_i + g_t + e_it`, resample the estimated stock effects, date effects and remainders separately. [Menzel, Example 1.5]
  - The naive bootstrap fails in the degenerate case. [Menzel, sec. 1.1]
- **K4. Menzel's assumptions:** rows are conditionally i.i.d. given the column marginals, and columns given the row marginals. [Menzel, sec. 1] **INFERENCE:** that treats dates as exchangeable. Overlapping answers (Numerai's 12-week horizon) and slow signals break this, and no source read combines two-way resampling with time blocks.
- **K5. Few clusters in one direction:** the usual t-based test over-rejects, and bootstrap methods are "much more accurate", especially when either direction has few clusters. [MNW, abstract and conclusion] These are inference methods for regression statistics, not data generators.
- **K6. Model-based fake answers were rejected** in `signal_eval`: they "build in how strongly the signal predicts the answer, which is the very thing being tested". The block-resampled null was measured as unusable for slow signals, with F3 real 0.0048 against a null of 0.047. [MONTE_CARLO_NOTES 2, 4]
- **K7. Shuffling stocks within a date (the "stock-relabel" null):** only practitioner write-ups were found, no paper. `mc_standard` already says it "has no source yet". **Not built** until a source is read.

## S. Regime switching (the user's `C:\Users\User\regime-switch` repo)

- **S1.** The repo implements four papers, each checked against simulated ground truth, with an implementation audit that found "no implementation errors" (`reports/audit.md`) and a list of departures (`DEVIATIONS.md`). Relevant parts:
  - `hmm.py`: a K-state Gaussian HMM with scaled forward filter, Baum-Welch and Viterbi. These are ports of the textbook recursions (Zucchini, MacDonald, Langrock 2016), checked against `hmmlearn`.
  - `sim.py`: Markov-switching Gaussian and t simulators that return the true states.
- **S2. Repo facts that matter here:**
  - `hmm.fit(seed=0)` seeds itself, so a wrapper must pass a seed drawn from its own stream.
  - Nystrup 2018's maximum-likelihood fit on 260 days collapsed to a non-persistent "spike" state on the S&P 500 (DEVIATIONS N3).
  - The mean-form online update degenerated on 8-11 of 20 seeds (N4).
- **S3. Primary sources (user-supplied 2026-11-14, read):**
  - Hamilton (1989), *A new approach to the economic analysis of nonstationary time series and the business cycle*, Econometrica 57(2). Scan, OCR. Read: abstract, sec. 1, the start-up passage of sec. 4.
  - Rydén, Teräsvirta, Åsbrink (1998), *Stylized facts of daily return series and the hidden Markov model*, J. Applied Econometrics 13. Read: summary, sec. 1-2, the TP2 results passage, sec. 6.
  - Nystrup, Madsen, Lindström (2018), *Dynamic portfolio optimization across hidden market regimes*, Quantitative Finance 18(1), accepted manuscript. Read: abstract, sec. 2 opening, 2.1 opening, the sojourn-time passage, 4.2 note, conclusion.
- **S4. The model.**
  - The parameters of the process switch according to a hidden discrete-state Markov chain. They are inferred by a nonlinear filter and estimated by maximum likelihood. [Hamilton, abstract]
  - Hamilton starts the filter at the chain's unconditional (limiting) state probabilities. [Hamilton 4.1]
  - For returns, the two-state Gaussian form is `Y_t ~ N(mu_{S_t}, sigma^2_{S_t})` with transition matrix `Gamma`. [Nystrup 2]
- **S5. Sojourn times are geometric:** `Pr(stay t steps in i) = gamma_ii^{t-1} (1 - gamma_ii)`, which is memoryless. The expected sojourn is `1 / (1 - gamma_ii)`, so 0.99 means 100 days. Fitted staying probabilities were below 0.99 most of the time. [Nystrup 2, 4.2]
- **S6. What an HMM can and cannot reproduce** (Rydén et al., ten S&P 500 subseries, 17,055 days, 1928-1991):
  - A zero-mean normal mixture with HMM dependence reproduces "most" of Granger and Ding's stylized facts. [summary, 6]
  - It "can only produce series with exponentially decaying autocorrelation functions". The ML-fitted models "cannot capture" the very slow decay of the autocorrelation of absolute returns. [TP2 passage, 6]
  - Parameter estimates "sometimes vary considerably from one subseries to the next". [summary]
  - Very exceptional observations "have a tendency of being allocated in a separate regime". [6]
  - Choose the number of regimes by testing from specific to general, to avoid fitting unidentified, over-parameterized models. [6]
  - The paper used outlier-reduced data. [sec. 4-5]
- **S7. Fitting:** maximum likelihood by direct numerical maximization or Baum-Welch (EM). Equal weighting suits short samples with stable parameters. Documented time variation in the parameters led Nystrup to an adaptive, exponentially weighted estimate instead. [Nystrup 2]
- **INFERENCE:**
  - The `regime_switch` card must say it breaks the slow decay of absolute-return autocorrelation (S6).
  - The card must say whether a regime is a one-off "outlier" state: a staying probability far below the others, or a sojourn of a few days (S6, repo N3).
  - The number of states is an explicit argument. If the fit compares numbers of states, it goes from fewer to more and records each test (S6).
  - The default start is the stationary distribution (Hamilton). Any other start is a stated argument.
  - Adaptive (time-varying) estimation is a separate later option, not Tier 1. The repo's own N3-N4 failures show it needs its own known-answer work.

## E. Judging a generator

- **E1. Which facts are targets depends on the data.** Cont's facts are "constraints a model should be able to reproduce". [Cont, via Ratliff-Crain abstract]
  - For single stocks intraday, gain/loss asymmetry, leverage and time-scale asymmetry were not supported, and they vary by stock and time scale. Volume and volatility move together in clock time but not trade time. [Ratliff-Crain 5]
  - **INFERENCE:** the facts a generator must reproduce come from the user's own data at their time step. No fixed list is required.
- **E2. Realistic-looking is not usable.** Generators that reproduce stylized facts in plots "frequently collapse" in backtests, with annual returns above 2000% and drawdowns above 100%. Distances such as MMD or Wasserstein "only compare marginal shapes". [Zhang et al., abstract, 4.2, 4.3]
  - The authors' own model gave a Sharpe of 2.97 against 2.18 on real data, and a 4.4% maximum drawdown against 9.5%.
  - It was trained and judged on the same 2004-2024 period, with 10 paths. Preprint, one index.
  - **INFERENCE:** a generator must also be judged on the distribution of a strategy statistic against real stretches it did not learn from. One that makes risk look smaller than the real record is a failure, not robustness.
- **E2b. Quant GANs (the user's repo follows this design).**
  - A temporal convolutional network generator that maps i.i.d. Gaussian noise to log returns, trained adversarially. [Wiese et al., abstract, sec. 5]
  - The network's own output has all moments finite, with tails falling at least square-exponentially. Heavy tails come only from a Lambert W preprocessing transform that is inverted after generation. [sec. 5.2-5.3]
  - Training on rolling windows under-samples the first and last returns. [Remark 6.1]
  - Evidence: S&P 500, May 2009 to December 2018. The models were scored on distribution distances, autocorrelation fit and leverage. The baseline was GARCH(1,1) with *normal* innovations. [sec. 7.4.3, Table 2]
  - The authors' open problems are modelling the tail beyond the data, and the lack of a single benchmark metric. [sec. 8]
  - **INFERENCE:**
    - The paper reports no out-of-sample test and no strategy-level check.
    - Its baseline is the weakest GARCH variant (V3).
    - Zhang et al. (E2) report that GANs of this kind collapse in backtests.
    - The old `LambertWTailAdapter` forced moments (E5).
    - So a QuantGAN wrapper gets exactly the same battery as every other generator: law-free keeps-and-breaks, luck-test nulls, and the usefulness report on stretches it did not learn from. Lambert W must not be fitted to moments of the evaluation stretch.
- **E3. Evaluating by simulation needs a plan.** ADEMP, methods with known properties, Monte Carlo error on every number. [mc_standard A1-A5, D1]
  - **INFERENCE:** evaluating a generator is itself a simulation study. Its known-answer tests use data made by a known model, at the known-answer precision targets of `mc_standard`.
- **E4. Stationarity and ergodicity are assumptions.** Stationarity is necessary but not sufficient; long-range-dependent and multifractal processes may not be ergodic. [Cont 3.2]
  - Multifractal spectra appear even in non-multifractal data, so read them "with extreme caution". [Cont]
- **E5. What the old generators showed.** [AUDIT 3, 3.1, 4]
  - On slow signals, every generator that breaks time order fails at 41-42% false alarms against 5%. Block methods pass at 5.7-5.9%.
  - `HistoricalReplayGenerator` is degenerate at full length.
  - The two multivariate generators crash on one asset, and Sobol runs out of dimensions on 250 × 200.
  - The old validator's defaults reject the true generator every time.
  - `LambertWTailAdapter` forces moments.
  - Reuse candidates: the `PathGenerator` interface, `panel_from_returns`, the permutation null for data with no time structure, and the block sampler with an explicit length.
