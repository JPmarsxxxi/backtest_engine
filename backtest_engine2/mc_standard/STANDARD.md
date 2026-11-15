# How Monte Carlo is done in this project

Written 2026-11-09 from `BUILD_BRIEF.md`, which records the sources and how much of each was read. This file is for a reader still learning the subject, so each rule gives a plain reason and a number before any jargon.

**How to read an entry.** Each rule has an ID, the rule, why it exists, a worked number and its source. "Enforced" names what stops a run when the rule is broken. "Written rule" means no code can check it, and a person or agent must apply it. A line marked INFERENCE is reasoning by this project, not a fact from a source. Worked numbers are taken from the source when it gives one. Otherwise they are arithmetic on made-up inputs and say "Illustration".

**Words used.**

- **Repetition:** one complete simulated run. "n_sim" is how many there are.
- **Simulation error (Monte Carlo error):** how much a number would move if the whole study were rerun with fresh random numbers. It shrinks as repetitions grow. It says nothing about whether the model is right.
- **Standard error (SE):** the usual size of that movement. For an average, it is the standard deviation divided by the square root of the count. Example: a standard deviation of 2 over 400 repetitions gives 2 / 20 = 0.1.
- **False alarm:** a test says "real effect" when the truth is no effect. A 5% test should do this about 5% of the time when there is nothing to find.
- **Null:** the "nothing is going on" world a test compares against.
- **Coverage:** how often a 95% interval really contains the truth. It should be about 95%.
- **Power:** how often a test finds an effect that truly exists.
- **Generator:** code that makes up market data. Its **card** states what it keeps and what it breaks.

**The four checks.** The word "Monte Carlo" alone has caused confusion, so reports use these names:

| Name | Question it answers |
|---|---|
| Tool check | Does this tool tell the truth on made-up data where the answer is known? |
| Luck test | Could a stated no-edge world have produced this result? |
| Stability check | How much would this score move if the sample had come out differently? |
| What-if risk | If the market behaved like this stated model, how would this metric be spread? |

## A. Plan before running

### A1. Write the plan first
**Rule:** Write the plan before running: Aims, Data-generating mechanisms, Estimands (the exact number being estimated), Methods and Performance measures. This is called ADEMP.
**Why:** Choosing the question after seeing the output lets chance pick the question. A written plan is also most of the methods section afterwards.
**Worked number:** Illustration: 4 data families, each with 2 versions, is 8 mechanisms. At 1,900 repetitions each that is 15,200 simulated datasets. Those numbers exist before anything runs, so the cost and the precision can be judged in advance.
**Source:** Morris 3, 6.1.
**Enforced:** `A1`. A missing, unknown or blank `RunPlan` field raises at construction, so nothing runs.

### A2. Say whether it is a proof of concept or an attempt to break the method
**Rule:** State whether the study shows a method can work or tries to break it. Both are legitimate; they answer different questions.
**Why:** Good results on easy data say little about hard data. A reader needs to know which was attempted.
**Worked number:** Illustration: a test with 5% false alarms on tidy data and 30% on slowly drifting data has passed the first kind of study and failed the second. Neither figure replaces the other.
**Source:** Morris 3.1.
**Enforced:** Written rule. The known-answer suite includes both kinds of family.

### A3. Know whether the data maker is parametric or resampling
**Rule:** A data-generating mechanism is either parametric (a stated formula) or resampling (drawing from a dataset). Parametric can explore many worlds. Resampling typically explores one: the world implied by this dataset.
**Why:** It decides what the result can claim. Resampling cannot say how a method behaves in worlds the dataset does not resemble.
**Worked number:** Illustration: 2 lengths × 2 effect sizes gives 4 parametric worlds. Resampling one dataset gives 1 world however many resamples are drawn.
**Source:** Morris 3.2.
**Enforced:** Written rule. `GeneratorCard` states what is kept and what is broken.

### A4. Vary the factors that matter
**Rule:** Vary the factors that matter, usually sample size and true effect, and include an effect of zero. Prefer a full grid to changing one thing at a time, where affordable.
**Why:** Without a zero-effect case, false alarms are never measured. One-at-a-time designs miss cases where two factors interact.
**Worked number:** Illustration: 2 sizes × 3 effects is a grid of 6 cells. One-at-a-time from a base case tests only 4 and never sees the other 2 combinations.
**Source:** Morris 3.2.
**Enforced:** Written rule. Every known-answer family has a no-edge and a planted-edge version.

### A5. Include methods with known properties
**Rule:** Include methods whose behaviour is already known, so a wrong result reveals a coding error. Build up from one repetition with checks. A luck test or generator may be labelled `known_answer_passed` only with a recorded gate result.
**Why:** If a method known to be correct fails, the study is broken, not the method.
**Worked number:** A correct 5% test over 1,900 repetitions should give about 95 false alarms. The exact 99% interval around 95 of 1,900 is about 3.8% to 6.4%, which contains 5%. A result outside the matching band means the tool or the suite is wrong.
**Source:** Morris 4.2.
**Enforced:** `A5`. A result claiming `known_answer_passed` without a passing gate record is refused.

## B. Four traps when generating data

### B1. Resampling answers a question about a copy of this dataset
**Rule:** Resampling answers questions about an infinite population shaped exactly like this dataset.
**Why:** If the sample happened to show an effect by luck, the resampled world really has that effect. Morris's example: a trial with a non-significant result still has a non-zero effect in its resampled world.
**Worked number:** Illustration: a sample with average score 0.03 by pure luck creates a resampled world whose true average is 0.03, even if the real one is 0.
**Source:** Morris 3.2.
**Enforced:** Written rule. Reinforced by the fixed wording on stability checks (`Q2`).

### B2. A fixed parameter says nothing about how likely that parameter is
**Rule:** Repeating a simulation at one fixed parameter value is a frequentist exercise. It does not say how likely that value is.
**Why:** "If the edge were 0.02, we would see this" is not "the edge is probably 0.02".
**Worked number:** Illustration: power of 80% at an assumed edge of 0.02 tells you nothing if the true edge is 0.
**Source:** Morris 3.2.
**Enforced:** Written rule. Results state a conditional reading (`L6`).

### B3. Keep what the simulator knows apart from what the method may know
**Rule:** Keep what the simulator knows separate from what the tested method may know. INFERENCE: a generator fitted on data later used to judge the strategy, or on sealed dates, breaks this.
**Why:** A generator fitted to the judged data has already seen the answer, so agreement with that data proves less.
**Worked number:** Illustration: a generator learning from 2015-2020 and judged on 2021-2023 keeps them apart. Learning from 2015-2023 overlaps all 3 judged years. A declared window that disagrees with the card is refused.
**Source:** Morris 3.2; the application to fitted generators is INFERENCE.
**Enforced:** `B3`. The card's learning window must match the plan's.

### B4. Forcing a target has side effects
**Rule:** Forcing a sample to hit a target exactly, such as rescaling residuals to reach a chosen R-squared, has unintended side effects on other statistics. O6 refines this.
**Why:** The forcing changes more than the targeted number. Other properties of the sample move with it.
**Worked number:** Illustration: rescaling a sample so its standard deviation is exactly 1 means each draw now depends on all the others, so the draws are no longer independent even if they were before.
**Source:** Morris 3.2.
**Enforced:** Written rule, plus `O6` for error estimates.

## C. Random numbers

### C1. Set the seed once and save state
**Rule:** Set the seed once. Store the generator state at the start of each repetition and once at the end, so any failed repetition can be replayed and a run can be extended.
**Why:** A failure you cannot replay cannot be investigated. Failures are usually the most informative repetitions (E8).
**Worked number:** Illustration: repetition 1,437 of 2,000 fails. With saved state it reruns alone in one repetition's time, not 1,437.
**Source:** Morris 4.1.
**Enforced:** `C1`. Saved results without replay state fail `check_results`.

### C2. Do not seed repetitions from consecutive outputs of a stream
**Rule:** Do not seed each repetition from consecutive outputs of the same stream.
**Why:** The repetitions then overlap and are no longer independent. Results look precise while being wrong.
**Worked number:** Owen: simulated baseball games seeded this way had the 15th batter hitting over 50% in the first 25 teams, with batting averages near 0.250.
**Source:** Morris 4.1; Owen 3.2.
**Enforced:** By construction. `rng.py` derives each stream from the master seed and the repetition's position in a tree.

### C3. Use a generator family designed for independent streams
**Rule:** In parallel runs, use a generator designed for independent streams. Consecutive integer seeds are acceptable only if the generator was designed for them. Here that means numpy's `SeedSequence`, with a stream's position in the tree mixed into the seed.
**Why:** Adjacent seeds on an older generator can give similar streams. numpy's documentation gives seeds 12345 and 12346 on a naively seeded generator as an example.
**Worked number:** numpy's estimate: the chance of any collision among n streams is about n² × 2^-128. For a million streams (about 2^20) that is about 2^-88.
**Source:** Owen 3.2; Morris 4.1.1; numpy documentation, "Parallel Applications", section "SeedSequence spawning" (https://numpy.org/doc/stable/reference/random/parallel.html, read 2026-11-09).
**Enforced:** By construction in `rng.py`. Tests show that 1 and 4 workers give identical numbers.

### C4. Check that no called routine resets the seed
**Rule:** Check that no called routine resets the seed internally. Morris's test compares the generator's state across two calls.
**Why:** A hidden reset makes every repetition reuse the same numbers, so 1,000 repetitions hold the information of 1.
**Worked number:** Illustration: a routine that reseeds inside gives the same answer on every call, so its spread across 1,000 repetitions is exactly 0. The state after call 2 equals the state after call 1.
**Source:** Morris 4.1.1.
**Enforced:** `C4`. `check_routine_keeps_stream` raises if state does not move on, or if the global generators changed.

### C5. Do not seed from the clock
**Rule:** Do not seed from the system clock.
**Why:** The run can never be reproduced, because the seed is never known again.
**Worked number:** Illustration: a clock seed taken in whole seconds offers only 86,400 values a day, and none of them is written down.
**Source:** Owen 3.2.
**Enforced:** `C5`. `master_seed` must be a stated non-negative integer.

## D. Separate three kinds of error

### D1. Simulation error shrinks with more repetitions
**Rule:** Monte Carlo error comes from finite repetitions, and it shrinks with more runs.
**Why:** It is the only kind of error more computing can fix.
**Worked number:** Going from 400 to 1,600 repetitions halves the SE: 2/20 = 0.1 becomes 2/40 = 0.05. Halving costs four times the runs.
**Source:** Morris 5.2; Owen 2.
**Enforced:** Written rule. `E1` makes the error visible.

### D2. More resamples do not fix a small original sample
**Rule:** More resamples reduce Monte Carlo variation but do not fundamentally change the bootstrap distribution. That variation is much smaller than the variation from having one original sample.
**Why:** The original sample is still the only data. Ten thousand resamples of 250 days still hold 250 days of information.
**Worked number:** Illustration: with daily standard deviation 2%, the sampling SE of a 250-day average is 2%/√250 ≈ 0.126%. More resamples only remove the small extra noise on top; the 0.126% stays.
**Source:** Hesterberg 3.1.
**Enforced:** Written rule.

### D3. A bootstrap centres on the sample, not the truth
**Rule:** A bootstrap distribution centres on the sample statistic, not the true value. It informs spread and shape and cannot by itself correct the centre.
**Why:** So the share of reshuffles beating a bar largely restates how far the observed score sits above the bar. It is not the chance the edge is real.
**Worked number:** Illustration: an observed score of 0.03 with spread 0.015 has about 97.7% of reshuffles above 0, whatever the true edge is, because the reshuffles centre on 0.03.
**Source:** Hesterberg 3.1. The pass-rate reading is INFERENCE until simulated.
**Enforced:** `Q2` forces the range first and the fixed wording.

### D4. Model error is separate
**Rule:** Model error is separate from simulation error. Most existing models fail to reproduce all the stylized facts at once.
**Why:** A million repetitions of a wrong model give a precise wrong answer.
**Worked number:** Illustration: a Gaussian model may report a daily 99% loss of 2.3 standard deviations with an SE of 0.01. The SE is small and says nothing about the model's thin tails.
**Source:** Cont 8.
**Enforced:** Written rule. Results name the generator (`L6`).

## E. Report simulation error on every number

### E1. Every number carries its error
**Rule:** Performance estimates are themselves estimates, so give each its Monte Carlo SE, and print no more digits than the SE justifies.
**Why:** 5.2% looks different from 5%. It is not, if its SE is 0.5 points.
**Worked number:** 0.0523 with SE 0.0049 prints as 0.052 (SE 0.005), not 0.0523.
**Source:** Morris 3.5, 6.2.
**Enforced:** `E1`. A report given a number without an error raises.

### E2. Use the right formula for each measure
**Rule:** Bias: `sqrt(var/n_sim)`. Coverage, power, type I error and any pass rate: `sqrt(p(1-p)/n_sim)`. Empirical SE: `EmpSE/sqrt(2(n_sim-1))`, which assumes normal estimates.
**Why:** Each measure is a different kind of average, so its noise differs.
**Worked number:** p = 0.05 with n_sim = 1,900: √(0.05 × 0.95 / 1,900) = 0.005, or 0.5 percentage points.
**Source:** Morris Table 6.
**Enforced:** Functions in `errors.py`, tested against these values.

### E3. Choose the repetition count from the SE you need
**Rule:** Choose `n_sim` from the SE you need, and write the reason down.
**Why:** A run count chosen by habit gives unknown precision.
**Worked number:** For an SE of 0.5 points: 0.95 × 0.05 / 0.005² = 1,900 runs if p is 95%, and 0.25 / 0.005² = 10,000 at the worst case of p = 50%.
**Source:** Morris 5.3.
**Enforced:** `E3`. A plan must state a positive pilot size and target error, or a certified stop rule.

### E4. Pass rates near 0 or 1 need an exact interval
**Rule:** A pass rate is a binomial proportion. Near 0 or 1 the normal interval misbehaves: with zero events it gives 0 to 0. Use an exact interval. Zero events in n gives about [0, 3/n] at 95%.
**Why:** Seeing no failures in 200 runs does not mean failures are impossible.
**Worked number:** 0 failures in 200 runs still allows a failure rate up to 1.5%. Exactly: 1 - 0.05^(1/200) = 1.49%. At 99% the limit is about 4.605/n, or 2.3%.
**Source:** Owen 2.4.
**Enforced:** `E4`. A rate carrying an SE of zero and no interval is refused. Rates at 0 or 1 are labelled "too few runs".

### E5. Quantiles need their own intervals
**Rule:** Sample quantiles (VaR, percentile bands) need their own intervals, using the binomial order-statistic method. Their variance depends on the density near the quantile, so `sigma/sqrt(n)` is wrong for them.
**Why:** A quantile sits where data is sparse. Few points nearby means more noise than the overall spread implies.
**Worked number:** Owen's wind example: n = 10,000, 99th percentile, 99% confidence gives L = 9,873 and R = 9,926, with attained confidence about 99.24%. The interval runs from the 9,873rd sorted value to the 9,926th.
**Source:** Owen 2.5, Algorithm 2.1.
**Enforced:** `E5`. A quantile without an order-statistic interval is refused. L = 0 or R = n+1 is reported as "too few runs".

### E6. Tail estimates need many resamples
**Rule:** For the Monte Carlo SE of a bootstrap quantile, bootstrap the replicates. Tail estimates are noticeably variable: 1,000 resamples for rough work, 10,000 or more when accuracy matters, and about 15,000 to get a 2.5% p-value within 10%.
**Why:** Only a small share of resamples lands in the tail, so the tail is estimated from few of them.
**Worked number:** At 1,000 resamples, a 2.5% tail is estimated from about 25 values. At 15,000 it uses about 375.
**Source:** Hesterberg 3.1, 3.6.
**Enforced:** Written rule. Order-statistic intervals (E5) are the provided error for quantiles.

### E7. Monte Carlo p-values are never zero
**Rule:** Monte Carlo p-values must never be zero. Use `(b+1)/(m+1)`, where b counts simulations at least as extreme as the real result and m is the number of simulations.
**Why:** The real result is itself one draw if the null is true. Estimating without the +1 understates p by about 1/m and can inflate false alarms, which matters under multiple testing.
**Worked number:** 0 exceedances in 999 simulations gives 1/1,000 = 0.001, not 0.
**Source:** Phipson-Smyth abstract, 2; Hesterberg 3.6.
**Enforced:** `E7`. A zero p-value or a count above m is refused.

### E8. Count and investigate failed repetitions first
**Rule:** Count and investigate failed repetitions first. They are unlikely to be random, and even 1% missing can matter. Record them as missing with reasons. The plan states the maximum failed share, with no default, and the run stops above it.
**Why:** If a method fails exactly on the hardest data, dropping those runs makes it look better than it is.
**Worked number:** Illustration: a limit of 1% on 2,000 repetitions allows 20 failures. The 21st stops the run, and every failure's reason and replay state are saved.
**Source:** Morris 4.2, 5.1.
**Enforced:** `E8`. Infinite and NaN values count as failures and are never dropped silently.

### E9. Plot raw estimates before summarising
**Rule:** Plot raw estimates before summarising. A method can be unbiased with almost no estimate near the truth.
**Why:** An average hides a split into two wrong clusters.
**Worked number:** Illustration: half of the estimates at -1 and half at +1 average 0, so bias is 0 when the truth is 0, yet no estimate is within 1 of the truth.
**Source:** Morris 5.1.
**Enforced:** Written rule.

## F. When the normal-error shortcut fails

### F1. The shortcut needs moments that may not exist
**Rule:** Infinite mean: the running average never settles. Infinite variance: it still converges, but the `sqrt(n)` rate and CLT intervals are lost. Finite variance with infinite fourth moment: the CLT holds, but the sample variance is a slower, less reliable estimate.
**Why:** Market returns have heavy tails, so these cases are not exotic.
**Worked number:** A Student t with 4 degrees of freedom has finite variance and an infinite fourth moment, so `sd/sqrt(n)` still has the right target but its own estimate of sd is noisier than usual.
**Source:** Owen 2.8.
**Enforced:** Written rule. The fat-tail known-answer family measures the damage.

### F2. Monte Carlo cannot prove moments exist
**Rule:** Monte Carlo cannot prove these moments exist; plots only hint. A well-behaved sample can miss a small region that matters.
**Why:** The rare event that makes a moment infinite may never occur in the sample.
**Worked number:** A region with probability 1 in 100,000 is missed entirely by about 90% of runs of 10,000 repetitions: (1 - 0.00001)^10,000 ≈ 0.905.
**Source:** Owen 2.8.
**Enforced:** Written rule.

### F3. Ratios can blow up
**Rule:** Ratios can have infinite means when the denominator can get near zero. INFERENCE: this applies to Sharpe-like and Calmar-like metrics on paths with near-zero volatility or drawdown, so check them individually. Count a blow-up as a failed repetition, with that reason.
**Why:** One path with almost no volatility can dominate the whole average.
**Worked number:** Illustration: 999 paths with Sharpe near 1, plus one path with mean 0.01 and volatility 0.00001 (Sharpe 1,000), move the average from 1 to about 2.
**Source:** Owen 2.8. The application to trading metrics is INFERENCE.
**Enforced:** `F3`. `guarded_ratio` fails the repetition when the denominator is under a limit the caller must state.

### F4. Block bootstrap of a mean needs a Gaussian limit
**Rule:** Block bootstrap of a mean is consistent essentially only when the limit is Gaussian.
**Why:** With very heavy tails, the block resample does not converge to the right distribution.
**Worked number:** A stable-law tail index below 2 (infinite variance) is outside the Gaussian limit. Cont reports return tail indices above 2, which is why this usually holds for returns and must still be checked elsewhere.
**Source:** Politis 2.2.
**Enforced:** Written rule.

### F5. The bootstrap fails for maxima and is poor for small-sample medians
**Rule:** The bootstrap fails altogether for the sampling distribution of `max(x)`, and is poor for the median of small samples. INFERENCE: treat worst-case statistics such as worst-path drawdown with suspicion until tested.
**Why:** A resample can never exceed the sample's own maximum, so it can never show a worse case than the one already seen.
**Worked number:** A resample of n points includes the sample's largest value with chance 1 - (1 - 1/n)^n, about 63%. So 63% of bootstrap maxima equal one value, which is not what the true sampling distribution looks like.
**Source:** Hesterberg 3. The drawdown reading is INFERENCE.
**Enforced:** Written rule.

## G. Resampling dependent data

### G1. Plain shuffling destroys dependence
**Rule:** Plain iid resampling or shuffling destroys dependence and gives invalid standard errors when data are dependent.
**Why:** If today resembles yesterday, the data holds fewer independent facts than its length suggests. Shuffling pretends otherwise.
**Worked number:** For an AR(1) series with coefficient 0.7, the variance of the average is larger than the iid formula by (1 + 0.7)/(1 - 0.7) ≈ 5.7 times, so the true SE is about 2.4 times the iid SE.
**Source:** Politis 2.
**Enforced:** Written rule. The negative control in the known-answer suite measures this.

### G2. Block methods assume stationary, weakly dependent data
**Rule:** Block methods assume stationary, weakly dependent data. "Stationary bootstrap" means its output is stationary, not that it handles non-stationary input. Mild non-stationarity does not break them; seasonal and local cases need their own designs.
**Why:** The name is misleading. A series with a level shift is still a series with a level shift after block resampling.
**Worked number:** Illustration: a series with a mean of 0 for 500 days and then 1 for 500 days resamples to a mix with average 0.5, a world that never existed for any stretch.
**Source:** Politis 2.2, 2.3.
**Enforced:** Written rule.

### G3. The block methods
**Rule:** Methods are moving block (Kunsch 1989; Liu and Singh 1992), circular, and stationary with geometric lengths.
**Why:** They all keep nearby values together. They differ in how blocks are chosen and how edges are treated.
**Worked number:** A stationary bootstrap with mean length 10 starts a new block with chance 1/10 at each step, so about 100 blocks fill 1,000 days.
**Source:** Politis 2.2; Politis-White 3.1.
**Enforced:** Written rule. The plan requires the method to be stated in `randomised`.

### G4. Circular beats stationary in theory; use the corrected figure
**Rule:** Asymptotically, circular has lower error than stationary, with efficiency ratio 0.76. Use the correction: the 2004 paper's bound and Tables 1-4 are superseded. The stationary method is less sensitive to a wrong block size.
**Why:** The early published bound used a wrong variance constant. Code copied from before the correction is wrong.
**Worked number:** (2/3)^(2/3) = 0.7631. The superseded bound said 0.331 to 0.481.
**Source:** Patton et al.; Politis-White 3.1.
**Enforced:** `blocks.py` uses the corrected constant, tested against Patton Table 1.

### G5. Block length scales with the data
**Rule:** Block size controls a bias-variance trade-off: bias about 1/b, variance about b/N. Optimal size grows as N^(1/3). So a fixed length does not carry across datasets. A length at least as long as the data is refused.
**Why:** Short blocks break dependence, and long blocks leave too little to resample.
**Worked number:** Patton Table 1, AR(1) coefficient 0.7: optimal stationary length is 11.47 at N = 200 and 18.20 at N = 800. Four times the data needs 4^(1/3) ≈ 1.59 times the length.
**Source:** Politis-White 3.1, 3.2.
**Enforced:** `G5`.

### G6. Use the corrected estimator
**Rule:** Use the Politis-White estimator with the corrected constant `D_SB = 2 g^2(0)`.
**Why:** The original constant gives the wrong length.
**Worked number:** For AR(1) with coefficient 0.7, this constant gives b = (G²/g²)^(1/3) N^(1/3) = 11.47 at N = 200, matching Patton Table 1. The circular constant 4/3 g²(0) gives 13.12.
**Source:** Patton et al.
**Enforced:** `suggest_block_length`, which follows the authors' corrected code, tested on Table 1 and Table 2.

### G7. The estimated length is noisy, so state one and show sensitivity
**Rule:** The estimated block size is itself noisy: the spread of estimate/true ran from 0.24 up to 0.94 in the corrected tables. Fixing a value in advance and showing sensitivity is established practice. The plan states the length with no default, and the tool also suggests one and shows half and double.
**Why:** A length chosen after seeing results is a hidden tuning knob.
**Worked number:** Sullivan et al. chose mean length 10 in advance and reported 2, 10 and 100. Patton Table 2: at coefficient 0.1 and N = 200, estimate/true has standard deviation 0.943.
**Source:** Patton et al. Table 2; Sullivan App. C.
**Enforced:** `G7`. A block-based plan without chunk length and comparison lengths raises.

### G8. Seasonal data needs aligned blocks
**Rule:** For seasonal data, use block lengths in multiples of the period, sampled from aligned starts.
**Why:** A block starting mid-season puts seasonal effects in the wrong place.
**Worked number:** Illustration: with a 5-day week, block lengths of 5, 10 or 15 days starting on Mondays keep each weekday in its place. A length of 7 does not.
**Source:** Politis 2.3.
**Enforced:** Written rule.

## H. Resampling across units such as stocks

### H1. Resample whole units
**Rule:** Resample whole units, never individual observations. Some units will appear several times and others not at all.
**Why:** Observations inside a stock are related. Resampling them individually breaks that link and understates the noise.
**Worked number:** Drawing n of n stocks leaves out about (1 - 1/n)^n ≈ 37% of them in each resample. Those stocks vanish as whole histories.
**Source:** Cameron-Miller, pairs cluster bootstrap.
**Enforced:** Written rule.

### H2. Few units is a separate problem
**Rule:** With few units, standard cluster inference over-rejects and the pairs bootstrap has pitfalls.
**Why:** A single unusual unit can dominate, and a resample may leave it out or repeat it.
**Worked number:** Illustration: with 5 stocks, a given stock is absent from a resample with chance (4/5)^5 ≈ 33%, and with 5 draws there are only 126 distinct resamples.
**Source:** Cameron-Miller VI.
**Enforced:** Written rule. The few-assets known-answer family measures it.

### H3. Stock resampling ignores shocks on the same date
**Rule:** INFERENCE: whole-stock resampling keeps each stock's history but treats stocks as independent. Shocks hitting all stocks on the same date are not a source of variation, so bands from stock resampling alone may be too narrow. The fit of Cameron-Miller's discussion to this setting is unverified.
**Why:** A market crash hits every resampled stock, so no resample shows a world without it.
**Worked number:** Illustration: if 40% of a stock's variance is a shared daily shock, the shared part does not average away across stocks, however many are held.
**Source:** INFERENCE; related discussion in Cameron-Miller.
**Enforced:** Written rule. The linked-assets known-answer family measures it.

## I. Checking generated data is realistic

### I1. Cont's list is the checklist for returns
**Rule:** Check returns against Cont's list: no linear autocorrelation beyond very short scales, heavy tails, gain/loss asymmetry, aggregational Gaussianity, intermittency, volatility clustering, conditional heavy tails, slowly decaying autocorrelation of absolute returns, leverage effect, volume/volatility correlation and time-scale asymmetry. The user states limits; the tool shows how much real data varies across its own stretches.
**Why:** A generator that misses these is a different market. No source gives universal limits, so the limits are a judgement that stays with the user.
**Worked number:** Illustration: if the lag-1 autocorrelation of absolute returns runs 0.15, 0.21 and 0.28 (min, median, max) across real stretches, a generator at 0.02 is well outside what the real data does.
**Source:** Cont 2.
**Enforced:** `I1`. A statistic outside the user's limits stops the run, unless a human-approved override is saved.

### I2. Passing is necessary, not proof
**Rule:** The facts are qualitative and may not be precise enough to tell parametric models apart, so passing is necessary, not proof.
**Why:** Many different models can produce the same few statistics.
**Worked number:** Illustration: two generators matching 5 of 5 realism statistics can still differ on a sixth that the strategy depends on.
**Source:** Cont 1, 8.
**Enforced:** Written rule. Realism output says "not disproved", never "realistic".

### I3. Kurtosis is a weak check
**Rule:** Kurtosis is a weak check: tail indices are often near 4, so the fourth moment is not numerically stable. Even a known 4-degree Student t shows large swings as the sample grows.
**Why:** Its true value may be infinite, and then the sample figure just wanders.
**Worked number:** Three samples from a t with 4 degrees of freedom (`default_rng(1)`, drawn in this order) gave excess kurtosis 4.9 at n = 1,000, 18.1 at n = 10,000 and 9.2 at n = 100,000. The true value is infinite, so these never settle, and a bigger sample can even give a smaller figure.
**Source:** Cont 4.1, 5.3.
**Enforced:** `I3`. A realism pass cannot rest on kurtosis or squared-return autocorrelation alone.

### I4. Squared-return autocorrelation is also unreliable
**Rule:** Autocorrelation of squared returns is also unreliable under heavy tails: confidence bands widen and convergence slows. Volatility correlations depend on the model, whereas correlations of absolute returns are directly computable.
**Why:** Squaring makes single huge days dominate. Absolute values grow more slowly, so one day matters less.
**Worked number:** Illustration: a day ten times the usual size counts 10 times as much in absolute returns but 100 times in squared returns.
**Source:** Cont 5.2, 5.3.
**Enforced:** `I3` covers this too.

### I5. Check at the scale the strategy uses
**Rule:** Returns change shape with time scale, so check at the scale the strategy uses.
**Why:** Five-minute returns have far heavier tails than monthly ones. A generator can match one and miss the other.
**Worked number:** Illustration: a strategy holding 21 days is checked on 21-day returns. A 5,040-day sample then has only 240 non-overlapping values, so the statistics are noisier too.
**Source:** Cont 2.
**Enforced:** `at_time_scale` wraps any statistic. The scale is an argument with no default.

### I6. Gaussian simulation cannot match on its own
**Rule:** Normal or Gaussian-based simulation cannot match these facts on its own. Cont's tail evidence excludes the normal.
**Why:** A deliberately simple null can still be useful, but it must say so. It needs an override stating that, and the result is labelled.
**Worked number:** A normal distribution has an excess kurtosis of 0 and thin tails. Cont reports tail indices of about 2 to 5, which a normal, with no finite tail index, cannot produce.
**Source:** Cont 2.
**Enforced:** `I1`, through the labelled override.

### I7. Stationarity is an assumption
**Rule:** Stationarity and ergodicity are assumptions behind any comparison with history, and may be hard to verify.
**Why:** Comparing a generator to history assumes that history is a fair sample of one unchanging process.
**Worked number:** Illustration: min, median and max across stretches of 0.05, 0.20 and 0.60 for one statistic may mean noise or a process that changed. The tool shows the spread; it cannot say which.
**Source:** Cont 3.1, 3.2.
**Enforced:** Written rule. Stretch comparison shows the spread.

### I8. Cont's facts are for asset returns
**Rule:** INFERENCE: Cont's facts describe asset returns. They do not apply directly to rank scores or bucketed answers, so each data type needs its own realism checks.
**Why:** Rank scores have a fixed uniform shape by construction, so a tail index is meaningless for them.
**Worked number:** A rank score on 0 to 1 has a variance of 1/12 ≈ 0.083 whatever happened in the market, so checking its variance tells you nothing.
**Source:** INFERENCE.
**Enforced:** `check_realism` takes any user-supplied statistics.

## J. Variance reduction and comparing methods

### J1. Compare methods on the same data
**Rule:** Compare methods on the same simulated data. Monte Carlo error then affects them alike.
**Why:** The difference between two methods is what matters, and shared luck cancels out of a difference.
**Worked number:** Illustration: two methods each with SE 0.01. Independently, the SE of their difference is 0.0141. With correlation 0.9 on shared data, it is 0.01 × √(2 × 0.1) = 0.0045.
**Source:** Morris 4.3, 5.4.
**Enforced:** Written rule.

### J2. Common random numbers do not always help
**Rule:** Common random numbers help only if outputs correlate positively, which is not guaranteed, and only while the simulations stay synchronized.
**Why:** If one method draws an extra number, every later draw shifts and the sharing is lost.
**Worked number:** With correlation -0.5, the SE of the difference is 0.01 × √(2 × 1.5) = 0.0173, worse than the 0.0141 from independent runs.
**Source:** Owen 8.6, 3.2.
**Enforced:** Written rule.

### J3. Antithetic sampling can help or hurt
**Rule:** Antithetic sampling can do anything from an exact answer to doubling the variance. It helps odd-shaped functions and hurts even ones. Monotonicity guarantees some benefit, not much.
**Why:** Pairing x with -x cancels odd parts and doubles up even parts.
**Worked number:** f(x) = x averages to exactly 0 per pair, so the error is 0. f(x) = x² gives pairs of equal values, so 2n draws carry the information of n and variance per draw doubles.
**Source:** Owen 8.2.
**Enforced:** Written rule. `J4` keeps the error correct either way.

### J4. Analyse antithetic pairs as pair averages
**Rule:** Antithetic pairs are dependent, so analyse them as n/2 pair averages. Treating them as n independent values gets the error wrong.
**Why:** The whole point is that the two values in a pair are related. The plain formula assumes they are not.
**Worked number:** f(x) = x² with x standard normal, 1,000 pairs: the correct SE is √(2/1,000) = 0.0447. Treating them as 2,000 independent values gives √(2/2,000) = 0.0316, which is too small.
**Source:** Owen 8.2.
**Enforced:** `J4`. `mean_error` refuses antithetic values, and `antithetic_mean` takes pairs.

### J5. Judge variance reduction by efficiency
**Rule:** Judge a variance reduction by efficiency, including run cost and programming time, not variance alone. Some methods raise variance in unfavourable cases.
**Why:** Halving the variance at four times the cost per run is a loss.
**Worked number:** Illustration: variance × cost per run. Plain: 1.0 × 1 = 1.0. Fancy: 0.5 × 4 = 2.0, so plain wins. See O1.
**Source:** Owen 8.1.
**Enforced:** Written rule.

## K. Reporting

### K1. Report in ADEMP order with n_sim and how it was chosen
**Rule:** Report in ADEMP order, with `n_sim`, how it was chosen, and any dependence among simulated datasets.
**Why:** A reader can then judge the result without rerunning it.
**Worked number:** Illustration: "n_sim = 1,900, chosen for SE 0.5 points at a 5% rate; datasets independent, one stream per repetition."
**Source:** Morris 6.1.
**Enforced:** `K1`. A saved result missing a required field fails `check_results`.

### K2. Put methods side by side and publish the code
**Rule:** Place competing methods side by side. Show Monte Carlo SEs. Publish the code.
**Why:** A method's number means little alone; the comparison is the finding.
**Worked number:** Illustration: "A: false alarms 5.1% (SE 0.5); B: 31.0% (SE 1.1)". The gap of 25.9 points is about 21 times its error of √(0.5² + 1.1²) ≈ 1.2, so it is not simulation noise.
**Source:** Morris Table 1, 6.2.
**Enforced:** Written rule. Results save a code hash.

## L. What running a strategy on simulated paths can establish

### L1. There is peer-reviewed precedent
**Rule:** Peer-reviewed precedent exists. Brock et al. fit null models (random walk, AR(1), GARCH-M, EGARCH) to the real series, resample the residuals, build new series, apply the trading rules and compare the real result with the simulated distribution.
**Why:** It shows this design is established and shows what it looks like when done carefully.
**Worked number:** They used 500 replications. That gives a p-value resolution of 1/501 ≈ 0.2%, so a 5% bar sits at about 25 exceedances.
**Source:** Brock et al. III.
**Enforced:** Written rule.

### L2. The question is narrow
**Rule:** The question that answers is narrow: could this null model produce the rule's result? They also call it a specification test of the models.
**Why:** A rejection can mean the rule has an edge, or just that the null model is wrong about something else.
**Worked number:** Illustration: p = 0.002 under a random-walk null means a random walk rarely produces this. It does not say the strategy makes money, or by how much.
**Source:** Brock et al. III.
**Enforced:** Written rule. Results state the conditional reading (`L6`).

### L3. Its limits
**Rule:** The authors state the limits: it covers only the volatility forms chosen, and with GARCH-type models it goes beyond what bootstrap theory had proved. Sullivan et al. add that it gave no comprehensive test across all rules tried.
**Why:** Testing one rule out of many picked after the fact overstates significance.
**Worked number:** 20 independent rules each tested at 5%: 1 - 0.95^20 = 64% chance of at least one false alarm.
**Source:** Brock et al. III, footnotes 14-15; Sullivan intro.
**Enforced:** Written rule.

### L4. Risk simulation is a second established use
**Rule:** Simulate market scenarios from a stated model and map them to the distribution of portfolio losses. The standard setup assumes a fixed portfolio composition and looks at the net loss over the horizon.
**Why:** It answers "how bad under this model", not "will it make money".
**Worked number:** Illustration: 10,000 scenarios give a 99% loss estimate from about the 100 worst paths.
**Source:** Glasserman 9.1.1.
**Enforced:** Written rule. `what_if_risk` must name a generator card (`L6`).

### L5. Lead only: realism may not make a generator fit for strategy testing
**Rule:** Lead only, not established. One preprint reports GANs that reproduce stylized facts yet produce extreme, implausible results in a momentum backtest. If it holds, passing realism checks does not make a generator fit for strategy testing.
**Why:** A pass on summary statistics says little about behaviour a strategy reacts to.
**Worked number:** No result was extracted, because only the introduction was read. The evidence count is 1 preprint, read in part, so no rule rests on it.
**Source:** arXiv 2601.12990, single index, intro only.
**Enforced:** Written rule. Reference for review; not relied on.

### L6. The reading is conditional
**Rule:** INFERENCE: nothing read supports treating the spread of a strategy's metrics across generated paths as a forecast or as evidence of an edge. The defensible reading is conditional: "if the market behaved like generator G, this metric would be distributed like this". Outputs say so and name G.
**Why:** The spread describes the generator, so it cannot be evidence about the market unless the generator is the market.
**Worked number:** Illustration: "if the market behaved like G, the 5th percentile of Sharpe is 0.2" is defensible. "There is a 95% chance Sharpe exceeds 0.2" is not.
**Source:** INFERENCE, from Brock et al., Glasserman and Hesterberg as above.
**Enforced:** `L6`. A `what_if_risk` plan needs a card, and a `luck_test` or `what_if_risk` result must carry the reading.

### L7. Re-fitting on each path is an open question
**Rule:** INFERENCE: for a strategy that fits parameters, it is unclear whether each path should re-run the fitting. No source read addresses this, and it decides what the distribution means. State the choice in `randomised` and `kept`.
**Why:** Re-fitting asks about the whole recipe. Not re-fitting asks about one frozen setting.
**Worked number:** Illustration: 2,000 paths × a 30-second fit is about 17 hours, so cost can push people into a choice they never state.
**Source:** INFERENCE.
**Enforced:** Written rule.

## M. Null tests

### M1. Bootstrap samples should satisfy the null
**Rule:** Bootstrap samples should satisfy the null hypothesis where possible. If they do not, the bootstrap statistics cannot be calculated in quite the same way as the real one.
**Why:** A test compares the real result to a no-edge world. A resampled world that still contains the edge is not that world.
**Worked number:** Illustration: with observed mean 0.03, resampled means centre near 0.03. To test zero, either compare with the mean subtracted or use `|mean* - 0.03|` against `|0.03 - 0|`.
**Source:** MacKinnon 2.
**Enforced:** Written rule. The known-answer gate measures the result.

### M2. A Monte Carlo test is exact only under conditions
**Rule:** A Monte Carlo test is exact only if the statistic is pivotal and alpha(B+1) is an integer. Small B loses power and depends on the random numbers. Going below 999 looks dangerous when run cost allows more.
**Why:** With B = 99 the p-value itself is noisy enough that a rerun can flip the decision.
**Worked number:** B = 999 at 1% rejects when the real statistic is among the 10 largest. At p = .05 the SE of p is 0.0219 for B = 99, 0.0069 for B = 999 and 0.0022 for B = 9,999.
**Source:** MacKinnon 2.
**Enforced:** `M2`. `mc_test_decision` refuses a count where alpha(B+1) is not an integer.

### M3. Shuffling autocorrelated series raises false alarms
**Rule:** Shuffling autocorrelated series destroys the autocorrelation. Random correlations come out artificially weak, so false positives rise.
**Why:** Two unrelated slow series often drift together for long stretches. After shuffling they do not, so the real overlap looks unusually large.
**Worked number:** This suite's negative control, on two unrelated AR(1) series with coefficient 0.98 and a 5% test: date shuffling gave 42.5% false alarms (SE 1.1 points, 1,900 repetitions). On tidy data, the same method gave 5.0%.
**Source:** Yuan-Shou intro.
**Enforced:** The known-answer suite's negative control must fail, or the audit does not run.

### M4. Surrogates each have conditions
**Rule:** Surrogate methods each have conditions. Random-phase needs a stationary Gaussian process. In one benchmark, every surrogate method tested except one failed in at least one stationary system, including stationary block bootstrap and cyclic permutation.
**Why:** No null is safe by name alone, so each must be tested on the kind of data it will meet.
**Worked number:** All but one of the benchmark's methods failed at least once; the source's exact counts were not extracted in the passages read. So a popular method is not a passed method.
**Source:** Yuan-Shou intro, results.
**Enforced:** `A5`. Only a recorded gate result gives `known_answer_passed`.

### M5. The truncated time-shift test
**Rule:** Shift one series against the other, count shifted correlations at least as strong as the real one (B), and use `u = B/(r+1)` with truncation radius r. If the shifted series is stationary and the null is independence, then `P(u <= alpha) <= alpha`. It works with any statistic and is conservative. The naive `B/(2r+1)` can overstate significance up to twofold. Deterministic trends need detrending first.
**Why:** A shift keeps each series' own dependence intact and only breaks their alignment.
**Worked number:** r = 100, B = 4: u = 4/101 = 0.040. The naive version gives 4/201 = 0.020, about twice as strong.
**Source:** Yuan-Shou results.
**Enforced:** Provided as a reference method in the known-answer suite. A conservative result passes as "too cautious", with power reported.

### M6. Use rank-based significance
**Rule:** Use rank-based significance, not "number of sigmas outside the error bar", which assumes a Gaussian distribution.
**Why:** A simulated null distribution is often skewed, and "3 sigma" then has no fixed probability.
**Worked number:** Rank-based: real result beats 990 of 999 simulations, so p = 10/1,000 = 0.01. No assumption about shape is used.
**Source:** Schreiber-Schmitz 3.
**Enforced:** `mc_pvalue` is rank based. The package has no sigma-based test.

### M7. Wrap-around surrogates can reject spuriously
**Rule:** Wrap-around surrogates can create spurious rejections when a series' start and end do not match.
**Why:** The jump where the end meets the start is a feature the real data never had.
**Worked number:** Illustration: a series running from 100 up to 300 has a -200 jump at the wrap, while its largest real daily move may be 5.
**Source:** Schreiber-Schmitz 4.5.
**Enforced:** Written rule.

### M8. Block bootstrap has two unavoidable problems
**Rule:** Block bootstrap has two unavoidable problems: dependence breaks at each join, and long blocks make samples look too much like the original. Finite-sample properties are generally not very good.
**Why:** Every choice of length trades one problem for the other, so the trade-off cannot be eliminated.
**Worked number:** Length 10 on 1,000 days means about 99 joins. Length 250 means about 3 joins, with resamples that have only about 4 independent pieces.
**Source:** MacKinnon, block bootstrap.
**Enforced:** Written rule. Half and double lengths are always shown.

### M9. Multiple tests invalidate ordinary p-values
**Rule:** Multiple tests invalidate ordinary p-values.
**Why:** Run enough tests and something will clear the bar by chance.
**Worked number:** 94 independent tests at 5%: 1 - 0.95^94 = 99.2% chance of at least one false alarm.
**Source:** MacKinnon 6, opening; Sullivan intro.
**Enforced:** Written rule. Deflation lives elsewhere in the engine.

### M10. Panel nulls must pass known-answer tests first
**Rule:** INFERENCE: time-shift nulls test independence of whole series. In a panel, a persistent stock trait can keep signal and answer aligned through a shift, so a high null score may not mean the score is luck. The panel case is not covered by what was read. Any null adopted must first pass a simulation study on data with a known answer, including persistent signals with zero true effect. A stock-relabel null has no source yet and must pass the same test.
**Why:** No read source supports these panel nulls, so only measurement can.
**Worked number:** Required precision: 1,900 repetitions at nominal 5%, which gives an SE of 0.5 points, across 4 data families.
**Source:** INFERENCE, building on Morris 4.2 (A5) and Yuan-Shou.
**Enforced:** `A5`, through the gate record.

## N. Stopping a run early

### N1. Continuous monitoring can stop too early
**Rule:** Continuous monitoring is vulnerable to early underestimates of variance and premature stopping, and the resulting loss of coverage is documented.
**Why:** Early in a heavy-tailed run, the big values have not arrived yet. The SE looks small and the rule stops.
**Worked number:** See N4: the same data reached 93.3% coverage with pilot 20 and 98.7% with pilot 1,000, so the early stage changes the answer.
**Source:** Stopping review 3.7, checklist step 4.
**Enforced:** `N8` gates all stop rules. This suite's naive running-SE rule with pilot 10 reached only 91.0% to 92.3% coverage against 95% on the known-answer data.

### N2. Two stages: a pilot sets the count, separate runs make the estimate
**Rule:** A pilot sets the run length, and a separate independent sample produces the estimate, at the cost of extra runs. Pilot runs are excluded from the final estimate and use separate streams.
**Why:** The final sample's size then does not depend on its own values, so the usual error formulas apply.
**Worked number:** Illustration: pilot of 200 gives sd 2. A target SE of 0.05 needs (2/0.05)² = 1,600 final runs, for 1,800 in all, and only the 1,600 count in the estimate.
**Source:** Stopping review 2.8; Glasserman 5.5.
**Enforced:** `N2`. `pilot_then_fixed` uses separate stream trees, and a final estimate fed pilot runs raises.

### N3. "It stopped moving" is risky
**Rule:** Rules that stop when a running estimate stops moving are risky. Glasserman shows a QMC running average plateau far from the true value, with the true value not crossed until much later.
**Why:** A flat line shows the average has stopped changing. It does not show that it is correct.
**Worked number:** Illustration: a running average of 0.040 steady for 5,000 runs while the truth is 0.050 passes a "stopped moving" rule with a 20% error.
**Source:** Glasserman 5.5.
**Enforced:** `N8` gates all stop rules.

### N4. No universal pilot size
**Rule:** No universal pilot size exists. A bigger pilot can help under moderate skew, but not always.
**Why:** The right pilot depends on the unknown tail.
**Worked number:** Lognormal with variance 1: coverage rose from 93.3% with pilot 20 to 98.7% with pilot 1,000. At variance 4, coverage stayed near 84% whatever the pilot.
**Source:** Stopping review 2.5, numerical section.
**Enforced:** Pilot size is a plan field with no default.

### N5. Fixed-width guarantees are limited
**Rule:** With only finite mean and variance known, uniformly valid fixed-width guarantees are impossible in general. They also remain limited under dependence that cannot be characterized.
**Why:** A rare huge value can always be hiding beyond the sample.
**Worked number:** Illustration: an outcome of 1,000,000 with chance 1 in 1,000,000 adds 1 to the mean and is missed by about 37% of runs of a million repetitions.
**Source:** Stopping review, checklist steps 3, 5.
**Enforced:** Written rule.

### N6. Pass rates allow a fixed count with Hoeffding bounds
**Rule:** Pass rates are bounded, so Hoeffding-type bounds give a fixed run length in advance with no stopping rule. They are distribution-free but conservative.
**Why:** Bounded values cannot hide huge outliers.
**Worked number:** For a pass rate within ±1 point at 95%: n = ln(2/0.05) / (2 × 0.01²) = 18,445. The binomial SE route at the worst case needs about 9,604, so Hoeffding costs about twice as much.
**Source:** Stopping review, checklist step 3.
**Enforced:** Written rule.

### N7. Stopping is safer when the decision cannot change
**Rule:** For a yes/no test, stopping is safer when the decision cannot plausibly change.
**Why:** A result that is nowhere near the bar does not need precision.
**Worked number:** With B = 19 and at least 5 exceedances, the test will not reject at 5%: 5/19 = 26%, far from 5%.
**Source:** MacKinnon 2, Davidson-MacKinnon procedure.
**Enforced:** Written rule. Any such rule still goes through `N8`.

### N8. Fixed from a pilot is the safe default; any adaptive rule must be tested
**Rule:** INFERENCE: a fixed run length chosen from a pilot is the safe default. Any adaptive rule must report coverage from a simulation study of that rule, on all four known-answer families. A rule keyed to one metric gives no assurance for the others.
**Why:** The sources show adaptive rules can lose coverage, and which data hurts them depends on the rule.
**Worked number:** Required: coverage measured over 1,900 repetitions per family, or an SE of 0.5 points at a 95% target, on 4 families.
**Source:** INFERENCE, from N1-N5.
**Enforced:** `N8`. `RunPlan` refuses a stop rule without a gate record passing on all four families.

## O. Further rules from Glasserman

### O1. Compare estimators by variance × cost
**Rule:** Compare unbiased estimators on variance per replication times expected computing time per replication. This does not change if replications are bundled.
**Why:** What matters is error for a given computing budget.
**Worked number:** Bundling 10 runs: variance falls to 1/10, and cost grows to 10 times, so the product does not change.
**Source:** Glasserman 1.1.3.
**Enforced:** Written rule.

### O2. Some bias does not shrink with more runs
**Rule:** Reducing variance is pointless if the run converges faster to a wrong value. Some bias does not shrink with more replications: model discretization, payoff discretization and nonlinear functions of means.
**Why:** More repetitions shrink the SE, leaving the bias standing out more clearly.
**Worked number:** Illustration: bias 0.02 with SE 0.05 at 100 runs. At 10,000 runs, SE is 0.005 and the bias is unchanged, so it is now 4 times the SE and intervals nearly always miss.
**Source:** Glasserman 1.1.3.
**Enforced:** `GeneratorCard.known_bias` must be stated.

### O3. A discrete maximum underestimates the continuous one
**Rule:** A maximum read from discrete dates almost surely underestimates the continuous maximum. INFERENCE: drawdown or stop-loss evaluated on coarse paths may be understated, so the path frequency must match what the strategy reacts to.
**Why:** The real extreme can happen between the observations.
**Worked number:** Illustration: a stop at -5% and a daily close of -4% after an intraday low of -6%. Daily paths show no stop. The real strategy was stopped.
**Source:** Glasserman 1.1.3, Example 1.1.2. The drawdown reading is INFERENCE.
**Enforced:** `GeneratorCard.time_step` must be stated.

### O4. Reuse random numbers carefully
**Rule:** Arbitrary seeds can produce overlapping subsequences. Careful stream splitting is essential in parallel runs. To compare settings, reuse random numbers for the same purpose, for example one dedicated subsequence per asset.
**Why:** Comparisons stay synchronized only if each purpose always uses its own stream.
**Worked number:** Illustration: adding asset 11 of 11 shifts all later draws in a shared stream. With one stream per asset, assets 1 to 10 see identical numbers.
**Source:** Glasserman 2.1.3.
**Enforced:** `rng.py` gives each repetition its own stream, and a routine can spawn more from it.

### O5. Antithetics: confidence interval from pair averages
**Rule:** Antithetics reduce variance only if paired outputs have negative covariance. Monotone mappings suffice, though these are rarely exact. The confidence interval uses pair averages. It rarely gives much reduction, and harm is possible but not common.
**Why:** The pair average, not the single value, is what is independent.
**Worked number:** Pair-average variance is (var + cov)/2. With var 1 and cov -0.2 it is 0.4 against 0.5 for two independent draws, a modest 20% gain.
**Source:** Glasserman 4.2, 4.7.
**Enforced:** `J4`.

### O6. Moment matching needs independent batches
**Rule:** Moment matching changes the law of the simulated process and typically adds bias of order 1/n. It also makes observations dependent, which complicates error estimates. One fix is k independent batches, each matched separately. Scaling increments preserves independent increments where scaling levels does not. This refines B4.
**Why:** After matching, every draw depends on all others in its batch, so only batch averages are independent.
**Worked number:** Illustration: 10 batches of 1,000 give 10 independent means. The SE is sd(batch means)/√10, using 9 degrees of freedom and not 9,999.
**Source:** Glasserman 4.5.
**Enforced:** `O6`. Error functions refuse unbatched moment-matched runs.

### O7. Plain QMC lacks an error estimate
**Rule:** Plain QMC lacks a simple error estimate. Randomized QMC run as independent replications gives valid intervals. Sobol is reported as the most effective QMC for finance, and early coordinates should go to the most important randomness.
**Why:** QMC points are deliberately not random, so random-sampling formulas do not apply.
**Worked number:** Illustration: 20 independent randomizations of 1,000 points give 20 independent estimates, and SE = sd/√20.
**Source:** Glasserman 5.4, 5.6.
**Enforced:** Written rule. QMC is out of scope for this build.

### O8. VaR is a quantile
**Rule:** VaR is a quantile. Its CLT depends on the density at that quantile. Interpolating the empirical distribution generally improves the estimate. VaR is not always subadditive, whereas the conditional excess avoids that problem.
**Why:** VaR can penalise diversification in some cases.
**Worked number:** Illustration: 2 independent bonds, each with a 4% chance of losing 100. Each one's 95% VaR is 0. Together, the chance of some loss is 7.84%, so the joint 95% VaR is 100, more than 0 + 0.
**Source:** Glasserman 9.1.
**Enforced:** `E5` handles the interval. The rest is a written rule.

### O9. Historical simulation has gaps in the tails
**Rule:** Pure historical simulation has gaps in the tails. Fitting or smoothing the tail avoids that artefact.
**Why:** Beyond the largest loss seen there is no data, and between the largest few there are big jumps.
**Worked number:** Illustration: with 500 days, the 99.5% loss is about the 3rd largest. Moving to 99.9% has nothing to read: only 1 point is beyond 99.8%.
**Source:** Glasserman 9.1.2.
**Enforced:** Written rule.

### O10. Each generator declares its probability measure
**Rule:** Risk uses the real-world probability measure, while pricing uses risk-neutral. Historical data bears directly on the former. Each generator must declare which it represents. A risk-neutral generator cannot be used in a Luck test or What-if risk, even with an override.
**Why:** Risk-neutral paths drift at the interest rate by construction, so they cannot describe how a real market moves.
**Worked number:** Illustration: stock with real drift 8%, rate 5%. A risk-neutral generator gives drift 5% regardless, so a strategy's return on those paths is off by the 3% risk premium.
**Source:** Glasserman 9.1.1.
**Enforced:** `O10`. Cannot be overridden.

### O11. Kurtosis is incomplete; do not hard-code a tail target
**Rule:** Kurtosis is an incomplete tail measure. A normal mixture can reach arbitrarily high kurtosis without genuine heavy tails. Finite data cannot settle questions about extremes. This supports I3. Sources differ on the tail index: Cont reports about 2-5, Glasserman 3-7, so do not hard-code a target.
**Why:** A mix of a quiet and a wild normal has high kurtosis but still thin tails.
**Worked number:** A 99%/1% mix of normals with standard deviations 1 and 10 has kurtosis 3 × (0.99 + 0.01 × 10,000) / (0.99 + 0.01 × 100)² = 3 × 100.99 / 3.96 ≈ 76.5. That is very high, while every tail is still normal.
**Source:** Glasserman 9.3.1; Cont.
**Enforced:** `I3`. Limits are always the user's.

## Q. Project rules from the spec

These do not come from a published source. They are decisions recorded in `SPEC.md` section 4 and are listed here so each has an ID that a failure can name.

### Q1. Use the four check names
**Rule:** A result uses one of the four check names, and never "Monte Carlo" as its label.
**Why:** "Monte Carlo" has meant different things in this project, and a label should say what question was answered.
**Worked number:** 4 names are allowed. Any label equal to "Monte Carlo", in any case, is refused.
**Source:** Project decision, SPEC section 4.
**Enforced:** `Q1`.

### Q2. Stability checks show the range first, with fixed wording
**Rule:** A Stability check shows the range first. Any clearing rate carries this fixed wording: "Share of reshuffles clearing the bar. This is not the probability the edge is real; reshuffles centre on the observed score."
**Why:** A clearing rate reads like the chance the edge is real. See D3.
**Worked number:** Illustration: "range 0.01 to 0.05" comes first; "97.7% clearing" comes after, with the wording.
**Source:** Project decision, SPEC section 4, based on D3.
**Enforced:** `Q2`.

### Q3. Price-free results carry the fixed line
**Rule:** Results from price-free data carry: "no prices, no costs, no capacity: not evidence a strategy makes money".
**Why:** A good ranking score is not a profit.
**Worked number:** Illustration: a score of 0.03 has 0 cost and capacity information in it, however precise it is.
**Source:** Project decision, SPEC section 5.2.
**Enforced:** `Q3`.

### Q4. Overrides need a rule, a reason and an approver
**Rule:** `Override(rule_id, reason, approved_by)` lets a run continue past a broken rule. An empty reason or approver raises. Overrides are saved in results and shown on the report. Sealed-date and risk-neutral misuse cannot be overridden.
**Why:** Stopping should be the default, and every exception should leave a trace.
**Worked number:** Illustration: 1 override on a run appears 2 times: in the report text and in the JSON list that a gate can read.
**Source:** Project decision, SPEC section 5.2.
**Enforced:** `Q4`.

### Q5. Agents cannot approve overrides
**Rule:** Each run declares `actor` as `human`, `agent_assisted` or `agent_unattended`, with no default. Under `agent_unattended`, an override counts only if it was loaded from the frozen spec a human supplied. This is a guard against mistakes, not tamper-proofing.
**Why:** Otherwise an unattended agent could type its own reason past any rule.
**Worked number:** Illustration: 2 overrides, 1 from the frozen spec and 1 created during the run: the first is accepted and listed, the second stops the run.
**Source:** Project decision, SPEC section 4 (author's default).
**Enforced:** `Q5`.

### Q6. Sealed dates cannot be touched
**Rule:** A learning window touching a declared sealed date raises, and cannot be overridden. Any overlap counts, including a single day.
**Why:** Sealed data is the last honest test. Once a generator has learnt from it, it is spent.
**Worked number:** Illustration: learning window ending 2024-01-02 with a seal starting 2024-01-02 overlaps by 1 day, and stops the run.
**Source:** Project decision, SPEC section 4.
**Enforced:** `Q6`. Cannot be overridden.

### Q7. Judgement values are never invented
**Rule:** Realism limits, the maximum failed share and similar judgement values come from the supplied spec or a human. If one is missing, the run stops. There are no defaults.
**Why:** No source gives universal values, and an invented value hides a decision nobody made.
**Worked number:** Illustration: a max failed share of 1% and 5% lets through 20 and 100 failures on 2,000 runs. Which is right is a judgement call, so no number is assumed.
**Source:** Project decision, SPEC section 4 (author's default).
**Enforced:** `Q7`.

### Q8. Saved results must be intact
**Rule:** `check_results` fails a saved result on a code-hash, field or count mismatch where it can detect one.
**Why:** A gate relies on the saved file, so edits or truncation must not pass quietly.
**Worked number:** Illustration: a result claims 1,900 runs and 12 failures, yet lists 11. That mismatch of 1 fails it.
**Source:** Project decision, SPEC section 6.
**Enforced:** `Q8`.

### Q9. Already-opened test data is recorded and labelled
**Rule:** Already-opened test data may be used. It is recorded in the plan and labelled in results.
**Why:** Data already looked at cannot give a clean first-time test. A reader should know.
**Worked number:** Illustration: a result on 3 opened years carries 1 label saying so. No number changes, only how it may be read.
**Source:** Project decision, SPEC section 4.
**Enforced:** `Q9`.

## P. Reference tier for a bigger build (reference, not rules)

Section P is reference only. It comes from Glasserman's table of contents, and those chapters have not been read. Read the chapter before building from it.

| Area | Where | Possible use later |
|---|---|---|
| Path models: jumps, square-root diffusions, Gaussian short rates, forward rates | Ch 3 | New generators, more asset classes |
| Control variates, stratification, Latin hypercube, importance sampling | Ch 4 | Faster runs, rare losses |
| Discretization, barrier and extreme interpolation | Ch 6 | Path-dependent strategies, intraday stops |
| Sensitivities: finite difference, pathwise, likelihood ratio | Ch 7 | Greeks, parameter sensitivity of a strategy |
| American options | Ch 8 | Optional exercise, including early-exit decisions |
| Delta-gamma risk, heavy-tail risk, credit | Ch 9 | Options books, tail and credit risk |

INFERENCE on what this asks of the design: a generator declares its probability measure, time step and discretization, an estimator declares its known bias, and new models plug in without changing how results are scored or reported.

## Not checked

Flagged, not assumed. These limits apply to everything above.

- **Glasserman chapters beyond those listed:** see section P. The book targets pricing and risk. Its index has no strategy backtesting entry in what was searched, and a keyword search found no block-bootstrap or backtest methods.
- **Primary papers not obtained:** Politis and Romano (1994); Kunsch (1989); Bollerslev (1986); Engle (2001). Block methods are described here through Politis, Politis-White and MacKinnon. GARCH appears only through Cont, Brock et al. and Glasserman.
- **Hall and Wilson (1991):** the hosted copy returned 404. M1 rests on MacKinnon. A search summary says a later paper disputes the first guideline, which was not read.
- **Bailey et al., *The probability of backtest overfitting*:** the download was blocked. It may bear on section L.
- **Evidence for reading strategy metrics across generated paths as evidence of an edge:** none found, but the search was limited to a few queries. Preprints arXiv 2209.04895, 2007.04838 and 1811.06766 remain unread.
- **Stopping rules cited through a review:** Singham (2014), Chow and Robbins, and Glynn and Whitt (1992) were not read directly. The review is a preprint, and its section on multiple outputs was not read.
- **Null tests on panels:** nothing read covers time-shift or relabel nulls for stock-by-date panels. The time-shift proof itself was not read.
- **Quasi-Monte Carlo:** rests on parts of Glasserman 5, from 2003. Later results are unchecked.
- **Multi-asset blocks:** keeping dates aligned across assets while resampling is not covered by what was read.
- **Owen chapters 4, 5, 6, 9, 10:** not read beyond keyword search.
- **Koehler's survey count:** routes disagree (8 of 223, or 8 of 323), so it is not cited.
- **Citation pages:** Politis-White and Sullivan were read from pre-publication versions. Check against published text before quoting page numbers.
- **Details the block-length papers leave open:** the Politis-White text extraction drops square-root signs, and the papers do not state the lag offset, the cap on M or the cap on the result. `blocks.py` follows the authors' published corrected code (`opt_block_length_REV_dec07.txt`, https://public.econ.duke.edu/~ap172/code.html, read 2026-11-09), which is what produced Patton Tables 1-4.
