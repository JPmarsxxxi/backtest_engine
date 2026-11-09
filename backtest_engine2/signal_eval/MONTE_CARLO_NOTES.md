# Monte Carlo notes: signal_eval and the backtest engine (working notes, 2026-11-08)

Not a decision record. Nothing here is approved. Any build from these notes needs an entry in `MODULE_WALK.md`
(signal_eval) or `SPEC.md` (backtest-routine) first, with the user's call and the date.

## 1. "Monte Carlo" means two different things here

Monte Carlo = run something thousands of times with randomness and count what happens. What is randomised decides
what question is answered.

| | Grader check | Strategy check |
|---|---|---|
| Randomises | fake datasets where the true answer is known | alternate versions of the history |
| Asks | does the scoring tool report the truth? | how often does the strategy clear its bar? |
| Example | feed pure noise, the tool must say about 0 | F3's extra stays >= 0.005 in 97 percent of alternate histories |
| signal_eval today | yes (section 2) | no (section 4 is the proposal) |
| backtest engine today | partly (generator validator, probes) | yes (section 3) |

The user's mental model of Monte Carlo is the strategy check. signal_eval's current Monte Carlo is only the grader check,
and its reports did not say so clearly. Say which one is meant every time.

## 2. What signal_eval's Monte Carlo does now (grader check)

Code: `signal_eval/simulation/` (`makers.py` fake data, `validator.py` fake-vs-real check, `selftests.py` A1-A7,
`power.py`, `harness.py`). The routine runs it per block in `backtest-routine/lib/score.py` `score_montecarlo` (D-Q12).

- **Fake data** at the real block's size: same Fridays, median stocks, five answer buckets 5/20/50/20/5, and a 12-week
  answer overlap fitted to the real answers (D59).
- **Validator:** is the fake data like the real data (bucket mix, overlap, stocks per Friday, group mix)? If not,
  everything below is marked untrusted.
- **Self-tests:**
  - A1: pure noise must score about 0. A1 coverage: the error bands hold about 95 percent.
  - A2: a planted edge must be found.
  - A3: a signal that peeks at the answer must be caught.
  - A4: false-alarm rates for fresh and persistent signals.
  - A5: a noisy copy of the baseline must add about 0 extra.
  - A6: a country-only signal must add about 0 after neutralising.
  - A7: tied answers are handled exactly.
- **Power:** plant an edge of known size (0.005, 0.01, 0.02, 0.04) many times and count how often it is caught. Answers
  "if there were an edge this big, would we see it?"
- **Block-resampled null:** each candidate's answers are moved in time in 12-week blocks, and the real score is compared
  against that "luck" distribution. **Not usable for slow-moving signals.** Each stock keeps its own answers, so its old
  answers still line up with today's slow signal, and the "luck" score comes out ABOVE the real one. Examples: F3 real
  0.0048 vs null 0.047 on TEST; the base model's null is centred near -0.04. The stock-relabel null (approved, not
  built) is meant to replace it.

### Known issues found so far

- **A5 bias: FIXED (D60, 2026-11-07).**
  - The extra score removed a straight line in the baseline's rank; the relation is curved, so some baseline leaked
    into "extra" (+0.0015 on a pure copy).
  - It now removes a 10-piece bendy line (`_rank.row_partial_pwl`, `engine.EXTRA_PIECES = 10`, fixed, never tuned).
  - A5 now passes in every block. All candidate extras moved by less than 0.001.
- **Validator counts unresolved Fridays as empty: OPEN.**
  - On TEST, 13 Fridays have no answer yet, so the real average bucket share is diluted by 0.5 x 13/408 = 0.016, the
    exact "bucket_shares" gap.
  - The fake is fine: it matches to 0.0002 on resolved Fridays.
  - Fix: leave out dates with no answers. Needs the user's call.
- **Group maker uses 8 equal fake countries: OPEN.** Numerai has 43 countries, US about 41 percent. Country mix gap
  0.24-0.28 against a 0.05 limit, so A6 is untested on Numerai.
- **Persistence (D58): OPEN, deferred.** For slow signals the printed t is about 1.3 times too big. Future build: a
  null that matches the signal's own rank autocorrelation.

## 3. What the backtest engine's Monte Carlo does (strategy check, needs prices)

Code: `backtest/simulation/` (about 4,500 lines; surveyed, not yet read in depth; the new chat should read it). The
centre is `mc.py` `MonteCarloEngine`:
1. Make N alternate price-return histories with one or more generators.
2. Run the real strategy on every path, with costs and liquidity limits.
3. Collect per-path metrics (Sharpe, Sortino, Calmar, drawdown, VaR/CVaR, returns, costs, hit rate, turnover, ...) into
   distributions per generator.

Generators (`generators.py`):

| Generator | Keeps from the real data |
|---|---|
| Gaussian / SobolGaussian | average and volatility only |
| Permutation | real day sizes, but streaks destroyed |
| HistoricalReplay | real contiguous slices |
| BlockBootstrap | real days and short streaks (stationary bootstrap, geometric block lengths) |
| Garch | volatility bunching and fat tails |
| Multivariate / SobolMultivariate | how assets move together |

Other parts:
- **Adapters** (`adapters.py`): jump overlay (sudden crashes), antithetic paths, Lambert-W fatter tails.
- **`validator.py`:** checks generated paths against real returns (QQ, tails via a Hill index, autocorrelation).
- **`probes.py`:** fixed synthetic worlds (iid, momentum, mean reversion, vol clustering, jumps, cross-section) that
  show what a strategy depends on. `fingerprint.py` and `auto_select.py` pick generators from that.
- **Plumbing:** `adaptive.py` (run until the standard error is small enough), `batch.py`, `cache.py` (reuse path
  tensors; the same seed gives the same paths, so strategies are compared on identical paths).

**Why it cannot run on the Numerai candidates:** it simulates prices and replays trades. F1-F5 are rankings scored
against Numerai's answers, with no prices, and Numerai hides stock identities (ticker-to-price matching is out of scope,
D9). The route to it for nameable, priceable stocks is signal_eval's price hand-off into the engine (D56).

## 4. Proposal: a price-free strategy check in signal_eval (not approved)

We do have a full history without prices: for each stock and Friday, the signal values and Numerai's answer (a bucket
of how the stock did over the next 12 weeks against other stocks). About 6,000 stocks x 720 Fridays. Alternate
histories can be built from that.

**Option 1. Reshuffle time (block bootstrap over Fridays).**
- How: draw random 12-week stretches of real Fridays, with repeats, until the window length is reached, then rescore.
  Signals and answers stay together.
- Each Friday's score depends only on that Friday, so this equals bootstrapping the weekly score series. Fast:
  seconds, 10,000 reps.
- Answers: would it still clear the bar under a different mix of good and bad periods?
- The price-free equivalent of the engine's BlockBootstrap generator.

**Option 2. Reshuffle stocks (bootstrap over stocks).**
- How: each alternate history draws a random set of stocks with repeats and rescores every Friday.
- Answers: does the edge depend on a handful of stocks, or does it hold across the market?
- Slower: a full rescore per draw (about 6,000 stocks x 400 Fridays; the D60 extra does a small least-squares fit per
  Friday). A few hundred draws per window, about 1-2 hours.
- Open question: draw the stock set once per history, or per 12-week block?

**Option 3. Invent histories from a model (GARCH-like for answers): rejected.** You would have to build in how strongly
the signal predicts the answer, which is the very thing being tested, so the result echoes the assumption. That is
also why the fake-data makers can only test the grader.

**Proposed output,** per strategy and per window, for time and for stocks:
- the share of alternate histories with extra >= 0.005 and t >= 1.96 (the EDA rule);
- the spread (5th to 95th percentile) of the extra score.

Reading: holding about 95 percent under both means the edge is spread over time and stocks. 60 percent under time and
30 percent under stocks means it leans on a few names.

**Caveats:**
- It only rearranges history that happened. It cannot create a crash that never occurred.
- t inside each draw still carries the D58 persistence bias.
- The block length (12 Fridays, the answer horizon) must be written down before looking, not tuned.

**Decisions for the user:**
- Build 1 and 2? Thresholds, number of draws and block length to be fixed in MODULE_WALK before any run.
- How it sits beside the engine's Monte Carlo: one shared vocabulary in the reports ("grader check" vs "strategy
  check")?

## 5. Where things stand (2026-11-08)

Corrected extra over the benchmark (D60), with t in brackets. Rule: extra >= 0.005 and t >= 1.96.

| | C1 | C2 | C3 | VAL | TEST |
|---|---|---|---|---|---|
| F3 top-300 | +.0088 (4.68) | +.0086 (5.54) | +.0131 (8.41) | +.0139 (5.39) | +.0097 (8.85) |
| F2 size | +.0087 (6.44) | +.0060 (8.06) | +.0070 (5.50) | +.0084 (8.12) | +.0045 (5.03) |
| F1 momentum | +.0157 (6.66) | +.0093 (6.18) | +.0103 (5.01) | +.0026 (1.08) | +.0071 (4.74) |
| F5 charisma | +.0187 (5.31) | +.0119 (6.06) | +.0070 (1.96) | +.0082 (2.98) | +.0024 (1.54) |
| F4 strength | +.0069 (2.37) | +.0077 (3.84) | +.0084 (2.73) | +.0045 (1.76) | +.0023 (1.47) |

- TEST was opened once by the user (2026-11-06) and is spent for F1-F5. The `_test_d60` run is a labelled method
  correction.
- Runs: `C:\Users\User\backtest-routine\runs\2026-11-07_*_d60` (the newest), the older `2026-11-06_n-eda-numerai*`, and
  `2026-11-05_n-base-lgbm_d59`.
- Uncommitted:
  - signal_eval (branch `signal-eval-build`): D60 code, tests/test_d60.py, MODULE_WALK D60, BUILD_LOG, this file.
  - backtest-routine (branch `signal-eval-pipe`): SPEC D-Q13/D-Q14, tools/open_test.py, specs/n-eda-numerai/, the runs,
    BUILD_LOG.
- Queue:
  - the stock-relabel null (approved);
  - the validator empty-date fix (user's call);
  - the group-maker country mix (user's call);
  - this proposal (user's call).
