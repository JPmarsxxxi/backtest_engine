# Skill - generators for simulated markets (`mc_generators`)

> Read this whole file before choosing, fitting or describing a generator. You need no memory of how this package was built. It covers generators only: the run around a generator (which check, the plan, the seed, the run count) is governed by `mc_standard/SKILL.md`, which you must also read. Measured evidence for each generator is in `known_answers/RECORD.md` and `COMPARISON.md`.

---

## When to load

- A task needs made-up market data: a luck test's null, a what-if risk run, or a tool check on data with known features.
- A task asks for "a simulation", "synthetic paths", "a bootstrap" or "a fitted model of the market".
- A generator refused a fit (`FitRefused`) and you need to know what to do.
- You are about to read a result that came from generated data.

**Status.** The backtest-routine runs the frozen selection through `MonteCarloEngine` (below) in every run with a
Monte Carlo section; the old `backtest/simulation` was removed on 2026-11-21. Do not edit old code to wire it in.

---

## 1. The one rule that matters most

**The generator, and every setting below that is marked "human or spec", comes from the human, the spec, or the frozen selection (`selection.select`). Never by judgement, and never because it makes a result pass.** The frozen selection is an approved rule, not a choice: it diagnoses the data's features with stated tests, keeps the generators the known-answer record shows hold a 5% false-alarm rate on every feature found, chooses their settings by stated tests, and is frozen (sha256) before any result is seen (`selection/SPEC.md`). Run every null it lists, side by side; never drop one, pick "the best", or combine their p-values. If the task does not settle a generator or setting and no frozen selection exists, stop and ask. If nobody can answer, follow `mc_standard/SKILL.md` section 7 (write `DECISIONS_NEEDED.md` and stop).

You may *explain* which generator fits a question (section 2), so a human can choose. Choosing for them when the task is silent is inventing a value. A task that describes features rather than naming a generator ("jumps, independent across stocks") does not settle it: propose the generator the table gives, or run `selection.select`, and get the human's yes before fitting.

Selection API (`mc_generators.selection`): `train_data(...)` -> `diagnose`, `eligible` (record only), `choose_settings`, `select` (all three, JSON) -> `freeze(selection, folder)` (sha256) -> `load_frozen(folder, sha256)` -> `make_blocks(dates, block=, fit_only=)` -> `walk_forward_nulls(...)` (weighted refits before each block, Besag-Clifford sequential p-value, h = 10, cap ceil(h/alpha_K) - 1). Rows may be ISO dates or ISO date-times (intraday bars).

**Running a strategy over generated paths: `MonteCarloEngine`** (`source: mc_generators/engine.py:112` (`class MonteCarloEngine`)).
The one runner for a strategy's statistic over generated paths, for any caller (the routine imports it and keeps no
copy). `MonteCarloEngine.from_frozen(folder, sha256, workers=)` -> `price_nulls(returns, {label: weights}, block=,
fit_only=, k_cum=, bars_per_year=, recompute=None)` (fixed-signal null; `recompute` adds the recomputed-signal null when
`reads_prices_only` says the signal needs only the prices) or `score_nulls(answer, {name: signal}, block_ranges, ...)`
for panels -> `realism(returns, draws=, block_length=, stretches=)` (do each null's generated tails - the GEV shape of block maxima - match
the real data's? reported, never a stop) -> `save(results_path, out)`, `tables(out)`, `report_md(body)`. Every null on every
block, no combined p-value. Usage in a notebook: `skills/10-simulation.md`.

---

## 2. Which generator answers which question

Every generator is two objects: a spec with stated settings, then `spec.fit(...)` (or `spec.direct(...)` for a stated model), which gives a fitted generator with `.card`, `.fit_record` and `.sample(rng, n_steps=...)`. Output is always **log returns**, shape `(n_steps, n_assets)`.

| If the question needs... | Generator | Keeps | Breaks (read results with this in mind) |
|---|---|---|---|
| A null with no time structure, each date's cross-section kept | `iid_resample` | each date's cross-section; marginals, drift, volatility | all time order: autocorrelation, slow signals, clustering |
| The same, as an exact shuffle (no repeats) | `permutation` | cross-section; the exact set of rows | time order. Path at most as long as the data |
| A null that keeps time dependence up to a length | `block_bootstrap` | cross-section; dependence within blocks | dependence across block joins |
| A plain normal model of returns | `gbm` | mean, variance, correlation | fat tails, clustering, skew; the drift is barely pinned down |
| Fat tails and tail dependence, no clustering | `student_t` | mean, covariance, heavy tails, tail dependence | clustering; one tail index for every asset; skew |
| Jumps and skew | `merton_jump` | jumps, heavy tails, skew | clustering; the jump rate is poorly pinned down |
| Volatility clustering, one asset at a time | `garch` | clustering; fat conditional tails with the t or resampled law; asymmetry if on | links between assets (normal and t laws); a little persistence |
| Clustering plus correlation that moves | `dcc` | clustering per asset; time-varying correlation | structural breaks in correlation |
| Calm and wild regimes that last (one series) | `regime_switch` | regime persistence; fat tails from mixing | clustering inside a regime; slow decay of absolute-return autocorrelation; stays are memoryless |
| Stock-by-date panels, keeping same-date links | `panel_date_blocks` | same-date links; structure inside a block | links across block joins |
| Panels, keeping each stock's history | `panel_stock_resample` | each stock's history | shared date shocks (bands too narrow) |
| Panels with stock and date clustering | `panel_two_way` | both clusterings under Menzel's additive model | time order (dates exchangeable) |

The card's `keeps` and `breaks` are generated from a fixed table (`claims.py`) that the tests measure, so the card is the authority for a fitted generator. A luck test on slowly moving data needs a generator that keeps time order (a block method with a long enough block); generators that break time order give far too many false alarms there.

`source: mc_generators/resample.py:44` (`class IidResample`), `source: mc_generators/resample.py:71` (`class Permutation`), `source: mc_generators/resample.py:176` (`class BlockBootstrap`), `source: mc_generators/gaussian.py:50` (`class Gbm`), `source: mc_generators/heavy.py:135` (`class StudentT`), `source: mc_generators/jumps.py:91` (`class MertonJump`), `source: mc_generators/garch.py:288` (`class Garch`), `source: mc_generators/dcc.py:312` (`class Dcc`), `source: mc_generators/regime.py:256` (`class RegimeSwitch`), `source: mc_generators/panels.py:39` (`class PanelDateBlocks`), `source: mc_generators/panels.py:77` (`class PanelStockResample`), `source: mc_generators/panels.py:110` (`class PanelTwoWay`)

---

## 3. Every setting and who supplies it

No setting has a default. A missing one raises `CheckFailure` Q7; an unknown value raises `FitRefused` `bad_setting`. "Human or spec" means a judgement: never choose it yourself. "From the task" means copy what the task says.

| Generator | Setting | Allowed | Who supplies it |
|---|---|---|---|
| all `fit` calls | `dates`, `learning_window`, `sealed_dates` | one date per row; `[start, end]`; a list of single dates or closed `[start, end]` ranges (`[]` only if the spec says none). There is no open-ended range: "everything from 2019" needs an end date from the human (the last date that exists in their data is a fact to ask for, not to guess) | dates from the data; window and sealed dates: human or spec |
| | data passed to `fit` | only the rows inside the learning window. `fit` never trims: a row outside the window raises B3 and a sealed row Q6. Select the rows yourself from the dates the human named | from the task |
| `block_bootstrap`, `panel_date_blocks` | `method` | `stationary`, `circular`, `moving` | human or spec |
| | `block_length` | rows (dates), at least 1 and below the data length; for `stationary` the mean length. A block shorter than the data's memory (for panels, shorter than the answers' overlap) cuts that dependence; how much longer is a judgement | human or spec. `fit_record` shows a Politis-White suggestion and half and double; the suggestion informs, it does not decide (G7) |
| model generators (`gbm`, `student_t`, `merton_jump`, `garch`, `dcc`, `regime_switch`: everything that fits parameters) | `parameter_uncertainty` | `fixed` (one fit, as Brock et al.) or `refit_per_path` (each path refits a bootstrap of the data first) | human or spec |
| `gbm`, `merton_jump` | `singular_covariance` | `refuse` or `eigen` (factor the positive part; rank on the card) | human or spec |
| `student_t` | `nu_rule`, `nu` | `fit` with `nu=None`, or `fixed` with `nu > 2` | human or spec. 4 is not a default |
| `merton_jump` | `jump_dependence` | `independent` (Merton) or `common` (Press market-wide jumps; `direct` only) | human or spec |
| | `drift_form` | `expected_return` (Merton's alpha, compensated) or `log_drift` | human or spec |
| `garch`, `dcc` | `mean` | `constant` or `ar1` | human or spec |
| | `asymmetry` | `off`; `positive`: the extra term applies after **positive** shocks (the indicator as GJR's eq. 9 printed it); `negative`: it applies after **negative** shocks (the usual leverage form). The word names the sign of the shocks, not of the coefficient. "Indicator on negative shocks" means `negative` | human or spec |
| | `innovation` | `normal`; `student_t` (scaled to variance 1); `resampled` (the fitted standardized residuals redrawn by whole dates, Brock et al.'s bootstrap; for `dcc`, the de-correlated residuals) | human or spec |
| | `nu_rule`, `nu` | only with `innovation='student_t'`: `fit` with `nu=None`, or `fixed` with `nu > 2`; with other laws both must be `None` | human or spec |
| | `start` | the variance start: `unconditional` or `last_fitted` (not the start price of `to_prices`) | human or spec |
| `dcc` | all of the above | they govern the per-asset GARCH step (asymmetry acts there, not on the correlation `a`, `b`); the law applies to the de-correlated shocks | human or spec |
| `with_burn_in_check` | `master_seed`, `n_paths`, `n_steps` | the plan's seed; a run count and path length the human states (the worked example's 1,900 and 250 are illustrations). It flags the burn-in when the change from doubling it is beyond Monte Carlo error at 99% | plan or human |
| | `burn_in` | rows discarded, 0 or more | human or spec. The card shows the share of the start left; `with_burn_in_check` tests it |
| `regime_switch` | `n_states`, `n_starts`, `tolerance`, `max_iter` | whole numbers, a positive tolerance | human or spec. Compare numbers of states from fewer to more |
| | `state_law`, `nu` | `normal` (fit or direct) or `student_t` (direct only) | human or spec |
| | `start_rule` | `kmeans` or `persistent` (the repo's two start schemes) | human or spec |
| | `start_seed` | a non-negative integer for the repo's k-means++ starts | human or spec (in a luck test, draw it from the repetition's stream) |
| | `initial_state` | `stationary` (Hamilton) or `last_filtered` | human or spec |
| `sample` | `rng`, `n_steps` | a stream from `mc_standard`, a whole number | the run's plan: never seed inside |
| `sample_paths` | `master_seed`, `n_paths`, `n_steps`, `namespace`, `workers` | the plan's `master_seed`; `n_paths` from the plan's run count; `n_steps` from the question ("one year" must become a row count the human confirms); `namespace` is a free label naming the purpose (use a new one per purpose so streams never overlap); `workers` never changes results | plan or task |
| `to_prices` | `start` | a stated start price. Paths are log returns; prices are `start * exp(cumsum)`. Which drawdown (log or simple, peak to trough on which book) is the human's definition | human or spec |

**Luck tests on returns.** Pass the series the null must redraw (the returns or answers, never the signal) to `fit`, and draw paths as long as the observed data unless the plan says otherwise.

**Panels.** Pass the one panel to be redrawn (usually the answers, dates by stocks) to `fit`; the scores stay fixed and are not passed. Missing cells are refused (`missing_values`): filling or dropping them is the user's decision.

The card a generator writes is the one to put in the run plan's `generator_card` (`fitted.card.to_dict()`); its `learning_window` is the window you passed, so the plan's must match (B3).

---

## 4. A worked example (made-up data and settings)

```python
import numpy as np
from mc_standard import stream
from mc_generators.garch import Garch
from mc_generators.base import sample_paths

returns = np.random.default_rng(0).standard_normal((1500, 2)) * 0.01   # made-up stand-in for the user's data
dates = [...]                                                          # one ISO date per row, from the data
spec = Garch(mean="constant", asymmetry="off", innovation="resampled", nu_rule=None, nu=None,
             start="unconditional", burn_in=1000, parameter_uncertainty="fixed")   # every value from the human
fitted = spec.fit(returns, dates=dates, learning_window=[dates[0], dates[-1]], sealed_dates=[])
fitted = fitted.with_burn_in_check(master_seed=7, n_paths=1900, n_steps=250)        # result goes on the card
paths = sample_paths(fitted, master_seed=7, namespace="what_if", n_paths=1000, n_steps=250, workers=4)
plan_card = fitted.card.to_dict()
```

(On white noise like this, `garch` refuses the fit: there is no clustering to fit. That refusal is the right answer.)

For a realism and usefulness report on the user's own data, only on dates they named: `report.build_report(...)`, then `report.save_report(...)`. It shows real values, their stretch-to-stretch wobble and the generated range side by side, and flags where the real record sits outside, saying plainly when a generator makes risk look smaller. It gives no verdict; limits come from the plan. Every argument is the human's: `risk_statistics` (which statistics are risk measures, and which direction is riskier) and `fourth_moment_statistics` (which statistics depend on the fourth moment, such as kurtosis; an empty list if none) are not yours to decide. When a `garch` or `dcc` fit has no finite fourth moment, the named statistics are marked unreliable and flagged (Bollerslev Theorem 2). The card's known bias is printed in the report.

`source: mc_generators/base.py:199` (`def prepare`), `source: mc_generators/base.py:407` (`def sample_paths`), `source: mc_generators/base.py:419` (`def to_prices`), `source: mc_generators/garch.py:389` (`def burn_in_check`), `source: mc_generators/report.py:77` (`def build_report`), `source: mc_generators/report.py:204` (`def save_report`)

---

## 5. Refusals: what they mean and what to do

A refusal is the right answer, not an obstacle. **Never clamp, jitter, change a setting or switch generator to get past one.** Report it with its `found` values and ask the human. If the human then chooses a different setting or generator, that is their new decision: record it as theirs, keep the original refusal in the report, and never present the second fit as if the first had not been refused.

Which code you get depends on where the problem is. A maximum that sits on a model's own constraint (for example `a = 0`, `b = 0` or `a + b = 1` in DCC, `alpha = 0` or `omega` on its floor in GARCH, persistence of 1 or more, a regime transition probability of 0 or 1, meaning a state the fit never left or never entered, or a regime variance collapsed to the floor) is `constraint`: the model is wrong for this data at that edge. `not_identified` is used only for a t law's `nu` running off to infinity. `a = 0` cannot be "fixed": DCC has no such setting. Refusals raised inside a repetition count as failed repetitions under mc_standard's E8.

`mc_standard` failures you will meet here: Q6 (a sealed date is in the data; never overridable), B3 (data outside the stated learning window, or a held-out stretch that is not held out), Q7 (a setting is missing), G5 (a block length at least the data length), C4 (`sample` was not handed a numpy Generator).

<!-- REFUSAL TABLE: generated from base.REFUSALS by tests/refresh_skill.py -->
| Code | What it means | What to do next |
|---|---|---|
| input_shape | Input has an impossible shape or order | Pass returns as a (dates, assets) array of finite numbers, with one strictly increasing date per row. |
| missing_values | Input holds missing values | Filling them in, or dropping dates or assets, is the user's decision. Pass clean data. |
| constraint | The fitted values break the model's constraint | Do not clamp, jitter or retry with weaker settings to get past this. Report the refusal. A different generator, or different data chosen by the user, are the options. |
| not_positive_definite | A covariance or correlation matrix is not positive definite | Do not clamp, jitter or retry with weaker settings to get past this. If the matrix is singular because there are few dates, state singular_covariance='eigen' (rank goes on the card), or use fewer assets or more dates, as the user decides. |
| no_convergence | The optimizer did not converge | The last iterate is not a fit. Report the optimizer message; the user decides what to change. |
| negative_variance | A moment-matched variance came out negative | Press set such values to zero; this build never does. Report the refusal: the data cannot support this jump model at this length. |
| no_valid_root | The moment equations have no admissible solution | Report the refusal: no jump model of this form matches these cumulants. |
| too_few_assets | This generator needs more assets than were given | Use a one-asset generator (for example garch instead of dcc), as the user decides. |
| too_many_assets | This generator fits one series at a time | Pass one asset, or choose a multi-asset generator, as the user decides. |
| too_few_dates | Too few dates to fit this model | Use more dates inside the learning window, or a simpler generator, as the user decides. |
| not_identified | The likelihood has no interior maximum, so a parameter is not identified | Do not clamp, jitter or retry with weaker settings to get past this. Report the refusal with the profile shown; the user may fix the parameter or change generator. |
| unsupported | This combination has no source or tested code in this build | Use a supported setting; adding the missing method needs a source first. |
| path_too_long | A path longer than the data was asked of a generator that cannot make one | Ask for at most as many steps as there are dates, or choose a resampler that draws with replacement. |
| bad_setting | A setting has an impossible value | Correct the setting from the human or the spec; never invent it. |
<!-- END REFUSAL TABLE -->

`source: mc_generators/base.py:72` (`class FitRefused`), `source: mc_generators/base.py:91` (`def require`), `source: mc_generators/fitting.py:43` (`def factor_covariance`)

---

## 6. What the evidence says (read before relying on a generator)

These come from the known-answer record. Numbers and intervals are in `known_answers/RECORD.md` and `COMPARISON.md`.

- **Refusals are common where a model's feature is absent.** `garch` refuses data with no clustering; `dcc` refuses about half of fits when correlation does not move (`a` on its zero edge); `merton_jump` (Press's fit) refuses some datasets with a negative variance, more often at short lengths; `student_t` refuses data no heavier-tailed than normal. Short samples near integration (`alpha + beta` 0.99, 250 rows) are often refused.
- **Fitted GARCH persistence is biased down at short lengths**, as Bollerslev and Wooldridge report, so a fitted generator clusters a little less than the data.
- **When correlation does not move,** `dcc` is usually refused (`a` on its zero edge). The alternative a human may choose is `garch` with `innovation='resampled'`, which keeps same-date links between shocks.
- **Linked assets and luck tests.** "Linked" means one common shock moves many assets on the same date (high average correlation between assets). On data where one shock hits all assets and the signal leans on each asset's loading, almost all of a cross-sectional score's no-edge spread comes from each asset's realized mean. Any generator that refits per-asset means (all model generators here) or resamples around the data centres its null on that luck: too cautious, almost no power. A date permutation, or a stated model with zero means and the factor covariance kept, conditions on it correctly. When data are both linked and slow, the two needs conflict: permutation breaks time order, and block methods centre on the per-asset luck. No generator here satisfies both; say so and let the human choose, stating what the chosen one breaks.
- **None of this is a forecast.** A result under a generator is conditional on that generator (L6).

---

## 7. Hand-off check

Before you hand back a result that used a generator: is its card in the plan; are its `breaks` stated next to the result; is every refusal reported with its found values; did a human choose the generator and its settings? If any answer is no, fix it or stop and ask.
