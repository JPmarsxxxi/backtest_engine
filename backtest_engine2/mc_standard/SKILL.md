# Skill — Monte Carlo checks (`mc_standard`)

> Read this whole file before planning a run. It stands alone: you need no memory of how this package was built. For why a rule exists, with a worked number and its source, read the rule's entry in `mc_standard/STANDARD.md`.

---

## When to load

- Before any simulation, resampling, reshuffling, null test or synthetic-path run.
- When a user or spec asks for "a Monte Carlo". That phrase is ambiguous here, so first work out which of the four checks below it means.
- When a check raised a `CheckFailure`, or `check_results` failed, and you need to know what to do.
- Before reading any simulated result as a finding.

**Status.** `mc_generators` and `mc_generators.MonteCarloEngine` (the runner for a strategy's statistic over generated paths) are built on these checks. The old `backtest/simulation/` was removed on 2026-11-21 (its read-only copy in `audit/old_simulation` serves the audit only); `signal_eval/simulation/` still runs as it did, without these guards. Do not edit old code to add them.

---

## What you'll find here

1. Which check answers which question.
2. What you must never do.
3. Who supplies each plan value, and what each field means.
4. A complete worked plan for each check.
5. A complete run, from plan to saved result.
6. Every rule ID: what its error means and what to do next.
7. Unattended runs and overrides.
8. Function reference.

Run commands from `backtest_engine2`, or from the folder that holds a copied `mc_standard` snapshot.

---

## 1. Which check answers which question

| The user wants to know... | Check | `check_type` | Generator card? |
|---|---|---|---|
| Does this tool, test or generator tell the truth on made-up data where the answer is known? | Tool check | `tool_check` | If a data maker is used; may be either measure |
| Could this result have come from a stated no-edge world? Is it luck? | Luck test | `luck_test` | If it runs on a generator; `real_world` only |
| How much would this score move if the sample had come out differently? How wobbly is it? | Stability check | `stability_check` | Usually none; chunks of the data are reshuffled |
| If the market behaved like this stated model, how would this metric be spread? How bad could it get under that model? | What-if risk | `what_if_risk` | Required; `real_world` only |

How to tell them apart:

- **Is the truth known?** Yes: Tool check. A price with a closed-form answer is a Tool check too.
- **Is the question "could nothing be going on?"** Luck test.
- **Is the question "how precise is this number?"** Stability check. It centres on the observed score, so it never tells you whether an edge is real.
- **Is the question "how bad, assuming this model?"** What-if risk.
- **More than one question?** Write one plan per check.

**None of them can say a strategy makes money.** A result is always conditional on the plan's generator or null.

---

## 2. What you must never do

- **Never approve an override.** Only a human can. Do not write your own name, or an agent's, as the approver.
- **Never invent a plan value.** Realism limits, the maximum failed share, chunk length, pilot size, target error, the seed and sealed dates come from the human or the supplied spec. If one is missing, stop and ask. Do not use the example values below as if they were real.
- **Never read or use sealed dates**, not even to fit a generator or check realism.
- **Never read simulated results as evidence of an edge**, or as a forecast. Report the conditional reading the result carries.
- **Never retry with weaker settings** to get past a failure, and never edit a saved result.
- **Never label a result just "Monte Carlo".**

If a value is missing or a rule breaks and you are not sure what to do: stop, and ask. If nobody can answer (unattended, or an assisted run where the human is away), do not change `actor` to get past it: call `write_decisions_needed(failure, folder)` and stop (see section 7). "Use sensible numbers" does not change this, because those values are the human's decision.

**`RunPlan.load` passing does not mean a plan is complete.** It checks form and rules, and cannot judge free text. Never write a placeholder such as "not stated" or "unknown" to get a field through: treat the value as missing, and stop and ask.

---

## 3. Plan fields

A plan has no defaults, and every field must be present. Use `null` only where this table allows it. An unknown or misspelt field raises.

"Human or spec" means the value is a judgement: never choose it yourself. "From the task" means you may write it down from what the task says, in plain words, but must not make up its substance.

| Field | Plain meaning | Who supplies it | `null` allowed? |
|---|---|---|---|
| `check_type` | Which of the four checks | From the task, using section 1 | No |
| `plain_question` | The question, in one plain sentence | From the task | No |
| `randomised` | What changes between repetitions, including the method and whether any fitting is rerun | From the task | No |
| `kept` | What stays fixed between repetitions | From the task | No |
| `estimand` | The exact number being estimated | From the task | No |
| `run_count` | How many repetitions: `{"mode":"pilot_fixed","pilot_size":N,"target_error":E}`. A small pilot sets the count, and separate runs make the estimate. Or a stop rule with its passing gate record | Human or spec | No |
| `max_failed_share` | Largest share of repetitions allowed to fail before the run stops, from 0 to 1 | Human or spec | No |
| `master_seed` | The one seed for the whole run: a non-negative integer. Never the clock | Human or spec | No |
| `generator_card` | The card for any generator used. See below | From the generator's author or spec | Yes, if no generator is used |
| `learning_window` | `[start, end]` of dates any generator learnt from. Must match the card's | Human or spec | Yes, if nothing was fitted |
| `sealed_dates` | Every declared sealed date or `[start, end]` range. Use `[]` only if the spec says none exist | Human or spec | No |
| `uses_blocks` | Whether chunks of data are resampled. Must be `true` for a Stability check | From the method | No |
| `chunk_length` | Chunk length in rows. No default. `suggest_block_length` can inform it; it does not decide it | Human or spec | Yes, if `uses_blocks` is false |
| `comparison_lengths` | Other chunk lengths to report, such as half and double | Human or spec | Yes, if `uses_blocks` is false |
| `realism_limits` | `{statistic_name: [low, high]}` for generated data. No source gives universal limits | Human or spec | Yes, with no generator or in a Tool check. Required whenever a generator is used in any other check |
| `stretch_length` | Rows per stretch when showing how much the real data varies across its own stretches | Human or spec | Yes, when `realism_limits` is null |
| `uses_opened_test_data` | Whether already-opened test data is used. It is allowed, and it is labelled | From the data's history | No |
| `price_free` | Whether the data has no prices, so results carry the fixed line | From the data | No |
| `actor` | `human`, `agent_assisted` or `agent_unattended` | State the truth about this run | No |

**Who writes the card.** The generator's author or the spec. If the task describes the generator (its name, measure, time step and so on), copy those details as given: that is "from the task". Any card field the task does not give is missing, so stop and ask; never fill one in because the check needs a particular value (for example `measure` must be `real_world` in a What-if risk or Luck test, but you still may not write it unless it was stated). The only exception: for a Tool check on a made-up data maker you wrote yourself, you may write a card that describes what your code does. If the human supplied the data maker, the card is theirs.

**What counts as stated.** A value is stated when the task says it, in any words. "Draw made-up data fresh for each repetition" states that no opened test data is used; "the panel has no prices" states `price_free: true`. A value you would have to guess or reason your way to is not stated. When a task says "same as task X, but ...", every value of X it does not change counts as stated, except those it says are absent. If the task also says something was forgotten, or asks you to "use sensible numbers", do not carry anything over on your own: ask which values of X apply. A short description given as the generator's name ("my fat-tailed model") counts as its `name`; write it as given.

**If the task is silent.** `uses_opened_test_data` and `price_free` are facts about the data, so if the task does not say, ask. Do not assume `false`. Likewise `kept`: if the task names nothing that stays fixed (no strategy, portfolio or settings), ask what the number is measured on.

**What `target_error` means.** It is the simulation error wanted on the plan's `estimand`, in that number's units. It is always required. `pilot_then_fixed` handles only an average. For anything else, set the count first and pass it to `run_repetitions`, keeping pilot and final runs in separate namespaces:

- **Rate:** `runs_for_rate(p, target_error)`, with `p` the expected rate or the worst case of 0.5.
- **p-value:** `runs_for_rate(p, target_error)`, then round up so that `alpha * (m + 1)` is a whole number, as rule M2 requires (for example 999 at 5%). This needs no override. The plan has no `alpha` field: the significance level is a judgement from the human or spec, and it goes in `estimand` (for example "the Monte Carlo p-value ..., judged at 5%"). If it is not stated, ask.
- **Quantile or range:** `target_error` is the widest acceptable half-width of the order-statistic interval on each quantile (`quantile_interval`), in the estimand's units. No formula turns it into a count: run the pilot, read the interval's half-width, and if it is wider than `target_error`, ask the human for a larger count. Never shrink the question to fit.

**When you stop for a missing value.** Still write the plan file, leaving each missing field out (never `null` as a stand-in, never a placeholder). Then `RunPlan.load` names every missing field under A1, and that failure is what you pass to `write_decisions_needed`.

**A stop rule in `run_count`.** `{"mode": "stop_rule", "stop_rule_id": "...", "gate_record": {...}}`. The record comes from `known_answers.stop_rules.evaluate_stop_rule`, and it must pass coverage on all known-answer families at full precision. Otherwise use `pilot_fixed`.

**Chunk method and range.** The checks hold no resampling function, because they enforce rules and do not generate data. The method goes in `randomised`, and which percentiles form the range goes in `estimand`. Both come from the human or the spec. Report whichever range the plan states.

**Which real data the realism check reads.** Pass only dates the human named, normally the plan's `learning_window`, and never sealed dates.

**Generator card fields**, all required: `name`, `measure` (`real_world` or `risk_neutral`), `time_step`, `discretization`, `keeps`, `breaks`, `known_bias` (`"none known"` is allowed), `learning_window` (or `null`). A new generator needs only a card.

`source: mc_standard/plan.py:115` (`class RunPlan`), `source: mc_standard/generator_card.py:16` (`class GeneratorCard`)

---

## 4. Worked plans

All values below are made up to show the form. A real run gets its judgement values from the human or the spec.

**Tool check.** "Does this test give 5% false alarms on made-up slow data?"

```json plan
{
 "check_type": "tool_check",
 "plain_question": "Does this test give about 5% false alarms on made-up slow data with no edge?",
 "randomised": "the made-up signal and answer, drawn fresh for each repetition",
 "kept": "the test's settings",
 "estimand": "the false-alarm rate of the test at 5%",
 "run_count": {"mode": "pilot_fixed", "pilot_size": 100, "target_error": 0.005},
 "max_failed_share": 0.01,
 "master_seed": 20261109,
 "generator_card": {"name": "made_up_ar1", "measure": "real_world", "time_step": "1 row", "discretization": "exact", "keeps": "slow drift in both series", "breaks": "any link between them", "known_bias": "none known", "learning_window": null},
 "learning_window": null,
 "sealed_dates": [],
 "uses_blocks": false,
 "chunk_length": null,
 "comparison_lengths": null,
 "realism_limits": null,
 "stretch_length": null,
 "uses_opened_test_data": false,
 "price_free": true,
 "actor": "agent_assisted"
}
```

**Luck test.** "Could a made-up no-edge world with volatility clusters produce this score?" A generator is used, so realism limits are required.

```json plan
{
 "check_type": "luck_test",
 "plain_question": "Could a no-edge world with volatility clusters produce a score this high on made-up data?",
 "randomised": "the price path, redrawn from the fitted model; the strategy is rerun with its rules frozen",
 "kept": "the strategy's rules and settings",
 "estimand": "the Monte Carlo p-value of the observed score under this null",
 "run_count": {"mode": "pilot_fixed", "pilot_size": 200, "target_error": 0.002},
 "max_failed_share": 0.01,
 "master_seed": 20261110,
 "generator_card": {"name": "made_up_clustered_null", "measure": "real_world", "time_step": "1 day", "discretization": "exact", "keeps": "average return, spread and volatility clusters", "breaks": "any predictability of returns", "known_bias": "none known", "learning_window": ["2015-01-01", "2019-12-31"]},
 "learning_window": ["2015-01-01", "2019-12-31"],
 "sealed_dates": [["2024-01-01", "2024-12-31"]],
 "uses_blocks": false,
 "chunk_length": null,
 "comparison_lengths": null,
 "realism_limits": {"abs_return_autocorr_lag1": [0.05, 0.35]},
 "stretch_length": 250,
 "uses_opened_test_data": false,
 "price_free": false,
 "actor": "agent_assisted"
}
```

A deliberately simple null, such as a plain random walk, has no volatility clusters, so it will fail limits drawn from real data (rule I1). That is honest. Do not loosen the limits to fit. It needs a human-approved override for I1, which should be requested before the run, and the result is labelled. Before the run, ask the human two things: do they still want limits the null is known to miss, and do they approve an I1 override. Under any actor: tell the human, or, if they are away, write `DECISIONS_NEEDED.md` by hand (no `CheckFailure` exists yet, so `write_decisions_needed` does not apply) with a heading `# Decisions needed: <plan name>`, then the rule (I1), the generator, the limits it will miss, and the options: approve the override, change the limits, change the generator, or leave the run stopped. Pick none. The human answers with `{"rule_id": "I1", "reason": "...", "approved_by": "<their name>"}`. In an assisted run you then pass `Override(**that)` to `RunGuard`; unattended, it must already be in the frozen spec (section 7). Never write the approval yourself.

**Stability check.** "How much does this made-up score move under resampling?"

```json plan
{
 "check_type": "stability_check",
 "plain_question": "How much would this made-up score move if the sample had come out differently?",
 "randomised": "chunks of dates, by stationary bootstrap with the stated mean length",
 "kept": "the scores and answers within each date",
 "estimand": "the 5th to 95th percentile range of the average score",
 "run_count": {"mode": "pilot_fixed", "pilot_size": 200, "target_error": 0.001},
 "max_failed_share": 0.0,
 "master_seed": 20261111,
 "generator_card": null,
 "learning_window": null,
 "sealed_dates": [["2024-01-01", "2024-12-31"]],
 "uses_blocks": true,
 "chunk_length": 12,
 "comparison_lengths": [6, 24],
 "realism_limits": null,
 "stretch_length": null,
 "uses_opened_test_data": true,
 "price_free": true,
 "actor": "agent_assisted"
}
```

**What-if risk.** "If the market behaved like this made-up model, how deep could drawdowns get?"

```json plan
{
 "check_type": "what_if_risk",
 "plain_question": "If the market behaved like this made-up fat-tailed model, how deep would the 1-year drawdown get?",
 "randomised": "the price path, redrawn from the stated model",
 "kept": "the portfolio's rules and settings",
 "estimand": "the 95th percentile of the 1-year maximum drawdown",
 "run_count": {"mode": "pilot_fixed", "pilot_size": 500, "target_error": 0.002},
 "max_failed_share": 0.01,
 "master_seed": 20261112,
 "generator_card": {"name": "made_up_fat_tail_model", "measure": "real_world", "time_step": "1 day", "discretization": "exact on the daily grid", "keeps": "fat tails and volatility clusters", "breaks": "links between assets", "known_bias": "drawdown read from daily closes understates the intraday worst", "learning_window": ["2015-01-01", "2019-12-31"]},
 "learning_window": ["2015-01-01", "2019-12-31"],
 "sealed_dates": [["2024-01-01", "2024-12-31"]],
 "uses_blocks": false,
 "chunk_length": null,
 "comparison_lengths": null,
 "realism_limits": {"abs_return_autocorr_lag1": [0.05, 0.35], "gain_loss_asymmetry_0.05": [0.9, 1.5]},
 "stretch_length": 250,
 "uses_opened_test_data": false,
 "price_free": false,
 "actor": "agent_assisted"
}
```

Check any plan before running it: `RunPlan.load(path)` raises with the exact field and rule if something is wrong.

---

## 5. A complete run

```python example
from pathlib import Path
import sys
import mc_standard as mc

OUT = Path(sys.argv[1])  # The only folder this run writes to.

def repetition(rng, k):
    """One repetition: every random number comes from rng. Never seed inside."""
    return float(rng.standard_normal(250).mean())

if __name__ == "__main__":
    plan = mc.RunPlan(
        check_type="tool_check", plain_question="Does the average find a known zero?",
        randomised="made-up data", kept="its length", estimand="the average of made-up values",
        run_count={"mode": "pilot_fixed", "pilot_size": 50, "target_error": 0.005},
        max_failed_share=0.01, master_seed=20261113, generator_card=None, learning_window=None,
        sealed_dates=[], uses_blocks=False, chunk_length=None, comparison_lengths=None,
        realism_limits=None, stretch_length=None, uses_opened_test_data=False, price_free=False,
        actor="agent_assisted")
    guard = mc.RunGuard(plan, [], out_dir=OUT)
    with guard:  # Any stop inside, from any check, is written down before it propagates.
        mc.check_routine_keeps_stream(lambda rng: repetition(rng, 0))
        result = mc.pilot_then_fixed(repetition, master_seed=plan.master_seed,
                                     pilot_size=plan.run_count["pilot_size"],
                                     target_error=plan.run_count["target_error"], confidence=0.95, workers=1,
                                     max_failed_share=plan.max_failed_share, guard=guard)
        report = mc.Report(plan, guard, title="Average of made-up values")
        report.record_run(result.pilot)
        report.record_run(result.final)
        report.add_number("average", result.estimate)
        path = report.save(OUT)
    print(mc.check_results(path).passed)
```

Then, for a gate: `python -m mc_standard.check_results <folder>/result.json`. It prints `PASS` or `FAIL` with rule IDs, and exits 0 on pass, 1 on fail, 2 on bad usage.

**For a Stability check:** call `add_range` first, then `add_clearing_rate` if a clearing rate is wanted, and call `add_chunk_comparison` with results at the chosen, half and double lengths from `chunk_comparison`. **With a generator:** call `check_realism` with the plan's limits, then `add_realism`. **With `workers` above 1:** `repetition` must be a top-level function in an importable module, and results are identical at any worker count.

---

## 6. Every rule ID

Every failure is a `CheckFailure` carrying `rule_id`, `message`, `found`, `expected` and `next_steps`. Read `next_steps`: they say what is allowed. The full reason and a worked number are under the same ID in `STANDARD.md`.

<!-- RULE TABLE: generated from failures.RULES by tests/refresh_skill.py -->
| Rule | What the error means | Can a human override it? | What to do next |
|---|---|---|---|
| A1 | Run plan is missing, unknown or blank | No: fix it | Get the named field's value from the human or the supplied spec, then correct the plan; never invent it. |
| A5 | Known-answer claim has no passing gate record | No: fix it | Run the known-answer suite on this method and attach the gate record. Report the result with known_answer_passed false. |
| B3 | Generator's learning window disagrees with the plan's | No: fix it | Correct the plan or the card so both state the real learning window. |
| C1 | Result has no replay state | No: fix it | Rerun with the checks' repetition runner, which saves replay state. |
| C4 | A called routine resets the random numbers | No: fix it | Remove the internal seeding from the routine and use the generator passed in. |
| C5 | Master seed is not a stated integer | No: fix it | State a non-negative integer master seed in the plan; never use the clock. |
| E1 | A reported number has no simulation error | No: fix it | Report it through a function in errors.py, which supplies the error. |
| E3 | Run count cannot be derived | No: fix it | Get a positive pilot size and target error, or a certified stop rule, from the human or the supplied spec; never invent them. |
| E4 | A rate claims zero error | No: fix it | Use rate_interval, which gives an exact interval. |
| E5 | A quantile has no order-statistic interval | No: fix it | Use quantile_interval. |
| E7 | A Monte Carlo p-value is zero or its counts are impossible | No: fix it | Use mc_pvalue, which gives (b+1)/(m+1). |
| E8 | Failed repetitions are above the plan's maximum share | Yes | Investigate the listed failures first, using their replay state. A human may approve an Override with a reason; it is saved and shown. |
| F3 | A ratio's denominator was near zero | No: fix it | This repetition counts as failed with this reason; see E8 if too many fail. |
| G5 | Chunk length is impossible for this data | No: fix it | State a chunk length of at least 1 and shorter than the data. |
| G7 | A block-based plan lacks chunk or comparison lengths | No: fix it | Get the chunk length and comparison lengths from the human or the supplied spec; suggest_block_length can inform them, but never invent them. |
| I1 | Generated data falls outside the stated realism limits | Yes | Change or refit the generator, without using sealed dates. If this is a deliberately simple null: A human may approve an Override with a reason; it is saved and shown. |
| I3 | Realism would rest on kurtosis or squared-return autocorrelation alone | Yes | Add limits on a primary statistic, such as autocorrelation of absolute returns. A human may approve an Override with a reason; it is saved and shown. |
| J4 | Antithetic values were analysed as independent | No: fix it | Use antithetic_mean, which analyses pair averages. |
| K1 | A saved result is missing a required field | No: fix it | Save results through Report, which writes every field. |
| L6 | A conditional reading or the generator's name is missing | No: fix it | Name the generator card in the plan and save through Report. |
| M2 | alpha(B+1) is not an integer, so the test is not exact | Yes | Choose m so alpha(m+1) is a whole number, such as 999 at 5%. A human may approve an Override with a reason; it is saved and shown. |
| N2 | Pilot runs were offered to a final estimate | No: fix it | Use only the final run's values; pilot_then_fixed keeps them apart. |
| N8 | A stop rule has no passing gate record on all four families | No: fix it | Use pilot and fixed count instead. Evaluate the stop rule with the known-answer suite and attach the record. |
| O6 | Moment-matched values were not in independent batches | No: fix it | Rerun with independent batches, each matched separately, and use moment_matched_mean. |
| O10 | Generator's probability measure is wrong for this check | Never | Use a real_world generator; this cannot be overridden. |
| Q1 | Check name is invalid or says only Monte Carlo | No: fix it | Use tool_check, luck_test, stability_check or what_if_risk. |
| Q2 | Stability check lacks the range first or the fixed wording | No: fix it | Add the range before any clearing rate; save through Report. |
| Q3 | Price-free result lacks the fixed line | No: fix it | Declare price_free in the plan and save through Report. |
| Q4 | Override is incomplete, unlisted or not allowed | No: fix it | Supply a rule ID, reason and human approver, and list it in results. |
| Q5 | Override not allowed for this actor | No: fix it | Stop and write DECISIONS_NEEDED.md; only a human can supply an override. |
| Q6 | Sealed dates were touched | Never | Move the learning window off the sealed dates; this cannot be overridden. |
| Q7 | A judgement value is missing | No: fix it | Ask the human or the supplied spec for the missing value; do not invent it. |
| Q8 | Saved result was changed, truncated or made by other code | No: fix it | Rerun from the plan with the current code; do not edit saved results. |
| Q9 | Opened-test-data flag is missing or its label absent | No: fix it | Declare uses_opened_test_data and save through Report. |
<!-- END RULE TABLE -->

---

## 7. Unattended runs and overrides

**Overrides.** `Override(rule_id, reason, approved_by)` lets a run continue past a broken rule. Only E8, I1, I3 and M2 can be overridden. Q6 (sealed dates) and O10 (risk-neutral misuse) never can. All other rules must be fixed in the plan or input. A used override is saved in `result.json` and printed in `report.txt`.

**Running unattended** (`actor` is `agent_unattended`):

- Load the plan and any overrides from the human's frozen spec, a JSON file of the form `{"plan": {...}, "overrides": [{"rule_id": "...", "reason": "...", "approved_by": "..."}]}`: `plan, overrides = load_frozen_spec(path)`.
- Create the guard with an output folder: `RunGuard(plan, overrides, out_dir=folder)`.
- An override made during the run is refused. This is a guard against mistakes, not tamper-proofing, so never try to route around it. Every override is listed in the results for the human and for a gate.
- Do all the run's work inside `with guard:`. Then every stop is written down, whether a rule breaks inside any check, the run is interrupted, or it crashes: the guard writes `stopped_run.json`, and under `agent_unattended` also `DECISIONS_NEEDED.md`, into the folder, and the error still propagates.
- When a rule breaks, or a judgement value is missing: stop, under any actor. For a failure raised before a guard exists (such as a missing plan field when building `RunPlan`), call `write_decisions_needed(failure, folder)`. It proposes numbered options with a recommendation. It never picks one, and neither do you.
- Give each plan its own output folder. `stopped_run.json` and `DECISIONS_NEEDED.md` have fixed names, so two plans sharing one folder would overwrite each other's.
- Output is short plain lines. Nothing prompts, uses the network or writes outside the folder you give it.

`source: mc_standard/plan.py:300` (`def load_frozen_spec`), `source: mc_standard/plan.py:329` (`class RunGuard`), `source: mc_standard/decisions.py:32` (`def write_decisions_needed`)

---

## 8. Function reference

**Error for every number.** Pass these to `Report.add_number`. A plain float is refused.

| Number | Function | Notes | Source |
|---|---|---|---|
| Average | `mean_error(values, sampling="plain", confidence=c)` | Refuses antithetic and moment-matched | `source: mc_standard/errors.py:109` (`def mean_error`) |
| Antithetic average | `antithetic_mean(first, second, confidence=c)` | n counts pairs | `source: mc_standard/errors.py:133` (`def antithetic_mean`) |
| Moment-matched average | `moment_matched_mean(batch_means, confidence=c)` | Needs at least 2 independent batches | `source: mc_standard/errors.py:142` (`def moment_matched_mean`) |
| Rate | `rate_interval(events, n, confidence=c)` | Exact interval; 0 or n events are "too few runs" | `source: mc_standard/errors.py:166` (`def rate_interval`) |
| Quantile | `quantile_interval(values, p, confidence=c)` | Owen Algorithm 2.1 | `source: mc_standard/errors.py:197` (`def quantile_interval`) |
| p-value | `mc_pvalue(b, m)`; decision: `mc_test_decision(b, m, alpha=a)` | `(b+1)/(m+1)`, never zero | `source: mc_standard/errors.py:216` (`def mc_pvalue`) |
| Bias, empirical SE | `bias_error(...)`, `empirical_se_error(...)` | Morris Table 6 | `source: mc_standard/errors.py:236` (`def bias_error`) |
| Run count | `runs_for_rate(p, se)`, `runs_for_mean(sd, se)` | 1,900 and 10,000 at 0.5 points | `source: mc_standard/errors.py:263` (`def runs_for_rate`) |

**Running.**

| Task | Function | Source |
|---|---|---|
| Pilot, then fixed count, with separate streams | `pilot_then_fixed(...)` | `source: mc_standard/rng.py:200` (`def pilot_then_fixed`) |
| Run repetitions | `run_repetitions(...)` | `source: mc_standard/rng.py:98` (`def run_repetitions`) |
| Replay one repetition | `replay(fn, master_seed=, namespace=, k=)` | `source: mc_standard/rng.py:151` (`def replay`) |
| Check a routine does not reseed | `check_routine_keeps_stream(routine)` | `source: mc_standard/rng.py:156` (`def check_routine_keeps_stream`) |
| Fail a repetition on a near-zero denominator | `guarded_ratio(a, b, min_abs_denominator=...)` | `source: mc_standard/failures.py:129` (`def guarded_ratio`) |

**Chunks and realism.**

| Task | Function | Source |
|---|---|---|
| Suggest a length | `suggest_block_length(series)` | `source: mc_standard/blocks.py:43` (`def suggest_block_length`) |
| Half and double | `chunk_comparison(length, n)` | `source: mc_standard/blocks.py:87` (`def chunk_comparison`) |
| Realism against stated limits | `check_realism(real, generated, statistics, limits, stretch_length, guard)` | `source: mc_standard/realism.py:164` (`def check_realism`) |
| Primary statistics | `abs_return_autocorr(lag)`, `tail_index(block_length, confidence)`, `gain_loss_asymmetry(tail_share)`, `at_time_scale(stat, scale)` | `source: mc_standard/realism.py:40` (`def abs_return_autocorr`) |
| Shown only; cannot decide | `kurtosis_stat()`, `squared_return_autocorr(lag)` | `source: mc_standard/realism.py:50` (`def kurtosis_stat`) |

A limit's key is the statistic's name: `abs_return_autocorr_lag1`, `gain_loss_asymmetry_0.05`, `tail_index_block20`. `at_time_scale` adds `_scale5`. Any function of a 1-D series can be a statistic, through `RealismStat(name, function, secondary)`. Cont's facts are for asset returns, so other data types need their own statistics.

**Results and gates.**

| Task | Function | Source |
|---|---|---|
| Build and save a result | `Report(plan, guard, title=...)` | `source: mc_standard/results.py:63` (`class Report`) |
| Validate a saved result | `check_results(path)` or the CLI | `source: mc_standard/check_results.py:169` (`def check_results`) |
| Score a counted rate | `gate_rate(events, n, measure=, nominal=)`: pass, fail or too_cautious | `source: mc_standard/gate.py:49` (`def gate_rate`) |
| Make a gate record | `certify(method, measure, by_family, seed=)` | `source: mc_standard/gate.py:70` (`def certify`) |

**Known-answer suite.** To test a new method on made-up data with a known answer, use `mc_standard.known_answers.battery`: `battery_null(method, name, kind, master_seed=, workers=)` for a null test, where `method(data, rng)` returns a p-value, or `battery_interval(...)` for an interval, where it returns `(estimate, lower, upper)`. Only a passing record allows `known_answer_passed`, and a stop rule's record must pass on all four families. Results: pass, fail or too cautious. A result of too cautious passes, but read its power too.
