# Monte Carlo standard, checks and audit - SPEC

Written 2026-11-09 from the `/spec` interview. Status: awaiting the user's review. This folder is the project root for this build:
`/verify` should run with `backtest_engine2/mc_standard` as the working directory so it finds this file.

Read `BUILD_BRIEF.md` (this folder) first. It holds the extracted methodology, sources and known gaps. Section letters below, such as
"E4", refer to its rules. Sections of the brief marked INFERENCE are reasoning, not sourced fact.

## 1. Goal

The user doubts the quality of the current Monte Carlo code. This build sets the bar and measures the old code against it, as the
groundwork for a later rebuild. It delivers four things:

1. **`STANDARD.md`:** written rules for how Monte Carlo is done in this project, derived from established sources.
2. **The `mc_standard` Python package:** small shared checks that enforce the rules, with no strategy-specific logic.
3. **A known-answer test suite:** made-up data where the truth is known, used to measure whether a Monte Carlo tool tells the truth.
4. **`AUDIT.md`:** how the two old builds connect to the engine, how they score against the rules, and what is worth reusing.

The rebuild has its own later spec, written after the user has read the audit.

## 2. Non-goals

- Rebuilding the Monte Carlo. No new generators or engines beyond what the tests below need.
- Editing old code. Nothing in `backtest/`, `signal_eval/`, `examples/` or `backtest-routine/` changes. The checks are not wired into old
  runs, so old routines keep working unchanged.
- Choosing what to rebuild, keep or kill. The audit reports evidence and reuse candidates; the user decides.
- Treating simulated results as a forecast or as evidence of an edge (L6).
- An option-pricing library, importance sampling, quasi-Monte Carlo or GANs. Section P of the brief stays reference. The single pricing
  example in section 5.6 is the only exception.
- Using real market data in tests, or reading any sealed date.
- Any logic, default or threshold tied to a named strategy. Named strategies may appear only as examples in prose.
- Commits, branches or pushes. The user reviews and commits. Other uncommitted work in this repo is left alone.

## 3. Files and interfaces

New, all under `backtest_engine2/mc_standard/`:

| Path | Purpose |
|---|---|
| `STANDARD.md` | The rules |
| `__init__.py`, `plan.py`, `errors.py`, `rng.py`, `generator_card.py`, `blocks.py`, `realism.py`, `gate.py`, `results.py` | Checks; exact module split may change if `/verify` criteria still hold |
| `known_answers/` | Data makers and the test battery |
| `examples/black_scholes.py` | The pricing example |
| `audit/` | Audit harness and adapters to the old code, plus raw results |
| `AUDIT.md` | Audit report |
| `tests/` | Tests. Run from `backtest_engine2`: `python -m pytest mc_standard/tests -q` |
| `SKILL.md` | How an agent or an agent-assisted human uses the checks, in the format of `skills/*.md` |
| `RUNBOOK_NOTES.md` | Draft instructions for routine and headless use, to be merged into the routine at the rebuild |
| `BUILD_LOG.md` | Steps, results, assumptions and anything for the user |

The `mc_standard` package imports only the standard library, numpy and scipy, so either old or future build can import it. Only `audit/` may
import old code, and only to read and run it. `signal_eval` imports `backtest.*`; confirm how that resolves before writing `audit/`.

Audited, read-only:

- `backtest/simulation/`: `MonteCarloEngine`, the eight generators, adapters, `validator`, `probes`, `fingerprint`, `auto_select`, `adaptive`, `batch`, `cache`.
- `backtest_engine2/signal_eval/simulation/`: `makers`, `validator`, `selftests`, `power`, `harness`.
- `C:\Users\User\backtest-routine\lib\score.py` (`score_montecarlo`) and `examples/_build.py`, as callers.
- Agent and routine docs and flow: `backtest_engine2/PROTOCOL.md`, `skills/00-overview.md`, `skills/10-simulation.md`, other skills mentioning simulation; and in `backtest-routine`, `ROUTINE_PROMPT.md`, `RUNBOOK.md`, `specs/README.md`, `prep.py`, `gate.py`, `tools/`.

Sources: `BUILD_BRIEF.md` lists URLs. Glasserman is at `C:\Users\User\Downloads\Monte_Carlo_Methods_In_Financial_Enginee.pdf`. The earlier
scratchpad copies may not exist in a new session; re-fetch or re-extract outside the repo. Do not copy source PDFs into the repo.

## 4. Key decisions

Made by the user on 2026-11-09 unless marked "author's default", which the user should check on review.

| Decision | Choice | Why |
|---|---|---|
| Purpose of simulated-market runs | Luck test and what-if risk, each labelled with its question and generator | Matches the sources (L1-L6) |
| Old code | Rebuild later from scratch; the audit must show how the old code fits the engine so the rebuild fits too | User's call: the engine has other parts it must stay compatible with |
| Spec scope | Standard, checks, tests and audit now; fixes in a new spec | Fixes can't be planned before the findings exist |
| Enforcement | Written rules plus shared checks | Written rules alone drift |
| Rule broken | Stop, unless an override with a reason is saved in the results | Matches how the engine refuses missing arguments |
| Audit output | Connection map, scorecard and reuse list | Fits the engine, avoids old mistakes, keeps good parts |
| Audit depth | Read and run known-answer tests | Code reading can miss numeric faults |
| Run count | Pilot then fixed by default; a stop rule is allowed only after passing its accuracy test | Monitoring alone can stop early (N1-N4) |
| Stability output | Range first; clearing rate shown with fixed wording | A clearing rate reads like a probability the edge is real (D3) |
| Chunk length | User states it; no default; tool also suggests a length and shows half and double | Best length depends on the data (G5-G7) |
| Report names | Tool check, Luck test, Stability check, What-if risk | "Monte Carlo" alone has caused confusion |
| Known-answer pass mark | Fail if false alarms are clearly above nominal; clearly below passes as "too cautious" with power reported | Conservative tests can be valid (M5) |
| "Clearly" means | Exact two-sided 99% binomial interval excludes the nominal rate (author's default) | A battery runs many tests, so 95% would give more false fails |
| Failed runs | Save with reason and replay state; plan states the maximum share with no default; stop above it | Failures are unlikely to be random (E8) |
| Data limits | Sealed data is off limits. Already-opened test data may be used, recorded and labelled in results | User's call. Sealed remains non-overridable |
| Unrealistic generator | Stop unless an override with a reason is saved; result is labelled | Same rule as other breaks |
| Realism limits | User states them in the plan with no default; tool shows how much the real data varies across its own stretches | Sources give no universal limit |
| Pricing | Interfaces leave room, plus one worked example | Engine and strategies keep growing |
| Old runs | New checks are not switched on until the rebuild | Avoids breaking routines |
| Standard's style | Each rule has a plain reason, a worked number and a source | The user is still solidifying their study and must be able to judge the rules |
| Audit precision | Always full precision | User's call. Targets in section 5.5 |
| Heavy runs | Over 8 projected hours, auto-send to a private Kaggle notebook, otherwise run locally | User's call, only when needed. Made-up data only |
| Rebuild direction | Two builds with shared checks | Checks must not assume one shared engine |
| Build mode | Unattended, authorised by the user on 2026-11-09 for this build only | Stop only on section 8's conditions |
| Who it is for | Agents, humans assisted by agents, and headless routine runs, as well as direct human use | User's requirement: the engine is built for hand-off, and its docs state how things work |
| Who can override | Agents can't approve overrides. An agent stops and writes `DECISIONS_NEEDED.md`; only a human-supplied approval lets the run continue (author's default) | Otherwise an unattended agent could type its own reason past any rule |
| Missing judgement calls | An agent never invents plan values such as realism limits or the maximum failed share. They come from the supplied spec, or the run stops (author's default) | Matches the routine's rule S and the engine's no-defaults rule |

## 5. What to build

### 5.1 `STANDARD.md`

Cover every rule in brief sections A-O, and record section P as reference. Each rule has an ID, the rule, a plain reason, a worked number and
its source. Inferences stay labelled and are not presented as sourced fact. Write for a reader still learning Monte Carlo: explain terms with
numbers first and jargon after. Any new outside claim needs a source that was actually read. Include the "Not checked" list.

### 5.2 Run plan and results

**`RunPlan`** is required before a run. It has no default values, so a missing field raises at construction. Fields:

- **Check type:** one of `tool_check`, `luck_test`, `stability_check`, `what_if_risk`.
- **Plain question**, what is randomised and what is kept, and the exact number estimated.
- **Run count:** pilot size and target simulation error, or a tested stop rule's ID.
- **Maximum failed share.**
- **Master seed.**
- **Generator card**, where one is used.
- **Learning window** and declared sealed dates.
- **Chunk length and comparison lengths** (`stability_check` and block-based luck tests only).
- **Realism limits and stretch length**, where a generator is used.
- **Whether already-opened test data is used.**

**Results:**

- A reported number must carry its simulation error, or the report raises.
- Every result states its check name, plan and generator.
- A result never uses "Monte Carlo" as its label.
- `what_if_risk` and `luck_test` results state the conditional reading (L6) and name the generator.
- `stability_check` shows the range first. Any clearing rate carries this fixed wording: "Share of reshuffles clearing the bar. This is not the
  probability the edge is real; reshuffles centre on the observed score."
- Results from price-free data carry the project's fixed line: "no prices, no costs, no capacity: not evidence a strategy makes money".

**Overrides:** `Override(rule_id, reason, approved_by)` lets a run continue past a broken rule. An empty reason or approver raises. Overrides are saved in results and shown
on the report. These cannot be overridden: touching sealed dates, and using a risk-neutral generator in `what_if_risk` or `luck_test`.

Each run declares `actor` as `human`, `agent_assisted` or `agent_unattended`, with no default. Under `agent_unattended`, an `Override` is accepted only if it was loaded from the frozen spec the human supplied, not created during the run. This is a guard against mistakes, not tamper-proofing, so every override must also be listed for the human in the report and in machine-readable results, ready for a gate to check.

### 5.3 Error calculations

Implement, with tests against the worked numbers in the sources:

- Average: `sd/sqrt(n)`.
- Rate: exact binomial interval. Zero events out of n gives an upper limit near `3/n` at 95%.
- Quantile: order-statistic interval (Owen Algorithm 2.1).
- Monte Carlo p-value: `(b+1)/(m+1)`, never zero.
- Antithetic pairs: analysed as pair averages (J4, O5).
- Moment-matched runs: independent batches, each matched separately (O6). Unbatched moment-matched runs are refused by the error functions.
- Run count from a target error, including `1,900` and `10,000` from E3.

Pilot-and-fixed: the pilot sets the count, and pilot runs are excluded from the final estimate, which uses separate streams (N2).

### 5.4 Random numbers, generator card, blocks, realism

**Random numbers:** one master seed; independent streams from a generator family designed for it. Read numpy's documentation on this first and cite
it in `STANDARD.md`. Save what is needed to replay any repetition. Results must not depend on worker count.

**`GeneratorCard`:** name, probability measure (`real_world` or `risk_neutral`), time step, discretization, what it keeps, what it breaks, known bias and
learning window. A new generator needs only a card to be accepted by these checks.

**Blocks:** Politis-White suggested length using the corrected constant `D_SB = 2 g^2(0)` (G6). Comparison at half and double is reported.

**Realism:** takes user-supplied statistics and limits, and works for any data type. Price-return statistics supplied with the package: autocorrelation of absolute
returns, tail index with interval, gain/loss asymmetry and comparison at the strategy's time scale. Kurtosis and squared-return autocorrelation may be shown as
secondary, but cannot alone decide a pass (I3, I4, O11). Report min, median and max of each statistic across non-overlapping stretches of the real data. A
deliberately simple null that fails realism needs an override stating that; the result is labelled.

### 5.5 Known-answer suite and gate

**Data families.** Each has a no-edge version and a planted-edge version of known size, for both price paths and stock-by-date score panels where applicable:

1. Tidy random data.
2. Fat tails and volatility clusters.
3. Slow signals with zero true edge.
4. Few assets, and many assets linked by shocks on the same date.

**Controls:** the suite must show it can catch a broken tool. A simple correct method on tidy data must pass. Plain date shuffling on autocorrelated data, a known flawed
method (M3), must fail. If either control misbehaves, the suite is wrong and audit results can't be trusted.

**Gate:** `gate.py` returns pass, fail or too cautious under the mark in section 4. Reported measures are false-alarm rate, coverage, bias and power, each with simulation error. A luck
test or generator is `known_answer_passed` only if it has a recorded gate result. Stop rules must pass coverage on all four families.

**Precision targets:**

- False alarms and coverage: simulation SE at most 0.5 percentage points at the nominal rate, about 1,900 repetitions at 5% (author's default).
- Power: SE at most 1 percentage point in the worst case, 2,500 repetitions (author's default).

### 5.6 Pricing example

`examples/black_scholes.py` prices a European call with `S0=K=50, r=5%, sigma=0.30, T=1`, using exact risk-neutral paths, the `risk_neutral` card and the error functions, and compares it with the closed-form
Black-Scholes value. It proves that a pricing estimator plugs in without changing scoring or reporting. It is not a pricing library.

### 5.7 Audit

Old code stays untouched. Audit harness and adapters live in `audit/`. Tests use only made-up data.

`AUDIT.md` contains:

1. **Connection map:** each public class or function; who calls it (with file and line); what it needs and returns; what a replacement must do to fit the engine; existing tests and how they currently run. Include the engine parts that Monte Carlo depends on, such as strategy, costs, risk and panels, and how `backtest-routine` reaches each build, including its snapshot mechanism. Also map the agent side: which skills, runbooks, prompts and gates describe or depend on the old code, and what they would need at the rebuild.
2. **Scorecard:** per component, the 18 audit questions in the brief and every relevant rule, marked pass, fail, not applicable or inconclusive, with file and line or test numbers as evidence. Add hand-off questions: do the docs match the code, including `source:` references? Can an agent tell which check to use? Are failures clear enough to act on? Can an agent run past a guard by accident?
3. **Known-answer results:** per generator, null and self-test, gate outcome by data family, with simulation error, seed and code hash.
4. **Reuse list:** candidates only, each with its evidence.
5. **Questions for the user:** including that `MONTE_CARLO_NOTES.md` calls the stock-relabel null "approved" while `BUILD_LOG.md` says "candidate" and `MODULE_WALK.md` doesn't mention it.

Results that surprise or disagree with an earlier claim are investigated and written up. Never tune tests, tolerances or definitions so that old code passes or fails.

**Heavy runs:** before each test, run a short timed trial and project the total time.

- Up to 8 hours: run locally to full precision.
- Over 8 hours: split into resumable chunks and run in a private Kaggle notebook using the existing `kaggle` CLI.
  - Upload only the code needed and made-up data generated from a seed.
  - Before upload, check that the notebook is private and the bundle has no credentials, real data, paths to `D:\trading_data`, or run folders. If this can't be confirmed, don't upload.
  - Check Kaggle's current time limits and quota in its documentation first.
  - Record notebook ID, seed, code hash and package versions. Spot-check by replaying one chunk locally if time allows.

### 5.8 Agent and routine hand-off

Read the docs in section 3 and follow their conventions, but leave `skills/10-simulation.md` until Stage 3 is complete (section 8). Observed so far: skills open with when to load them and what they contain, and cite code as `source: path:line`. The routine runs headless with an allowlisted shell, requires plain-language cell headings, stops under rule S by writing `DECISIONS_NEEDED.md` with numbered options and a recommendation, passes `gate.py` before finishing, and reads engine code from a `_code/` snapshot.

**`SKILL.md`** must be usable by an agent with no memory of this build:

- When to load it, and what to read first.
- Which of the four checks answers which question, with a decision table.
- A complete worked run plan per check type, using made-up data only.
- What each plan field means in plain words, and who must supply it: the human or the spec, never invented by an agent.
- Every rule ID, what its error means and what to do next.
- What an agent must never do: approve overrides, invent values, read sealed dates, or read simulated results as evidence of an edge.
- Code references as `source: path:line`.

**Machine-readable contracts:**

- `RunPlan` loads from and saves to JSON, so it can sit in a routine spec. Unknown or missing fields raise.
- Every check failure raises one error type carrying `rule_id`, plain message, what was found, what was expected and allowed next steps.
- Results save as JSON with check name, plain question, conditional reading, plan, generator card, seed, code hash, numbers with errors, failures, overrides and data labels.
- `check_results(path)` validates a saved result, for use by a gate. It returns pass or fail with rule IDs and has a CLI: `python -m mc_standard.check_results <path>`.
- A function writes a `DECISIONS_NEEDED.md` from a check failure in the routine's format: what was found, the question, numbered options with a recommendation. It proposes options and never picks one.

**Snapshot and headless safety:**

- No machine-specific paths, no interactive prompts, no network use, and no writes outside the output folder given to it.
- Works when imported from a copied snapshot folder.
- Output is short, plain lines suitable for a watching human.

**`RUNBOOK_NOTES.md`** drafts what the routine, `prep.py`, `gate.py` and the allowlist would need at the rebuild. It changes none of them now.

## 6. Edge cases

- Run plan missing any field: raises at construction; nothing runs.
- Report tries to show a number without an error: raises.
- Zero failures or events: the interval is still non-zero (E4).
- Rates at 0 or 1, tiny run counts, or `L=0` or `R=n+1` in quantile intervals: reported as "too few runs", never a false precise value.
- Failed repetitions over the limit: stop, saved with reasons and replay state. Under the limit: count shown.
- Metrics blowing up from near-zero denominators, such as Sharpe with near-zero volatility: counted as failed with that reason (F3).
- Infinite or NaN results: failed, never dropped silently.
- Chunk length at least as long as the data: raises.
- Half or double chunk length not possible: reported as unavailable.
- Learning window touching a declared sealed date: raises; cannot be overridden.
- Already-opened test data: allowed; recorded and labelled.
- Real-data stretches too short or too few for wobble: reported as unavailable, and the user's limits still apply.
- Risk-neutral generator used in `what_if_risk` or `luck_test`: raises; cannot be overridden.
- Parallel and single-worker runs: identical numbers from the same seed.
- Old code needing a missing `D:` junction or data: logged. The test is marked inconclusive, without faking data for it. Report it as a dependency in the map.
- Old code crashing on a test family: recorded as a finding; it isn't patched.
- Kaggle chunk fails or times out: resume from saved state, up to two retries, then see section 8.
- Agent-unattended run hits a broken rule or a missing judgement value: stops with the structured error, and writes `DECISIONS_NEEDED.md` where an output folder is given. No guessing or retry with weaker settings.
- Run plan JSON with an unknown field, such as a misspelt name: raises, so a typo can't silently drop a guard.
- Saved results edited or truncated: `check_results` fails on a code-hash, field or count mismatch where it can detect one.
- Docs and code disagreeing: the audit reports it as a finding, because agents act on the docs. Applies to the old skills and `SKILL.md`.

## 7. Acceptance criteria

**A. Standard**

1. `STANDARD.md` has one entry per rule in brief sections A-O, each with a rule, plain reason, worked number and source. A test or script confirms no entry is missing a part.
2. Every inference is labelled, and section P is marked reference. The "Not checked" list is present.

**B. Checks**

3. `python -m pytest mc_standard/tests -q` passes from `backtest_engine2`.
4. Importing `mc_standard` doesn't import `backtest` or `signal_eval`. A test proves it. `audit/` is excluded.
5. Constructing `RunPlan` with any required field missing raises, tested field by field.
6. A report with a number lacking its error raises. A result labelled only "Monte Carlo" is refused.
7. A broken rule stops a run. With an `Override` and non-empty reason it continues, and the reason appears in saved results. An empty reason raises.
8. Sealed-date and risk-neutral misuse raise even with an `Override`.
9. Error functions reproduce: 1,900 and 10,000 runs (E3), the [0, about 3/n] interval (E4), the 0.0219, 0.0069 and 0.0022 SEs (M2), and Owen's `L=9873, R=9926` for his wind example (n=10,000, 99th percentile, 99%).
10. Monte Carlo p-values are never zero, tested with zero exceedances.
11. Replaying repetition k alone reproduces its saved values. One and four workers give identical results.
12. Antithetic error uses pair averages: a test on a known linear function and a known symmetric function matches theory. Unbatched moment-matched runs are refused.
13. Pilot runs are excluded from final estimates, and pilot and final streams differ, by test.
14. The block length suggestion matches Patton et al.'s Table 1 true values for AR(1) when given the true autocovariances, and its 1,000-series mean ratio is within 3 simulation SEs of their Table 2. A failure is written up, never tuned away.
15. `stability_check` results show the range first with the exact fixed wording. Price-free results carry the fixed line. Half and double lengths are shown.
16. A realism check needs user limits, shows min, median and max across stretches, and can't pass on kurtosis or squared-return autocorrelation alone.

**C. Known-answer suite**

17. All four families exist with no-edge and planted-edge versions. A test confirms the planted size is recovered by a simple correct estimator, and each family has the property it claims, such as heavy tails or slow signals.
18. Control results: the correct method passes, and date shuffling on autocorrelated data fails, at the stated precision.
19. The gate returns the right outcome on synthetic counts: clearly above, inside and clearly below nominal.
20. A stop rule that stops on a running SE with a small pilot can be evaluated by the gate on all families, and an uncertified stop rule is refused by `RunPlan`.

**D. Pricing example**

21. The price's 99% interval contains the closed-form value, and interval coverage over repeated runs passes the gate.
22. The example uses only a new generator card and the existing checks; no check module has pricing-specific code. Grep and a test confirm.

**E. Audit**

23. `AUDIT.md` covers every public name in `backtest/simulation/__init__.py` and every module in `signal_eval/simulation/`.
24. Every caller of the old code in this repo and `backtest-routine/lib/score.py` is in the connection map with file and line; a repeat search finds none missing.
25. The scorecard answers all 18 questions for both builds, with evidence for each answer.
26. Every old generator, null and self-test has known-answer results by family, at the stated precision, or is marked inconclusive with the reason. Reduced precision is never reported as full.
27. Old code and its data are unchanged. The repo already has uncommitted work, so `git diff` can't show this alone: hash every tracked and untracked file outside `mc_standard/`, plus `backtest-routine`'s code and docs, before Stage 1 and compare after the audit, excluding `__pycache__`. Any old-code run that would write to a shared file, such as `trial_store/registry.sqlite`, must run against a temporary copy.
28. No test read real or sealed data. The access check in `audit/` shows this.
29. Any Kaggle run has a saved record of private status, bundle contents, seed and code hash.

**F. Process**

30. `BUILD_LOG.md` has each stage's steps before work starts, results, test counts, assumptions and the commands to rerun.
31. `/verify` has been run in a fresh context and its checklist is recorded in `BUILD_LOG.md`.
32. No strategy-specific name appears in any `mc_standard` default, threshold or logic. Grep confirms it.
33. Nothing was committed.

**G. Agent and routine hand-off**

34. A fresh agent, spawned with only `SKILL.md` and made-up data and no other context, picks the right check and writes a valid run plan for all four check types. Its transcript or a summary is in `BUILD_LOG.md`, with any doc gaps fixed. `/verify` confirms it.
35. In that same trial, when the agent is given a task missing a realism limit, it stops and asks rather than inventing one.
36. Every rule ID in `STANDARD.md` that code enforces appears in `SKILL.md`, and every `source: path:line` in `SKILL.md` resolves. A script checks both.
37. `RunPlan` round-trips through JSON unchanged, and unknown or missing fields raise.
38. Every check failure carries `rule_id`, message, found, expected and next steps, tested for every enforced rule.
39. Under `agent_unattended`, an override created during the run is refused, and one from the frozen spec is accepted and listed.
40. `check_results` passes a valid saved result and fails one missing an error, an override listing or a required field, through both function and CLI with exit codes.
41. The `DECISIONS_NEEDED.md` writer produces the what-was-found, question and numbered-options format, with a recommendation and no decision made.
42. The checks work when imported from a copied snapshot folder in a separate process, with no network and no writes outside the given output folder, by test.
43. `RUNBOOK_NOTES.md` lists what would change in the routine, `prep.py`, `gate.py` and the allowlist, and none of them are edited.

## 8. Build order and unattended rules

Stages, top down. A stage is done only when its tests pass:

1. `STANDARD.md`.
2. Checks: sections 5.2-5.4 and the machine-readable contracts in 5.8.
3. Known-answer suite and gate: section 5.5.
4. Pricing example: section 5.6.
5. `SKILL.md`, `RUNBOOK_NOTES.md` and the fresh-agent trial: section 5.8.
6. Audit: section 5.7.
7. `/verify`.

Unattended for this build only, authorised by the user on 2026-11-09. Do not stop between stages. Write steps in `BUILD_LOG.md` before each stage. Do not read the old Monte Carlo methods before Stage 3 is complete, so the suite isn't shaped by the code; the connection facts already gathered are fine.

Stop, and write a failure report at the end of `BUILD_LOG.md`, only if:

- A stage's tests still fail after three genuine fix attempts, each changing code for a stated reason.
- A decision is missing and every reasonable reading would change a result or weaken a guard. For a naming or layout detail, take the conservative option and log it under ASSUMPTIONS.
- Continuing would mean editing old code, reading sealed or real data, or inventing a default.
- A control in acceptance 18 misbehaves after those attempts. Do not start or continue the audit.
- A Kaggle upload's privacy or contents can't be confirmed, or a Kaggle run still fails after two retries. Skip only that test, mark it inconclusive and continue if other tests can proceed.

Not stop conditions: old code failing a test (that's a finding), or a long local run under 8 hours.

## 9. Start prompt for the build session

> Set the working directory to `backtest_engine2\mc_standard`. Read `SPEC.md` and `BUILD_BRIEF.md`, then build stages 1 to 7 top down without stopping to ask, following section 8. Keep `BUILD_LOG.md` current. Never edit old code, and do not commit.
