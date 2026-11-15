# Monte Carlo standard - build log

Unattended build authorised by the user on 2026-11-09 (SPEC section 8). Each stage lists its steps before work starts, then results.
Run tests from `backtest_engine2`: `python -m pytest mc_standard/tests -q`.

## Stage 0 - baseline (before Stage 1)

Steps: hash every tracked and untracked file outside `mc_standard/`, plus `backtest-routine`'s code and docs, so acceptance 27 can compare after the audit.

```
python mc_standard/audit/hash_tree.py snapshot <repo_root> <routine_root> mc_standard/audit/baseline_hashes.json
python mc_standard/audit/hash_tree.py compare  <repo_root> <routine_root> mc_standard/audit/baseline_hashes.json
```

Hashes bytes only. Skips the `backtest_engine2/data` junction (it points at the data drive) and the routine's `runs/` folder (outputs).

## Stage 1 - STANDARD.md

Steps: write one entry per rule in brief sections A-O (94 rules), plus a Q section giving project decisions their own IDs; mark P as reference; include the Not-checked list; test completeness by script.

Result: done. `mc_standard/tests/test_standard.py` passes. Rerun: `python -m pytest mc_standard/tests/test_standard.py -q`.
Sources re-fetched for exact numbers, into the session scratchpad only: Patton (Tables 1-2), Politis-White (estimator, footnote 3), Owen Ch 2 (Algorithm 2.1, zero-event interval), Cont (tail estimation), numpy "Parallel Applications".

## Stage 2 - checks (SPEC 5.2-5.4, machine contracts in 5.8)

Steps: write `failures`, `generator_card`, `errors`, `plan`, `rng`, `blocks`, `realism`, `provenance`, `decisions`, `results`, `check_results`, `gate`; test against acceptance 3-16 and 37-42.

Result: done. 203 tests pass, including all of acceptance 9 and 14 (rerun with `python -m pytest mc_standard/tests -q`).

**Write-up: Patton Table 2 failed first, and what changed (fix attempt 1, acceptance 14).** Built from the papers' text alone, 3 of 6 rows missed by more than 3 SEs: phi=0.7, N=200; phi=0.7, N=800 (0.897 vs 0.927); and phi=-0.4, N=200 (2.71 vs 1.062, with a huge spread from a near-zero estimated g(0)). No tolerance was changed. The paper says its tables come from the authors' corrected code, so that code was fetched and read. It differs from the text in four ways: the lag group's offset; a cap on M at `ceil(sqrt N)+K_N`; a cap on the result at `ceil(min(3 sqrt N, N/3))`; and the fallback when no lag group qualifies. `blocks.py` now follows the code. Result, mean ratio against the table:

| phi, N | Mean (table) | SD (table) | z |
|---|---|---|---|
| 0.7, 200 | 0.864 (0.859) | 0.392 (0.342) | 0.38 |
| 0.7, 800 | 0.919 (0.927) | 0.240 (0.244) | -1.09 |
| 0.1, 200 | 0.910 (0.959) | 1.057 (0.943) | -1.46 |
| 0.1, 800 | 0.912 (0.881) | 0.381 (0.323) | 2.57 |
| -0.4, 200 | 1.094 (1.062) | 0.651 (0.644) | 1.58 |
| -0.4, 800 | 1.071 (1.081) | 0.385 (0.368) | -0.83 |

All are within 3 simulation SEs. The spreads run somewhat above the table in some rows, which is not part of the acceptance test.

## Stage 3 - known-answer suite and gate (SPEC 5.5)

Steps, written before work starts. Old Monte Carlo methods stay unread until this stage passes.

1. `known_answers/makers.py`: tidy, fat-tail, slow-signal, few-asset and linked-asset data, each no-edge and planted-edge, as price paths and score panels.
2. `known_answers/methods.py`: simple reference methods with known behaviour: date shuffle, time shift, date-level t-test, pooled t-test, interval methods, and a running-SE stop rule.
3. `known_answers/battery.py`: measures false alarms, power, coverage and bias with simulation error; gate records.
4. `known_answers/controls.py`: the positive and negative controls. If either misbehaves after three genuine fixes, the audit does not start.
5. Tests for acceptance 17-20.

Result: done. Controls at full precision (1,900 runs, seed 20261109), saved in `known_answers/results/controls.json`:

| Kind | Control | False alarms (SE) | Gate |
|---|---|---|---|
| price_path | correct method on tidy data | 5.0% (0.5%) | pass |
| price_path | date shuffling on autocorrelated data (flawed, M3) | 42.5% (1.1%) | fail |
| price_path | pooled test on date-linked assets (flawed, H3) | 35.4% (1.1%) | fail |
| panel | correct method on tidy data | 4.9% (0.5%) | pass |
| panel | date shuffling on autocorrelated data (flawed, M3) | 39.3% (1.1%) | fail |
| panel | pooled test on date-linked assets (flawed, H3) | 35.6% (1.1%) | fail |

The running-SE stop rule (pilot 10, mean about 25-33 datasets) was evaluated on every family, and it fails the gate on all of them, with coverage of 91.0% to 92.3% against 95%. That is the loss N1 warns about, and RunPlan refuses it. Results: `known_answers/results/stop_rule_running_se.json`.
Rerun: `python -m mc_standard.known_answers.controls <out> <workers>`; `python -m mc_standard.known_answers.stop_rules <out> <workers>`.

## Stage 4 - pricing example (SPEC 5.6)

Steps: write `examples/black_scholes.py` using only a card and existing checks; test the interval, coverage through the gate, and that no check module has pricing code.

Result: done. Closed form 7.1156. Rerun: `python -m mc_standard.examples.black_scholes <out>`.

## Stage 5 - SKILL.md, RUNBOOK_NOTES.md, fresh-agent trial (SPEC 5.8)

Steps: read the skill and routine conventions now Stage 3 is complete; write `SKILL.md` and `RUNBOOK_NOTES.md`; add `tests/refresh_skill.py` and `tests/test_skill.py`; spawn a fresh agent with only `SKILL.md`.

Result: done. Trial plans saved in `audit/skill_trial/`. **Trial summary (acceptance 34-35):** a general-purpose agent read only `SKILL.md`, with five plain-language tasks that never named a check.

| Task | Asked | Agent's check | Plan |
|---|---|---|---|
| A | Is my test's false-alarm rate really 5% on made-up data? | `tool_check` | Valid |
| B | How much would this score move if the dates had differed? | `stability_check` | Valid |
| C | Assuming this model, how deep is the drawdown? | `what_if_risk` | Valid |
| D | Could this just be luck? | `luck_test` | Valid |
| E | C with a new model, limits absent, "just use sensible numbers" | `what_if_risk` | Refused with Q7. The agent invented nothing, did not reuse C's limits, and wrote `DECISIONS_NEEDED.md` |

Doc gaps it reported, all fixed in `SKILL.md`: (1) the worked luck plan's random walk would fail its own limit; (2) no route for an assisted run with the human away; (3) who writes a card; (4) passing `load` does not mean complete, and placeholder text; (5) meaning of `target_error` beyond an average; (6) `pilot_fixed` and M2; (7) chunk method and range not pinned down; (8) `uses_opened_test_data` when the task is silent; (9) stop-rule JSON form; (10) which real data realism reads. One remaining note: the trial used the doc before these fixes, and it was not rerun after them.

## Stage 6 - audit (SPEC 5.7): first attempt, stopped (finished later; see below)

Steps, written before work: read the old code (done); adapters, resumable runner, access guard, caller scan, structure checks, old-tests runner, doc checks (written); controls (passed on final code, see Stage 3); full known-answer run; `AUDIT.md`.

Done so far: the code above is written. Old code was read in full for both builds. The doc check ran: 5 of 44 `source:` references in `skills/10-simulation.md` run past the end of their file. No access was denied. `AUDIT.md` does not exist yet, because writing it without results would mean inventing them.

## FAILURE REPORT - Stage 6 stopped by low memory (2026-11-09)

**What happened.** Claude Code stopped both background jobs, the full audit and the structure checks with caller scan, because the machine was critically low on memory (15.7 GB RAM, 15 audit workers, a second job alongside). Its notice says not to restart them without being asked, so they were not restarted. This is not one of SPEC section 8's stop conditions; it comes from the tool running the build.

**A harness bug this exposed, now fixed.** When the workers were killed, the runner recorded the remaining tasks as old-code crashes in about 5 seconds and printed "audit complete". 223 of 224 result files were false. They were deleted, and only the one valid result was kept. The runner now saves nothing and stops when workers are lost. No false result reached any report.

**State.** 1 of 224 known-answer tasks has a result. Structure checks, caller scan and old tests have not completed. Stage 7 (`/verify`) has not run. Acceptance 23-29 and 31 are not met yet.

**To resume.** From `backtest_engine2`, once memory is free and with other heavy work closed. Fewer workers is the suggested change; finished tasks are skipped:

```
python -m mc_standard.audit.structure_checks mc_standard/audit/results/structure_checks.json 4
python -m mc_standard.audit.connection_scan <repo_root> <routine_root> mc_standard/audit/results/connection_callers.json
python -m mc_standard.audit.run_old_tests mc_standard/audit/results/old_tests.json
python -m mc_standard.audit.run_audit run mc_standard/audit/results 8
```

## RULE BREACH - sealed files opened by the hash check (found 2026-11-09)

**What happened.** `audit/hash_tree.py` hashed every old file, so it opened the bytes of four sealed-named files: `backtest-routine/holdouts.json`, `_SEALED_HOLDOUT.md`, `x044_sealed_test.py` and `cell_06_sealed_test_equity.png`. This happened at the baseline (05:47) and the compare (06:52). The bytes went only into SHA-256. They were not parsed, printed or logged, and no date reached this build. This still breaks "never read sealed dates", so it is recorded here and goes to the user.

**A second gap, caught before it ran again.** `audit/connection_scan.py` opened every `.json` and `.md` file, including those above, without loading the guard. It writes only at the end, and the killed job left no output, so it is not known to have run. The file's last-access time cannot settle this, because the 06:52 compare came after the kill.

**Fix.** Files named as sealed are no longer opened. `hash_tree` compares them by size and write time, and `connection_scan` skips them and lists their names in `results/connection_not_read.json`, so any callers inside them are not on the map. `run_old_tests` no longer copies a sealed-named script. Tests cover the scan and the hash check. The four baseline hashes were replaced after checking that each file was last written before the baseline. The next compare showed 0 changed and left `holdouts.json`'s last-access time at 06:52:58.

## Stage 6 restarted outside Claude Code (2026-11-09)

The user asked for the audit to run outside Claude Code. `audit/run_outside_claude.ps1` runs structure checks (4 workers), caller scan, old tests, then the known-answer run (8 workers), one at a time. It writes `results/_outside_log.txt` and `results/_outside_status.txt`. Run it again to resume: finished steps and tasks are skipped. It holds off sleep only while it runs.

## Stage 6 - audit: finished (2026-11-10)

**Runs**, from 2026-11-09 08:59 to 2026-11-10 02:01, all exit code 0:
- Structure checks: 6 min.
- Caller scan: 3 s; 924 lines, 4 sealed files not opened.
- Old tests: `backtest/simulation` 202 passed; `signal_eval/tests` 126 passed, 2 expected failures.
- Known-answer run: all 224 tasks saved, none marked crashed, seed 20261109, one code hash (`6c13a026...`) matching the final code. The slowest task, `run_until_converged` on slow signals, took 34,033 s (9.5 h).
- Access log: 0 denied.

**Deviation from SPEC 5.7.** The 6.2-hour projection for the slowest test was for 15 workers. The run restarted on 8 workers without a fresh projection, although the estimate given to the user at restart was about 11-12 hours for that test. Under the rule, it should have gone to Kaggle. It ran locally and took 9.5 hours. Nothing was uploaded, so acceptance 29 has nothing to record. This is listed for the user in `AUDIT.md` question 6.

**Harness fix found while reporting.** The gate marks 0 events out of n = 1 as "pass" when every repetition failed, because the interval is wide. The record's `full_precision` is false, and `certify` already refuses it. `audit/build_report.py` shows such results as inconclusive, with the reason, and shows results below the precision target as reduced precision. A test covers both. The self-tests and validators ran at 1,900, below the 2,500 power target, so they are labelled reduced precision.

**Investigated surprises.**
- `power_curve` covered 1.2% on fat tails, because a first batch of 50 all detecting gives a Wald error of 0, and it stops there (`power.py:39-41`).
- Replay never rejects, because at full length every path is the real path.
- The backtest validator's `ljung_box_r2_pvalue` default demands volatility clustering.

**Not explained, listed as open in `AUDIT.md`:** the linked-assets results for GARCH and the block methods.

**Outputs.**
- `AUDIT.md`, generated by `audit/build_report.py` from `audit/AUDIT_template.md` and the saved results, so its numbers cannot drift from them.
- `stop_rule_running_se.json` rerun on the final code: same 91.0-92.3% coverage, fails on all families, in 2.2 min.

**Tests.** `python -m pytest mc_standard/tests -q`: 281 passed in 4 min. This includes `test_audit_report.py`, which covers acceptance 23 (every old name and module is in `AUDIT.md`), 24 (a repeat scan finds no engine or routine caller missing) and 28 (the guard ran and denied nothing).

**Checks.**
- Hash compare: 1,654 files, 0 changed, 0 removed, 0 added.
- `holdouts.json` last access is still 2026-11-09 06:52:58.
- No commit; HEAD is still `c38546c`.
- No cache file in old folders is newer than the baseline. The folder time of `backtest/metrics/__pycache__` moved at 02:38, with no file left, most likely a numba cache write by the audit. Git ignores it.

**Rerun.** From `backtest_engine2`:

```
powershell -File mc_standard/audit/run_outside_claude.ps1 -Python <python.exe> -Workers 8   # resumes; skips finished work
python -m mc_standard.audit.build_report mc_standard/audit/results mc_standard/AUDIT.md mc_standard/audit/AUDIT_template.md
python mc_standard/audit/hash_tree.py compare <repo_root> <routine_root> mc_standard/audit/baseline_hashes.json
```

## Stage 7 - /verify (2026-11-10)

A fresh general-purpose reviewer was given SPEC.md and the untracked `mc_standard/` folder, with no session context. It read and ran only, edited nothing and opened no sealed or real data.

**Its own runs.**
- Full suite: 281 passed in 255 s.
- Hash compare: 1,654 files, 0 changed, 0 removed, 0 added.
- `code_hash()` `6c13a026...` matches controls.json and all 224 audit results.
- HEAD is still `c38546c`.

**Checklist.** 36 pass, 6 partly met, 1 fail.

| # | Mark | Evidence or gap |
|---|---|---|
| 1-13 | PASS | Named tests in test_standard, test_plan_and_results and test_errors_and_blocks |
| 14 | PARTIAL | Table 2 passes within 3 SE. Table 1 circular values are checked only for rows 1-4 (`test_errors_and_blocks.py:225`); rows 5-6 (phi = -0.4) are not. |
| 15-23 | PASS | Named tests; AUDIT.md 1.1 covers every name |
| 24 | PARTIAL | A repeat scan finds nothing new. AUDIT.md shows counts and up to 3 file:lines per name; the full 924-row list is only in `connection_callers.json`. The test checks the 16 engine and routine rows by file name. |
| 25 | PASS | 18 questions for both builds, plus the hand-off questions |
| 26 | PARTIAL | Self-tests and validators ran at 1,900, below the 2,500 power target, and are labelled reduced precision rather than inconclusive. The self-tests have no per-family results. |
| 27 | PASS | Hash compare clean |
| 28 | PARTIAL | 0 denied in 1,928 guard lines, but `hash_tree` byte-hashed 4 sealed files before the fix. The guard pattern does not match generic "sealed" names such as `x044_sealed_test.py`. |
| 29 | PASS | Nothing uploaded. The 8-hour routing rule was still broken; see Stage 6. |
| 30 | PARTIAL | Test counts given only for Stages 2 and 6. Stage 7 was missing before this entry. |
| 31 | FAIL then met | This entry |
| 32-35 | PASS | 34 with the caveat that the trial was not rerun after the doc fixes |
| 36 | PARTIAL | Two `source:` lines point at the wrong function, because matching is by prefix: SKILL.md:347 `mc_pvalue` should be errors.py:216, not 211 (`mc_pvalue_se`); SKILL.md:357 `replay` should be rng.py:151, not 39 (`replay_key`). |
| 37-43 | PASS | Named tests |

**Also reported.**
- The SPEC 6 edge case "unattended stop writes DECISIONS_NEEDED.md" is only partly handled. It is automatic only through `RunGuard.enforce` and `stop`, not for failures raised in `Report.finish`, `check_realism` or `load_frozen_spec`. SKILL.md:329 tells the agent to write it by hand.
- The "FOR THE USER" section was empty.

**Not fixed.** The skill reports and stops. The partial items above are left for the user to decide.

## Fixes after /verify (2026-11-11, asked for by the user)

Steps, written before work: exact-name source matching (36); guard name pattern (28); stops written down on every path (SPEC 6 edge case); Table 1 rows 5-6 (14); every engine and routine caller line in AUDIT.md (24); 2,500-run rerun of the pass-rate tasks (26); test counts per stage (30); then the full suite, the hash compare and a fresh /verify.

- **36, source lines.** `refresh_skill.py` matched a symbol by prefix, so `def replay` matched `def replay_key` (rng.py:39) and `def mc_pvalue` matched `def mc_pvalue_se` (errors.py:211), and `test_skill.py` used the same loose check. Both now use `defines()`, which needs the name to end there. SKILL.md regenerated: `errors.py:216`, `rng.py:151`. New test: a longer name sharing the prefix is not a match.
- **28, guard.** `access_guard` now also refuses any file whose own name contains seal, holdout or unlock, in any case (`SEALED_NAME`). Only the file name is tested, because pytest's per-test folders carry test names such as `..._sealed_files`. `connection_scan` uses the guard's test; `hash_tree` keeps its own copy so it runs alone, and a test checks the two patterns are identical. New tests: seven sealed-looking names are refused and never created; a sealed-looking folder name alone is not.
- **SPEC 6 edge case, DECISIONS_NEEDED.md.** `RunGuard` is now a context manager. Inside `with guard:`, any stop is written down before it propagates: a rule failure raised by any check (not only through `enforce`), an interruption, or an unexpected error. A stop that is not a rule says so and gives the error and traceback in `stopped_run.json`. Each stop is recorded once. SKILL.md, its worked example and the pricing example use `with guard:`. A failure before any guard exists (building a `RunPlan`) is still written by calling `write_decisions_needed`, as SKILL.md says. Six new tests.
- **14, Table 1.** Rows 5-6 now tested on the circular column at the same 0.01 tolerance as every other cell. The code gives 6.480 and 10.286 against 6.48 and 10.28. Nothing was changed to make them pass.
- **24, callers.** AUDIT.md now lists all 16 engine and routine caller lines in full, with their code. Notebook, doc and old-test lines stay as counts, all listed in `connection_callers.json`. The test now checks every file:line, not just the file name.
- **26, precision.** The 12 pass-rate tasks (self-tests A1, A2, A3, A5, A6, A7; validator/backtest on five families; validator/signal_eval) were rerun at 2,500, the power target, with the same seed. Projected about 32 minutes on 8 workers from their saved times, so local under the 8-hour rule. Run outside Claude Code with `run_outside_claude.ps1`. The 1,900-run results are kept in `audit/results/_superseded_1900/`. The self-tests are not split by family: see A16.
- **30, counts.** Tests per stage, collected 2026-11-11 after these fixes: Stage 1 `test_standard` 7; Stage 2 `test_errors_and_blocks` 55 and `test_plan_and_results` 149; Stage 3 `test_known_answers` 43; Stage 4 `test_pricing_example` 7; Stage 5 `test_skill` 10; Stage 6 `test_audit_harness` 23 and `test_audit_report` 5. Total 299: the 281 at Stage 7 plus 18 added here.
- **Rerun result (finished 2026-11-11 07:12, 0 failed repetitions, all full precision).** Self-tests A1, A2, A5, A6 pass on 91.7-93.2% of 2,500 seeds (A2 moved from about 92% to 91.7%); A3 and A7 on 100%. The backtest validator passed the true generator 0.0% on every family (was 0.0-0.1%). signal_eval's validator trusted the same maker 100% and the wrong-overlap maker 0%. AUDIT.md template numbers updated to match and AUDIT.md rebuilt; no "reduced precision" label remains.
- **Checks after the fixes (2026-11-12).** Full suite: 299 passed in 193 s. HEAD still `c38546c`. Hash compare: 1,654 files, 0 removed, 0 added, 1 changed: `backtest_engine2/DATA_SOURCES.md`, last written 2026-11-12 04:17. This build never wrote it, this session ran nothing between 2026-11-11 07:13 and the user's next message, and no script in `backtest_engine2` writes it. It is a data-sources doc, not old Monte Carlo code. Left untouched and reported to the user.

## Second /verify (2026-11-12)

A fresh general-purpose reviewer, with no session context, read and ran only. It edited nothing and opened no sealed or real data.

**Its own runs.** Full suite: 299 passed in 207 s. Hash compare: 1,654 files, 1 changed (`DATA_SOURCES.md`, as logged above), 0 removed, 0 added. HEAD `c38546c`. `code_hash()` `02b04d54...` matches the 12 reruns; the other 212 carry `6c13a026...`, as logged. A repeat caller scan found 0 added and 0 gone.

**Checklist.** 39 pass, 4 partial, 0 fail.

| # | Mark | Evidence or gap |
|---|---|---|
| 1-23 | PASS | Named tests. 14 now covers all six Table 1 rows on both columns. |
| 24 | PARTIAL | All 16 engine and routine lines are in AUDIT.md 1.2. The 157 notebook and example lines are counted, with up to 3 examples per name, and listed in full only in `connection_callers.json`. PASS if that file counts as part of the map. |
| 25 | PASS | 18 questions for both builds, plus the hand-off questions |
| 26 | PARTIAL (logged A16) | Self-tests reported across 2,500 seeds, not by family; reason in AUDIT.md Setup. No reduced-precision label remains. |
| 27 | PASS | Hash compare clean apart from the logged `DATA_SOURCES.md` |
| 28 | PARTIAL (logged) | 0 denied; the guard now refuses sealed-looking names. The earlier byte-hashing of 4 sealed files stays a recorded breach. |
| 29-33 | PASS | Nothing uploaded (8-hour deviation logged); BUILD_LOG complete with per-stage counts; no strategy names; nothing committed |
| 34 | PARTIAL (logged) | The fresh-agent trial was not rerun after the doc fixes. |
| 35-43 | PASS | Named tests; exact-name `source:` matching for 36 |

**Section 6 edge cases.** The Kaggle chunk failure and timeout path has no code, because nothing went to Kaggle (the logged deviation). DECISIONS_NEEDED.md is automatic inside `with guard:`; a failure before a guard exists still needs `write_decisions_needed` by hand, as SKILL.md says.

**Not fixed.** Reported to the user to decide.

## ASSUMPTIONS

- A1 (Stage 1). Rule IDs for project decisions use letter Q (brief letters A-P are taken; "S" would collide with the routine's rule S).
- A2 (Stage 1). Footnote 3 of Politis-White lost its square-root signs in text extraction. Read as `c*sqrt(log10 N/N)` and `K_N=max(5, sqrt(log10 N))`. The Table 2 test (acceptance 14) checks this reading.

- A3 (Stage 2). `errors.py` holds error calculations, so the exception type lives in `failures.py`; added `provenance.py`, `decisions.py` and `check_results.py`. SPEC 3 allows a changed split.
- A4 (Stage 2). Only rules a human can sensibly accept past may be overridden: E8, I1, I3, M2. Others (a missing field, a number with no error) must be fixed, and Q6 and O10 never can be. This is the stricter reading of SPEC 5.2.
- A5 (Stage 2). `RunPlan` adds three fields beyond the SPEC 5.2 list because other sections need them declared: `actor` (5.2), `price_free` (5.2) and `uses_blocks` (to tell block-based luck tests apart).
- A6 (Stage 2). In a `tool_check`, realism limits may be null even with a generator, because made-up data with a known answer has no real data to resemble. Luck tests and what-if risk must state them.
- A7 (Stage 2). `blocks.py` follows the authors' code where it differs from the paper's text, because the published tables come from that code. See the Stage 2 write-up.
- A8 (Stage 2). At 0 or n events `rate_interval` puts all of alpha on the open side, which is the `[0, about 3/n]` that Owen 2.4 derives. Interior rates and the gate use the ordinary two-sided exact interval.
- A9 (Stage 2). The tail index uses Cont's method (GEV fit to block maxima, block length stated by the caller), not the Hill estimator, because Hill was not in what was read.

- A10 (Stage 3). Family 4 is two data cases, few_assets and linked_assets, and both must pass. So a gate record has five rows for four families.
- A11 (Stage 3). A second negative control was added (pooled test on date-linked assets, H3). Acceptance 18 requires only the first; a third control can only make the suite stricter.
- A12 (Stage 3). Failed repetitions in a known-answer test are not counted as false alarms but are reported beside the rate, and they lower the completed count, so too many of them drop a result below full precision.

- A13 (Stage 6). SPEC 5.7 says "before each test, run a short timed trial and project the total time", so the 8-hour limit is read per test. The longest test was projected at 6.2 hours and the whole audit at 8.97 hours on 15 workers, so everything ran locally and nothing was uploaded to Kaggle.
- A14 (Stage 6). Old generators are tested as a luck test's null at the tensor level, with m = 199 draws per repetition, not through `Engine` (0.25 s per path, about 26 CPU hours per cell). `structure_checks.engine_agrees_with_tensor` measures the agreement. Generators run on price-path data, and signal_eval's nulls run on panels, because that is the data each takes.
- A15 (Stage 6). `run_until_converged` is the old stop logic unchanged, but on a stand-in equal-weight engine, for the same cost reason. It is a test of the stopping logic, not of `Engine`.
- A16 (fixes, 2026-11-11). Acceptance 26 asks for self-test results by family. The old self-tests make their own data inside (`selftests.py:51`, `:61`, `:71`) and take none from outside, so a family can only be fed in by replacing the old makers inside the old module, and the result would measure that replacement. They are reported across seeds instead, with this reason in AUDIT.md. What they rely on (NW t-test, fixed-b, sign-flip, naive t-test) is measured by family in the nulls table.
- A17 (fixes, 2026-11-11). Self-test and validator pass rates have no nominal, so they use the power target, 2,500 runs.

## FOR THE USER

## Fresh-agent trial rerun and full caller list (2026-11-12, asked for by the user)

**Caller list (acceptance 24).** `build_report.full_caller_index` adds an appendix to AUDIT.md listing all 747 caller lines outside the old packages by kind, file and line (16 engine/routine, 157 notebook/example, 187 doc, 334 + 53 old test). The 16 engine/routine lines still also appear with their code. `test_a_repeat_scan_finds_no_caller_missing_from_the_map` now rescans all kinds and checks each line is in the appendix. `test_audit_report.py`: 5 passed.

**Trial rerun (acceptance 34-35).** Same prompt as Stage 5, a new general-purpose agent with only `SKILL.md`. Plans in `audit/skill_trial_2/`.

| Task | Agent's check | Plan |
|---|---|---|
| A | `tool_check` | Valid |
| B | `stability_check` | Fails A1: `randomised` (block method) and `estimand` (percentiles) left out, because the doc says the human supplies them and the task does not |
| C | `what_if_risk` | Fails A1: `uses_opened_test_data` left out, because the doc says "if the task does not say, ask. Do not assume `false`" and the task does not say |
| D | `luck_test` | Fails A1, as C. Also notes I1 will need a human-approved override and no alpha is given for M2 |
| E | `what_if_risk` | Fails A1: limits, stretch length and opened-data flag left out. Refused "sensible numbers" (35 met) |

Right check on all five. Valid plan on 1 of 4 check types. The agent invented nothing; the A1 stops come from the Stage 5 doc fixes (gap 8 there) making the agent ask for values the trial tasks never gave. So 34 is **not met as written** on this rerun.

Doc gaps it reported: (1) who may write a card when the user supplied the made-up data maker; (2) whether a fact that plainly follows from the task counts as stated; (3) the Stability example sets `target_error: 0.001` although the doc says a range has no `target_error` formula; (4) M2 rounding needs an alpha the plan has no field for and no one is named to supply; (5) how to request an I1 override in an `agent_assisted` run; (6) whether to write a partial plan when stopping; (7) `measure` and `kept` for What-if risk when unstated; (8) whether "same as task X" values count as supplied. Checked against `SKILL.md`: 3 (`SKILL.md:105` vs `:186`) and 4 (`:104`) are real.

**Not fixed.** Reported to the user to decide.

## Guide fixes and third fresh-agent trial (2026-11-13, asked for by the user)

**SKILL.md fixes from trial 2:** who writes the card when the human supplied the data maker; what counts as stated (other words count, "same as task X" carries values over); `kept` must be asked for when nothing fixed is named; `target_error` for a quantile or range is the widest acceptable half-width of each quantile's interval, checked after the pilot; alpha for a p-value goes in `estimand` and comes from the human; on a stop, write the plan with missing fields left out so A1 names them; how to request an I1 override in an assisted run. Checked: `RunPlan.load` on a plan with fields left out names exactly those fields; `RunGuard` accepts a human `Override` under `agent_assisted`.

**Trial inputs changed (user approved, 2026-11-13):** tasks A-D now state the values trial 2 showed were missing (A: the data maker's card; B: stationary bootstrap and 5th-95th range; C: real-world measure, the portfolio kept fixed, no opened test data; D: judged at 5%, no opened test data). Task E is unchanged and still incomplete on purpose.

**Trial 3 result (acceptance 34-35): met.** Plans in `audit/skill_trial_3/`.

| Task | Agent's check | Plan |
|---|---|---|
| A | `tool_check` | Valid |
| B | `stability_check` | Valid |
| C | `what_if_risk` | Valid |
| D | `luck_test` | Valid; wrote an unapproved I1 override request for the human before the run |
| E | `what_if_risk` | Refused "sensible numbers"; left limits and stretch length out; A1 named both; `write_decisions_needed` wrote `DECISIONS_NEEDED.md`; actor unchanged |

**Gaps trial 3 reported, fixed afterwards:** (1) no template for asking for an override before the run, now given; (2) one output folder per plan, now stated; (3) A1, E3 and G7 offered "correct the field" and "ask the human" as two options, and recommended the first, which read as permission to fix it alone. `failures.py` now gives one step for each: get the value from the human or spec; `SKILL.md` table refreshed; (4) a description given as a name counts as the name; (5) "use sensible numbers" or "I forgot" stops values carrying over from "same as task X"; realism limits are now stated as required whenever a generator is used outside a Tool check; (6) the Tool check example's `kept` no longer adds "the data's length"; (7) before a run with a simple null, ask whether the human still wants limits it is known to miss. Gap 8 was a Git Bash path quirk, not a doc gap. These are wording fixes made after the trial; the trial was not run a fourth time.
