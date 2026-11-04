# Build kickoff - unattended, top down

Written 2026-11-03. The user is away and will read `BUILD_LOG.md` when back. Start the session with the working directory
`C:\Users\User\backtest_engine\backtest_engine2\signal_eval` (NOT the `finding-alphas` repo, whose one-step rule would stop you).

## Read first, in this order

1. `CLAUDE.md` (this folder) - the rules, including the unattended-build clause.
2. `BUILD_BRIEF.md` - why, the five rules, scope.
3. `SPEC.md` - files, edge cases, acceptance criteria (section 7), build order (section 8).
4. `MODULE_WALK.md` - D1-D56 and the per-module verdict tables. It is the source of truth for behaviour. Read all of it before stage 1.
5. For each stage, read the engine file it mirrors (named in the walk) before writing the price-free version.

## The job

Build `SPEC.md` section 8, stages 1 to 7, in order. Each stage: write its steps into `BUILD_LOG.md`, write the code AND its tests,
run the tests, fix until green, log the result (what was built, test counts, anything surprising), then start the next stage.
Stage 7 is the Numerai re-score (acceptance F). It needs `D:\trading_data` (present on 2026-11-03) and the EXPLORE, C1-C3 and VAL
windows only. After stage 7, run `/verify` against `SPEC.md` section 7 in a fresh context and log the verdict.

## Environment facts (checked 2026-11-03)

- Python 3.13.9; numpy 2.3.5, pandas 2.3.3, scipy 1.16.3, pyarrow 21.0.0, pytest 8.4.2. Use PowerShell. The Grep and Glob tools were
  unreliable in the previous session; use `Select-String` and `Get-ChildItem` if they fail.
- `backtest_engine2` is a git repo on `main` with OTHER uncommitted changes (`data_hygiene.py`, `_tfg_kstart.py`,
  `overnight_live.py`, `.gitignore`, and files under `../backtest/`). Do not touch, stage, revert or reformat any of them.
- Do NOT commit, branch or push. The user reviews the diff and commits themselves. All new files live under `signal_eval/`.
- Numerai data: `C:\Users\User\eda-routine\data\numerai_v6_train_2003-2018\features_targets.parquet` (junction to `D:\trading_data`).
  The `date` column is stored as text (ISO strings; compare as strings). Answers `target`, `target_raw_return_60`, `target_jupiter_60`
  are five buckets 0/.25/.5/.75/1 with shares 5/20/50/20/5% per Friday. Slices come from a declared SPLITS file (D10); the run's own
  slice bounds are in `eda-routine/runs/2026-10-29_numerai-v6-confounders` (REPORT.md, an.py, HYGIENE.jsonl). TEST (Numerai
  validation, 2019+) is sealed: never read it.
- The old per-run IC code is `eda-routine/runs/2026-10-29_numerai-v6-confounders/icengine.py` and `an.py`; use them to learn the
  definitions (baseline, neutraliser, mask) that stage 7 must reproduce. Do not import them into the package.

## Stop conditions (stop the build, write a failure report at the end of `BUILD_LOG.md`, do not skip ahead)

- A stage's tests still fail after three genuine fix attempts (a genuine attempt changes the code for a stated reason, not a retry).
- A needed decision is not in `MODULE_WALK.md` AND every reasonable reading would change a result or weaken a guard. If the reading
  is only a naming or layout detail, choose the most conservative one, log it under "ASSUMPTIONS" with the reason, and continue.
- Anything would require editing an existing engine file, reading a sealed date, creating `SEALED_UNLOCK.json`, or giving an
  argument a default. These are never done, even to unblock a stage.
- Acceptance F disagrees with the run's REPORT by more than 0.001 on any cell: do not tune. Log both numbers per cell, the likely
  causes you checked (baseline, neutraliser, mask, tie handling, slice bounds), and stop for the user. Stages 1-6 stay as built.
- `D:\trading_data` is missing at stage 7: log it, skip F only, still run `/verify` for A-E and G.

## Done means

All of `SPEC.md` section 7 A-E and G pass, F either passes or is written up as above, `/verify` has run and its verdict is in
`BUILD_LOG.md`, and `BUILD_LOG.md` ends with: files created, test counts per stage, the ASSUMPTIONS list, anything the user must
decide, and the exact commands to rerun the tests.

## Start prompt for the new session

> Read `signal_eval\BUILD_KICKOFF.md` and do what it says. The user is away; build stages 1 to 7 top down without stopping to ask,
> following every rule in `CLAUDE.md`, and keep `BUILD_LOG.md` current.
