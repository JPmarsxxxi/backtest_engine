# Project: signal_eval (price-free signal evaluation for the backtest engine)

refer to "C:\Users\User\backtest_engine\backtest_engine2\signal_eval\BUILD_BRIEF.md"
spec: `SPEC.md` (approved 2026-11-03). Decisions and per-module verdicts: `MODULE_WALK.md` (D1-D56; it wins over every other file).

## Tech stack & commands

- Language: Python (the engine's own interpreter), numpy, pandas, scipy, pyarrow. Sibling package to `backtest/`; nothing inside `backtest/` is edited.
- Install, run, lint: none yet. Fill these in as the build stages in `SPEC.md` section 8 land; do not invent a command that does not exist.
- Test (once `tests/` exists): `python -m pytest signal_eval/tests -q`. If collection fails on a missing `D:` junction, run `python -m unittest` from the tests directory instead (this is how `eda-routine` tests are run).
- Data: `D:\trading_data` (junctions at the old paths). Check the drive is present before any run that loads data.

## Code style

- Lean, precise, concise code. No unnecessary abstractions: three similar lines beats a premature helper.
- No emojis, in code, comments, or commit messages.
- No comments explaining WHAT code does. Only comment a non-obvious WHY (a workaround, a hidden constraint).

## Workflow contract

- The build follows `SPEC.md` section 8, one stage at a time, top down. A stage is done only when its own tests pass.
- UNATTENDED BUILD (authorised by the user 2026-11-03, they are away): do NOT stop to ask between stages. When a stage's tests pass, write its entry in `BUILD_LOG.md` and start the next. Stop only on a stop condition in `BUILD_KICKOFF.md`. This replaces the engine's per-step "wait for go-ahead" for this build only; it does not relax any rule under "Project-specific rules". If you are in a session where the user is present and has not said to run unattended, stop and ask between stages instead.
- Before each stage, write the list of steps you are about to take into `BUILD_LOG.md` (the log is the checkpoint the user reads later).
- Before calling a stage or the whole build done, run `/verify` against the acceptance criteria in `SPEC.md` section 7.
- Any change to a decision goes into `MODULE_WALK.md` first, with the user's call and the date, then into the code. Never change behaviour silently.
- Never commit to `main`/`master` unless explicitly told to. Confirm the current branch before committing; if on main/master, stop and ask.
- Never force-push, rebase, or run other history-rewriting git commands without asking first.

## Project-specific rules

- The five rules in `BUILD_BRIEF.md` are not negotiable. In score mode there is no P&L, Sharpe, IR, return, drawdown, cost or turnover-in-money field: absent, not zero. Every score-only output carries the fixed line "no prices, no costs, no capacity: not evidence a strategy makes money".
- Do not edit any existing engine file (`DataPanel`, `data_hygiene.py`, `evaluate.py`, `eda_guard.py`, ...). Reuse by import only.
- No default values for the arguments listed in `MODULE_WALK.md` ("Arguments collected so far" plus D42, D46-D49, D56). A missing one raises at construction. Do not fill one in "to be helpful".
- TEST stays sealed. Never create or edit `SEALED_UNLOCK.json`, never run the unlock script, never pass a bare token. Only the human does (D11). A statistic on a sealed date is never computed inside the tool.
- The user decides kills and promotions. The tool prints numbers against thresholds written before looking and never prints REJECT, KEEP or BORDERLINE (D52). Never propose killing an idea. Never auto-promote a winner (D53).
- A result that disagrees with an earlier one (for example the Numerai re-score in `SPEC.md` 7.F) is investigated and written up. Never tune code, tolerances or definitions to make it match.
- Effective sample always accompanies a t-stat. Ties use average ranks, in scores and in answers. The Numerai answers are five fixed buckets with most stocks tied.
- Every plot has plain-word axis labels with units, a finding-style title, a legend and one reading sentence.
- Validated data only: cut unvalidated years, never model them. Costs on the price hand-off come from real quotes, never an estimated profile. A hand-off with prices uses the existing price engine; never reimplement P&L here.
- No writes to the alpha log before the user has engaged with the finding in chat.
- Explain mechanics from scratch with concrete numbers first, jargon after. The user is not fluent in microstructure jargon.
