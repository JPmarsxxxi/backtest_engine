# x101 — autonomous EDA test run

A scoped experiment: can the finding-alphas EDA ladder be run with **no human in the loop**, gated by
two cheap judges instead of the user?

This suspends `CLAUDE.md`'s one-step-per-turn human gate **for this run only**, deliberately. The rule
still governs normal sessions.

## Shape

| role | agent | model |
|---|---|---|
| runner | `eda-runner` | Opus |
| judge A — sequence | `eda-judge-sequence` | Haiku |
| judge B — rules | `eda-judge-rules` | Haiku |

Orchestrated by the main session: spawn runner for step N -> collect output -> spawn both judges in
parallel -> gate -> continue or halt.

## Ladder

`Step 0` (TAP corner) -> `Step 1` (source + claim) -> `Step 1b` (EDA) -> HALT.

## Gate

Each judge returns **PASS**, **FAIL-MINOR** or **FAIL-MAJOR**.

- **Both PASS → advance.**
- **Any FAIL-MAJOR → HALT.** The run stops and the human decides.
- **FAIL-MINOR only → fix and continue.** The runner is sent back to fix exactly the named defects and
  nothing else; only the judge(s) that flagged them re-run. If that re-check passes, advance.
- **A minor fix that fails its re-check, or a fix that would change a number or a verdict → treated as
  FAIL-MAJOR.** No second round of fixes.

**MAJOR** — anything that compromises validity: the holdout touched; an off-limits source used;
lookahead; a rule file missing or written after its result; a parameter cherry-picked with no
point-in-time rule; a failed claim reworded into a pass; an earlier verdict changed silently; a data
load with no access-log row; the wrong step, or running ahead.

**MINOR** — a recording or labelling defect that can be corrected **without changing any number, any
verdict, or what data was touched**: a missing flag, tier label or citation; a missing plot or attempts
row that can be backfilled truthfully; format.

**When unsure, MAJOR.**

## Continuation (set 2026-09-15, by the user)

The orchestrator advances **without asking the user** after every double PASS. It stops only when:

- a judge returns **FAIL-MAJOR**;
- a minor fix **fails its re-check**;
- a runner invocation **dies** (usage limit, crash) — relaunch only after checking for half-finished
  work; if any exists, stop;
- the next sub-claim would **open the CONFIRM slice** (D20) — a one-shot action, so the user decides;
- **H2's running order is finished** — stop and report before any new claim is chosen.

This is a deliberate, scoped exception to `CLAUDE.md`'s one-step-per-turn rule, for this test only. The
step gate still exists — it is the two judges. Only the human "go" between steps is removed.

## Constraints on the runner

- TRAIN only: 2017-08-18 -> 2023-03-19 (`x099_prob_ev_btc/SPLITS.md` rule 1). VAL / TEST / SEALED closed.
- Every data load logged to `ACCESS_LOG.md` before use.
- Writes confined to `notebooks/x101_eda_autorun/`.
- One kernel, one notebook: `_x101_kstart.py` -> `_krun.py` -> `_x101_append.py`.
- Every cell ends with a saved `cellplot` figure.
- The batch tracker for this run is `alpha_log_provided.md` in this directory — **not** the live
  `finding-alphas/alpha_log.md`. One session entry is withheld from it.

## Known limits of this test

The judges are Haiku and check **process, not correctness**. They cannot verify a statistic, catch a
subtle lookahead, or tell a real effect from a fitted one. A double PASS means "the loop was
followed", never "the finding is true". Nothing from this run enters `alpha_log.md` without review.
