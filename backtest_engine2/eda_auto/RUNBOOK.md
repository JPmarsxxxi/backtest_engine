# RUNBOOK — how a run is driven

## The loop

```
PLAN       ea-planner  ->  CLAIMS.md + SUBCLAIMS.md
INGEST     state.ingest_subclaims(run_dir)
TEST       while state.ready(run_dir):
               dispatch every ready sub-claim IN PARALLEL   (ea-analyst, one each)
               for each returned:  ea-verifier  +  ea-reviewer   (in parallel)
               APPROVE -> done      REVISE -> auto re-dispatch with the issues
               BLOCK   -> stop that sub-claim, collect for the human
REPORT     ea-synthesizer -> REPORT.md
```

`state.ready()` answers the only scheduling question: which sub-claims have all their dependencies
finished. Everything else is bookkeeping that survives a crash.

## Rules the driver follows

- **Dispatch every ready sub-claim at once**, not one at a time. That is the whole point of the
  decomposition carrying a dependency column.
- **A REVISE re-dispatches itself.** Hand the analyst its own issue list verbatim. No human reads it.
- **A BLOCK stops that sub-claim only** — the rest of the run continues. Collect blocks for the
  human at the end rather than halting everything.
- **Verify before acting on a BLOCK.** Reviewers have graded bookkeeping as blocking before, and have
  asserted things that were not true. Check the claim yourself; if the grade is wrong, treat it as a
  REVISE and say so in the log.
- **Check `CHECKS:` reported 11 items.** A reviewer that reports three has dropped eight silently.
  Re-dispatch the review rather than trusting it.
- **A verifier DIFFERS is not automatically a failure** — it is a number to resolve. Read both, and
  if the analyst's is wrong, re-dispatch with the verifier's number quoted.
- **Never relay a number between agents in your own words.** Agents read each other's files. Every
  time a number has been paraphrased into a prompt in this project, it has produced a wrong verdict.
- **Run `state.stamp_times(run_dir)` before each review.** Reviewers are read-only and cannot stat a
  file, so without `TIMESTAMPS.tsv` the pre-commitment check degrades into trusting a rule file's
  own header — which is the claim under test, not evidence for it.

## Starting a run

```bash
cd C:\Users\User\backtest_engine\backtest_engine2
python eda_auto/selftest.py            # 35 checks; do not start a run if any fail
mkdir notebooks/<run_id>
python eda_auto/state.py notebooks/<run_id>
```

Then dispatch `ea-planner` with: the run folder, `eda_auto/DATA_CARD.md`, and its sources.

## Checking on a run

```bash
python eda_auto/state.py notebooks/<run_id>
```

Prints stage, counts by state, what is ready now, anything stuck on a dependency that cannot
finish, and anything blocked awaiting a human.

## What the human gets

`REPORT.md` — one page, every line carrying a cell id and a number or stamped `UNTESTED`. Ranked by
what deserves an hour. Detail sits in `cell_<id>_report.md` files, linked by name.

## Files

| file | what |
|---|---|
| `DATA_CARD.md` | what each column IS and where it is dirty. **Edit this, not the agents** |
| `guard.py` | the seal, the loaders, `peek`, `posterior`, `forward_return`, `declare_split` |
| `state.py` | run state, dependency scheduling, reviewer parsing |
| `selftest.py` | proves the guard still refuses what it promises to refuse |

## What is enforced in code rather than asked for

- The seal at 2023-03-20 — sealed rows cannot be returned, not merely discouraged.
- `entry_lag >= 1` — the bar-open/bar-close trap is unreachable.
- A forward return can only be built from a price, never from a ratio.
- Column meanings come from the card, so there is nothing to declare and nothing to misdeclare.
- `posterior()` returns odds and probability together, so the two cannot be confused.
- `declare_split` refuses a slice that is mostly empty for its own predictor.
- A coin with no positioning data refuses to form a panel, naming why.
