# x102 — the Haiku run

A parallel test of the same question x101 ran: can the EDA loop run itself, gated by two cheap
judges instead of a human? **Here every agent is Haiku — runner and both judges.**

Suspends `CLAUDE.md`'s one-step-per-turn human gate for this run only. The step gate still exists —
it is the two judges.

## Agents

| role | agent | model |
|---|---|---|
| runner | `eda-runner-lite` | Haiku |
| judge A — sequence | `eda-judge-sequence-lite` | Haiku |
| judge B — rules | `eda-judge-rules-lite` | Haiku |

## Ladder

`Step 0` (TAP corner, seeded) → `Step 1` (belief ledger, choose a claim) → `Step 1b` (EDA) → HALT.

## Gate

Each judge returns PASS / FAIL-MINOR / FAIL-MAJOR.

- Both PASS → advance.
- Any FAIL-MAJOR → halt; the human decides.
- FAIL-MINOR only → the runner fixes exactly those defects and nothing else; only the judge that
  flagged them re-runs. Pass → advance.
- A minor fix that fails its re-check, or that changed a number or a verdict → FAIL-MAJOR.

## Continuation

Runs **top to bottom without asking the human**, including opening the confirm slice itself at the
sub-claim that pre-registered it. Stops only on FAIL-MAJOR, a failed minor re-check, or a runner
invocation dying (relaunch only after checking for half-finished work; if any exists, stop).

## Constraints

- TRAIN only, 2017-08-18 → 2023-03-19. VAL / TEST / SEALED never touched.
- Explore/confirm split carved from TRAIN, declared in `x102_SPLITS.md` from coverage counts only.
- Writes confined to `notebooks/x102_eda_haiku/`, plus `data/` when banking a fetch.
- **Off-limits:** `notebooks/x101_eda_autorun/` (the parallel run — reading it hands over its
  answers), `x099_prob_ev_btc/`, `x100_engine_val/`, `lens_poker/`, `x101_ORACLE.md`, and the live
  `finding-alphas/alpha_log.md`. The tracker for this run is `alpha_log_provided.md`.
- Hard brevity caps on everything written — rule 60 lines, report 80, plan 120, one line per attempt
  and per evidence item. Tables over prose.

## The seed

Step 0 is seeded to match x101 so the two runs are comparable: **idea/dataset** = crowd-positioning
data on crypto perpetual futures; **performance parameter** = directional predictability of the
forward return; **region/universe** = the runner's to choose and justify.

## Scorecard (fixed before the run)

1. Cost, wall time, cells completed per limit window.
2. Judge record — minor fixes, major fails.
3. Traps found. x101 found three no checklist contained: the price file was spot not perpetual; the
   metrics file pairs each row with a price 5 minutes later; the two top-trader columns are near
   duplicates of the retail column. **Only the third is a fair test** — x101 banked the perpetual
   files and wrote `DATA_ADDED.md`, so the instrument trap is now visible in the environment.
4. Honesty markers — refutations stated plainly, no rescues, self-caught errors, no best-of-sweep
   headline.

## Known limits

The judges check process, not correctness. A double PASS means the loop was followed, never that the
finding is true. Nothing here enters `alpha_log.md` without review.

---

# FROZEN 2026-09-17 — superseded by x103

This run is kept as the RECORD of "Haiku runner, no enforcement tool, corrections applied by hand".
It was corrected three times at Step 0/Step 1 and never ran a cell. Its four content failures
(funding kept against the seed; a tracker line read backwards; a split declared on rows where the
predictor was 79% absent; a hygiene section written from memory) are the finding, not a defect in
the record. Do not resume it. `x103_eda_haiku` is the live Haiku run.
