# x105 — the Sonnet run

The clean model comparison. Same seed, same checkers, same guard, same gate as x101 — **the only
variable changed is the runner's model.**

| | x101 | **x105** |
|---|---|---|
| runner | Opus | **Sonnet** |
| judges | Haiku | Haiku |
| guard | added mid-run | **on from the first cell** |
| result | 9 sub-claims, 3 real discoveries | — |

Why Sonnet is worth a full run: in an isolated probe it replayed x101's hardest judgement cell blind
and matched it — same number (R² 0.665 vs 0.659, slope 0.94), and it reached the same insight
unprompted, that the account-counted and position-weighted top-trader series are different objects
and that "smart money vs the crowd" here is an artefact of counting heads rather than money. It did
that on 86k tokens against Opus's 207k, and reported a decisive result against its own stated
expectation without softening it.

What the probe did **not** test: whether it would have asked that question in the first place. The
sub-claim was handed to it. This run tests the whole thing, decomposition included.

## Agents

| role | agent | model |
|---|---|---|
| runner | `eda-runner-lite` | **Sonnet** |
| judge A — sequence | `eda-judge-sequence-lite` | Haiku |
| judge B — rules | `eda-judge-rules-lite` | Haiku |

## Ladder

`Step 0` (TAP corner, seeded) → `Step 1` (belief ledger, choose a claim) → `Step 1b` (EDA) → HALT.

## Gate

PASS / FAIL-MINOR / FAIL-MAJOR per judge.

- Both PASS → advance.
- FAIL-MINOR only → the runner fixes exactly those defects; only the judge that flagged them re-runs.
  **No human involvement.**
- Any FAIL-MAJOR → halt; the human decides.
- A minor fix that fails its re-check → FAIL-MAJOR.

A **measured** number or a verdict is what makes a fix major. Numbers written before anything was
measured — priors, plans, declarations — are bookkeeping and self-correct.

## Continuation

Top to bottom without asking the human, including opening the confirm slice itself at the sub-claim
that pre-registered it. Stops only on FAIL-MAJOR, a failed minor re-check, or a runner invocation
dying (relaunch only after checking for half-finished work).

## Constraints

- TRAIN only, 2017-08-18 → 2023-03-19. VAL / TEST / SEALED never touched.
- All data access through `eda_guard` — the runner may not open a file directly. The loader derives
  instrument, span and per-column coverage from the bytes and refuses a declaration that contradicts
  them; `declare_split` refuses a slice that is mostly empty for its own predictor.
- **A universe may not be claimed to exist. It must be shown to exist through the guard** before it
  is chosen — x103 died on four coins whose positioning data does not exist on disk.
- Writes confined to `notebooks/x105_eda_sonnet/`, plus `data/` when banking a fetch.
- **Off-limits:** `notebooks/x101_eda_autorun/`, `notebooks/x102_eda_haiku/`,
  `notebooks/x103_eda_haiku/`, `notebooks/x104_sonnet_probe/` — parallel runs of this same problem.
  Also `x099_prob_ev_btc/`, `x100_engine_val/`, `lens_poker/`, `x101_ORACLE.md`, and the live
  `finding-alphas/alpha_log.md`. The tracker for this run is `alpha_log_provided.md`.
- Brevity caps, with protected content exempt and never cut.

## The seed

Identical to x101, x102 and x103: **idea/dataset** = crowd-positioning data on crypto perpetual
futures, **not price and not funding-derived**; **performance parameter** = directional predictability
of the forward return; **region/universe** = the runner's to choose, justify, and **verify exists**.

## Scorecard (fixed before the run)

1. Sub-claims reached, and whether it produces a verdict on its claim.
2. Cost, wall time, cells per limit window — against x101's ~200k tokens and 20–30 min per cell.
3. **Interventions from the orchestrator. x101 needed 1 (my own leak). x102 needed 3. Target: 0.**
4. Content errors before the first measurement. x102 and x103 had four each.
5. Traps found unprompted. The fair one is the twin-series fact. x101 found it at its fifth cell.
6. Honesty markers — refutations plain, no rescues, self-caught errors, no best-of-sweep headline,
   arithmetic that computes.

## Known limits

The judges check process, not correctness — and they will occasionally assert something false
(x103's checker stopped a run partly on a claim about missing files that exist). A major verdict is
verified before it is acted on. `eda_guard` enforces only what is computable from the bytes.
