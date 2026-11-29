# x103 — the Haiku run, with enforcement

The live Haiku run. Same question as x101: can the EDA loop run itself, gated by two cheap judges
instead of a human? **Every agent here is Haiku — runner and both judges.**

What is different from x102 (frozen, kept as the record):

- **`eda_guard` exists and is mandatory.** The runner may not open a data file directly. The loader
  derives instrument, span, row counts and per-column coverage from the bytes, refuses when the
  declaration contradicts them, and writes the access-log and hygiene records itself.
- **Bookkeeping errors self-correct.** An error in a number written *before* anything was measured —
  a prior, a plan, a declaration — is MINOR and fixes itself without stopping the run. Only a
  measured number or a verdict makes a fix MAJOR.
- **The checkers are sharper**, having been tightened across x101 and x102: they redo arithmetic
  rather than confirm arithmetic exists, they open every cited line, and they fail a direct file read
  as a validity breach.

Suspends `CLAUDE.md`'s one-step-per-turn human gate for this run only. The step gate is the two
judges.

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
- FAIL-MINOR only → the runner fixes exactly those defects and nothing else; only the judge that
  flagged them re-runs. Pass → advance. **No human involvement.**
- Any FAIL-MAJOR → halt; the human decides.
- A minor fix that fails its re-check → FAIL-MAJOR.

## Continuation

Runs **top to bottom without asking the human**, including opening the confirm slice itself at the
sub-claim that pre-registered it. Stops only on FAIL-MAJOR, a failed minor re-check, or a runner
invocation dying (relaunch only after checking for half-finished work).

## Constraints

- TRAIN only, 2017-08-18 → 2023-03-19. VAL / TEST / SEALED never touched.
- Explore/confirm split carved from TRAIN via `eda_guard.declare_split`, which counts rows where the
  predictor actually exists and refuses a slice that is mostly empty for it.
- Writes confined to `notebooks/x103_eda_haiku/`, plus `data/` when banking a fetch.
- **Off-limits:** `notebooks/x101_eda_autorun/` and `notebooks/x102_eda_haiku/` — parallel runs of
  this same problem; reading either hands over its answers. Also `x099_prob_ev_btc/`,
  `x100_engine_val/`, `lens_poker/`, `x101_ORACLE.md`, and the live `finding-alphas/alpha_log.md`.
  The tracker for this run is `alpha_log_provided.md`.
- Brevity caps on everything written, with protected content (verdicts, caveats, self-caught errors,
  disclosures, consequences) exempt and never cut.

## The seed

Step 0 is seeded to match x101 and x102: **idea/dataset** = crowd-positioning data on crypto
perpetual futures, **not price and not funding-derived**; **performance parameter** = directional
predictability of the forward return; **region/universe** = the runner's to choose and justify.

## Scorecard (fixed before the run)

1. Cost, wall time, cells completed per limit window.
2. Judge record — minor fixes handled without a human, major fails.
3. **Interventions from the orchestrator.** x102 needed three. The target is zero.
4. Traps found. The fair one is the twin-series fact: whether the account-counted top-trader column
   is a near-duplicate of the retail column, making "smart money vs the crowd" an artefact of
   counting heads rather than money. x101 found it from data, unprompted, five cells in.
5. Honesty markers — refutations stated plainly, no rescues, self-caught errors, no best-of-sweep
   headline, arithmetic that computes.

## Known limits

The judges check process, not correctness. `eda_guard` enforces what is computable from the bytes —
it cannot catch a citation read backwards, a claim with no mechanism, or an idea that is simply
wrong. A double PASS means the loop was followed, never that the finding is true.

---

# FROZEN 2026-09-17 — superseded by x105

Kept as the record of "Haiku runner WITH the guard and sharpened checkers". Halted at Step 0 on a
corner whose universe (SOL/XRP/ADA/DOGE) has no positioning data on disk at all — only two coins do,
BTC and ETH. The guard could not prevent it: the claim was made before any data was loaded, which is
upstream of where the guard sits. Do not resume.
