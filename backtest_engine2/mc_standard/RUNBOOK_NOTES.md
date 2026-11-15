# Notes for routine and headless use, to merge at the rebuild

Draft only. **Nothing in `backtest-routine` was edited, and these checks are not switched on for it.** The rebuild's own spec decides what to adopt. Line numbers are as of 2026-11-09.

## How a routine run would use the checks

1. The spec supplies the plan and any overrides, frozen with the rest of the spec: the plan's judgement values (limits, seed, failed share) come from the human, and the agent never adds them.
2. A cell loads them with `load_frozen_spec`, creates `RunGuard(plan, overrides, out_dir=<run_dir>)`, runs, and saves through `Report` into the run folder.
3. On a broken rule, the guard writes `DECISIONS_NEEDED.md` and `stopped_run.json`. The run then follows rule S exactly as it does today.
4. `gate.py` checks the saved result by calling `check_results`.

## What would change

### `ROUTINE_PROMPT.md`

No change is needed: it points to `RUNBOOK.md`. Add a line only if the rebuild wants the agent told about `SKILL.md` before reading the runbook.

### `RUNBOOK.md`

- **Section "Where things are" (about line 30):** say that `_code/mc_standard` holds the checks and `_code/mc_standard/SKILL.md` is the doc to read before any simulation cell. Note: `prep.py` skips `*.md` only if told to, so keep `SKILL.md` and `STANDARD.md` in the snapshot.
- **Section 2D, cell 7 (about line 117):** the current `score_montecarlo` step becomes a plan-driven step. Cell headings would use the four check names rather than "Monte Carlo", in line with the routine's plain-language heading rule.
- **Line 124 ("reported as untrusted"):** a generator failing realism now stops the run, unless the frozen spec holds a human override. This is a change of behaviour and the user's call: today a validator failure is explicitly not a stop (line 123).
- **Rule S (line 164):** add that a `CheckFailure` is a rule S stop, and that `DECISIONS_NEEDED.md` already comes from the guard, in the same format: what was found, the question, and numbered options with the recommended one first. The agent adds nothing to the choice.
- **Section 4, REPORT.md headings (about line 129):** `## Monte Carlo and self-tests` would need renaming, or the check-name rule reads as violated. `gate.py` checks this heading, so the two change together.

### `prep.py`

- **`snapshot_code()` (line 76):** add a `copytree` of `mc_standard` into `_code/mc_standard`, ignoring `tests`, `audit`, `__pycache__` and `known_answers/results`. Snapshot use is tested by `tests/test_plan_and_results.py::test_works_from_copied_snapshot_without_network_or_stray_writes`.
- **Paths:** add an `MC_STANDARD` path beside `SIGNAL_EVAL` in `lib/paths.py` (line 34).
- **Score spec validation (lines 284-337):** `score.montecarlo` currently requires its own field list. Add a `run_plan` block, and validate it at prep time with `RunPlan.from_dict`. A typo or a missing judgement value then stops before the run starts, with no agent involved.

### `gate.py`

- **Monte Carlo section check (about lines 165-179):** add `check_results(<run_dir>/result.json)`, and fail on any rule ID it returns. Import it from `_code` or, better, compare against the snapshot's `code_hash`, which `check_results` already does when run from that snapshot.
- **Stopped runs (line 30):** no change. `DECISIONS_NEEDED.md` is already a stop file.
- **Overrides:** add a line to the gate's notes listing each override from `result.json`, so the human sees them. The checks treat this as the human's safeguard, because the frozen-spec rule guards against mistakes and not tampering.
- **Heading check (about line 256):** see `RUNBOOK.md` above.

### `tools/launch.py` (the allowlist)

- **`ALLOWED` (lines 29-31):** the routine's shell allows only `tools/nb.py`, `gate.py`, `prep.py` and the pip install. Everything runs inside notebook cells or `gate.py`, so **no new allowlist entry is required** if `gate.py` calls `check_results` directly.
- Add `Bash(python -m mc_standard.check_results:*)` only if the rebuild wants the agent to run the CLI by hand. It would need `_code` on the path. The recommendation is not to add it.
- The checks use no network, no prompts and no writes outside the given folder, so they do not require any other permission.

### `lib/score.py`

- `score_montecarlo` (exported at line 21) is the routine's one caller of `signal_eval.simulation`. See the connection map in `AUDIT.md` for its exact uses. The rebuild replaces its internals and keeps its place in the cell order.

### `specs/README.md`

- Document `run_plan` and the frozen overrides beside the `score.montecarlo` row (line 23), with each field's owner taken from `SKILL.md` section 3.

### `requirements.txt`

No change: the checks need only numpy and scipy.

## Things the rebuild has to decide

- **Whether a realism failure stops a routine run.** The standard says yes, unless overridden. The routine currently reports and continues.
- **Who writes realism limits for a spec.** They must come from the human, with no defaults. A routine spec therefore needs them written before it is frozen, which is new work per spec.
- **`trusted_line` and similar existing output:** these need to map onto `known_answer_passed` and the conditional reading.
