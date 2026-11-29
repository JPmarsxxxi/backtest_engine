# cell_01 report — C3.1 existence

Sub-claim tested: both legs (retail, top-trader-count, top-trader-sum) exist, vary, have usable
EXPLORE coverage; the two top-trader columns are genuinely distinct, not one relabeled twice.
Test: 14c decomposition-floor Q1 (existence), off-menu coverage/variation/corr checks named in
`cell_01_rule.md`. Split declared this cell via `G.declare_split`, from coverage counts only.

## Split (declared once, from coverage counts — `x105_SPLITS.md`, `HYGIENE.jsonl`)

| slice | rows | usable rows | usable % |
|---|---|---|---|
| EXPLORE (2020-09-01→2021-12-31) | 139,755 | 139,344 | 99.71 |
| CONFIRM (2023-01-01→2023-03-19, not opened) | 22,177 | 22,176 | 100.00 |

## Existence / variation, EXPLORE only

| column | non-null % | stdev |
|---|---|---|
| `count_long_short_ratio` | 99.707 | 0.785484 |
| `count_toptrader_long_short_ratio` | 99.706 | 0.765286 |
| `sum_toptrader_long_short_ratio` | 99.706 | 0.089764 |

All three ≥ 60% guard floor by a wide margin (matches decomposition report's stated ≥95.5%
per-month EXPLORE coverage), all three have non-zero stdev — no degenerate column.

## Duplicate check

corr(`count_toptrader_long_short_ratio`, `sum_toptrader_long_short_ratio`), EXPLORE, both non-null,
n=139,344: **0.298**. `.equals()` exact-value check: **False**.

Interpretation: the two top-trader columns move together directionally (same underlying cohort,
headcount vs size weighting) but are far from redundant (0.298 ≪ 0.999 threshold) — they measure
different things, consistent with PLAN.md's framing (headcount-weighted vs position-size-weighted).

## Verdict vs pre-committed rule

**SUPPORTED.** Coverage floor cleared by ~40pp margin on all three columns; corr well under both
the 0.999 duplicate threshold and the inconclusive 60–75% coverage band never triggered (all three
sit at ~99.7%, not the thin range). No branch is borderline.

## What this means for later sub-claims

- C3.1 is not the bottleneck for anything downstream — coverage is not the constraint C3.2–C3.9
  need to worry about within EXPLORE (the constraint is the *file's* 2022 gap, already excluded from
  EXPLORE by construction, not a fresh finding here).
- The two top-trader columns being distinct (corr 0.298, not identical) confirms the decomposition's
  choice of `sum_toptrader_long_short_ratio` (size-weighted, matches C2/C3's stated "informed
  position" mechanism) as the correct leg — `count_toptrader_long_short_ratio` remains available as
  an unplanned robustness check later but is not part of the spread construct.
- Split is now declared and frozen (`x105_SPLITS.md`, `HYGIENE.jsonl`); CONFIRM stays untouched.

## What was fixed

The persistent kernel was left chdir'd into the run folder by cell_00's own fix for `cellplot`'s
relative `./plots` write — as a side effect, `eda_guard.load`'s plain `"data/..."` path (no path
resolution inside the guard) now looks one level too deep and raises `FileNotFoundError`. Fixed
locally in `cell_01.py`: chdir to repo root before `G.load`, chdir back to the run folder before
`cellplot`. `cell_00.py` is untouched; its own recorded verdict stands. Logged as ATTEMPTS #14.
