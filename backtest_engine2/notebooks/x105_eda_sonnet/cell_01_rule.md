# cell_01 rule — C3.1 existence

**Sub-claim (verbatim, decomposition table):** "Both legs exist, vary, have usable joint coverage
in TRAIN; `count_toptrader_long_short_ratio` and `sum_toptrader_long_short_ratio` are genuinely
distinct series, not one column relabeled twice."

**Why it matters:** if either leg is degenerate or the two top-trader columns are the same series
twice, every later C3.x cell (built on the spread = top-trader minus retail) is contaminated before
it starts.

**14c menu row used:** decomposition floor Q1 "Existence" (`skills/14c-eda.md` §Step 1 floor table,
row 1) — no Step-2 statistical-test row fits "does a column exist/vary/duplicate another," so this
runs off-menu tools per the floor's own instruction (coverage count + Pearson corr + exact-value
check), one sentence each, both tied to this claim.

**Split (declared this cell, once, from coverage counts per decomposition report):**
`G.declare_split` on BTC, columns `count_long_short_ratio` + `sum_toptrader_long_short_ratio`:
- EXPLORE = 2020-09-01 → 2021-12-31
- CONFIRM = 2023-01-01 → 2023-03-19 (not opened this cell; declared only)

**Test:**
1. Coverage — `G.coverage` on the 3 BTC columns (`count_long_short_ratio`,
   `count_toptrader_long_short_ratio`, `sum_toptrader_long_short_ratio`) restricted to EXPLORE.
2. Variation — non-null count and stdev > 0 for each of the 3 columns in EXPLORE.
3. Duplicate check — Pearson corr(`count_toptrader_long_short_ratio`,
   `sum_toptrader_long_short_ratio`) on EXPLORE rows where both non-null, plus a direct
   `.equals()` exact-value check.

**Parameter statement:** no free parameter (no lookback/horizon/threshold swept at this cell).

**Supported if:** all 3 columns have EXPLORE coverage ≥ 60% (guard's own floor) AND stdev > 0 for
each AND corr(count_toptrader, sum_toptrader) ≤ 0.999 AND the two are not exact-value identical.

**Refuted if:** joint usable EXPLORE coverage < 60% for the split columns (guard would refuse the
split outright — refusal itself is the refutation), OR corr(count_toptrader, sum_toptrader) > 0.999,
OR `.equals()` is True (one column relabeled twice).

**Inconclusive if:** coverage sits at 60–75% (technically passes guard's floor but thin enough that
a downstream cell's own coverage check should re-flag it), stated as a caveat, not a separate branch.
