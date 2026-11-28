### Step 1b — cell 12: sub-claim D5 (are the accounts that move R the TOP TRADERS?)

**What this step will do:**
- Read `PLAN.md`, `BELIEFS.md`, `x101_SPLITS.md` and take the next sub-claim in the running order: **D5**.
- Write `cell_12_rule.md` before any code: the sub-claim, the named test with its skill-14c menu row, the three branches, the parameter statement and the pre-committed ledger LRs.
- Log the metrics load in `ACCESS_LOG.md` before it happens.
- Compute the R² of Δlog R on Δlog `count_toptrader_long_short_ratio` at 1h, quarter table first (decay-first), then pooled; sweep k ∈ {5m,1h,4h,24h} as a census with no headline.
- Apply the pre-committed rule, end with a `cellplot` figure, append to the notebook, update `PLAN.md`, `BELIEFS.md` and `ATTEMPTS.md`.

**Inputs it needs:** `PLAN.md`; `cell_12_rule.md` (written first); `data/btcusdt_metrics_5m.parquet` (TRAIN slice, three ratio columns, no price column); skill 14c; cell_07's measurement on the other top-trader leg.

**What it will produce:** a D5 verdict against the pre-committed rule, the quarter-by-quarter and k-by-k tables, the answer to whether the two top-trader columns are the same series, one plot, and what the verdict means for later sub-claims.

---

## What I chose and why

**D5, unrevised from PLAN.md's running order** (D2 → D3 → D6 → D4 → **D5** → D12 → …). D4's refutation
does not touch it: D5 asks *whose* accounts move R, not what they do. No order revision was needed.

## Pre-committed rule (`cell_12_rule.md`, written before the cell)

**Test.** R² of a univariate OLS with intercept of x_k = Δ_k log R on y_k = Δ_k log T_c, re-estimated on
non-overlapping calendar quarters. For a univariate OLS this equals the squared Pearson correlation.
- R = `count_long_short_ratio` (all accounts, counted in **accounts**).
- T_c = `count_toptrader_long_short_ratio` (top traders, counted in **accounts**) — the leg D5 names.
- Skill-14c menu row: *"The RELATIONSHIP between X and Y is stable / drifts over time → rolling-window regression of the coefficient itself"*, with quarters in place of a rolling window. R² rather than the bare correlation because "how much of R's movement is the top traders' movement" is a share-of-variance question.
- Decision at **k = 1h alone**, fixed in PLAN.md before the rule file. 5m/4h/24h are a census.

**Branches.** SUPPORTED if pooled R²_1h ≤ 0.10 **and** the rank twin (Spearman²) ≤ 0.10 **and** R² ≤ 0.10
in ≥ 75% of populated quarters. REFUTED if pooled R²_1h ≥ 0.35 **or** R² ≥ 0.35 in ≥ 50% of quarters.
INCONCLUSIVE otherwise, including if the Pearson and rank readings straddle a threshold.

**Bias stated before the result:** top traders are *inside* R's own account population, so their moves push
R and T_c together **by construction**. The test is therefore biased **toward refutation**, and the rule
file said in advance that a high R² "is partly mechanical and must be read with the slope."

## Numbers, era by era first (1h, the decision window)

| quarter | slice | n | R² | rank twin | β(x~y) |
|---|---|---|---|---|---|
| 2020Q3 | EXP | 719 | 0.8071 | 0.8113 | +0.809 |
| 2020Q4 | CONF | 2,204 | 0.7571 | 0.7519 | +0.916 |
| 2021Q1 | EXP | 2,145 | 0.6392 | 0.6575 | +0.890 |
| 2021Q2 | CONF | 2,158 | 0.6429 | 0.6727 | +1.007 |
| 2021Q3 | EXP | 2,204 | 0.6921 | 0.7162 | +0.973 |
| 2021Q4 | CONF | 2,169 | 0.6487 | 0.6807 | +0.899 |
| 2022Q1 | EXP | 23 | *not populated* | | |
| 2022Q2 | CONF | 672 | 0.7740 | 0.7822 | +1.075 |
| 2022Q3 | EXP | 0 | *not populated* | | |
| 2022Q4 | CONF | 415 | 0.4574 | 0.5766 | +0.639 |
| 2023Q1 | EXP | 1,872 | 0.5011 | 0.5600 | +0.831 |

**Decay-first reading.** R² is **≥ 0.35 in 9 of 9 populated quarters** and the slope is **positive in all
nine**. It neither decays to nothing nor alternates: it weakens somewhat over time (the two most recent
populated quarters, 2022Q4 0.457 and 2023Q1 0.501, are the lowest) but never comes within a factor of
four of the SUPPORTED band. The co-movement is present in every era, EXPLORE and CONFIRM alike.

**Pooled, full sweep (every k reported, none selected, k = 1h the only decision window):**

| k | n | R² | rank twin | Pearson | β(x~y) |
|---|---|---|---|---|---|
| 5m | 174,716 | 0.6117 | 0.6727 | +0.782 | +0.991 |
| **1h** | **14,558** | **0.6590** | **0.6794** | **+0.812** | **+0.943** |
| 4h | 3,640 | 0.7174 | 0.6764 | +0.847 | +0.929 |
| 24h | 532 | 0.8516 | 0.8010 | +0.923 | +0.958 |

**Parameters.** k was swept over four values as a census of a structural relationship. It never feeds a
signal, a position or a forward return, so nothing exists for a point-in-time rule to optimise. I claim
no PIT rule, show no chosen-value series, and take **no headline from the best k** — the verdict uses the
pre-fixed k = 1h.

**Staleness / coverage guards.** Exactly-zero changes are ≤ 0.20% on both legs at every k, so no window is
stale and the R² is not mechanically depressed. T_c is present on 175,194 of R's 261,580 usable stamps
(66.98%) — the 2022 source blackout (cell_05) — giving 14,581 paired hours, consistent with cell_07's
14,620 G hours.

## Verdict: **D5 REFUTED** — pooled R²_1h 0.6590 ≥ 0.35, and R² ≥ 0.35 in 9/9 = 100% of populated quarters

**This was decisively against my stated prior.** `cell_12_rule.md` put SUPPORTED at 75%, REFUTED at 5%,
and expected R² ≈ 0.02 by analogy with cell_07. The measured value is **thirty times** that. I record the
refutation as it stands: **only 34.1% of R's hour-to-hour variation is not shared with the top-trader
account leg**, and the slope is near one-for-one (+0.943).

## Where the data actually points — the two top-trader columns are different animals

The context statistics, which carry no verdict weight, explain the surprise and are the most useful thing
this cell produced:

| | `count_toptrader_ls` (T_c) | `sum_toptrader_ls` (T_s) |
|---|---|---|
| what it is | top traders, counted in **accounts** | top traders, weighted by **position value** |
| numerically equal to the other on | **0.0000%** of 175,194 shared stamps | — |
| level correlation between the two | Pearson **+0.2487**, Spearman +0.2710 | |
| relation to Δlog R at 1h | **+0.812** (R² **0.6590**) | **−0.222** (R² **0.0287**, cell_07) |

They are **genuinely distinct series**, not duplicates, and they point in **opposite directions**. The
top traders' *account* ratio moves almost one-for-one **with** the crowd; their *position-value* ratio
moves **against** it. So in this dataset the whole "smart money versus crowd" opposition lives in the
**count-versus-notional weighting**, not in the split between the two populations.

**Two readings of the refutation, both stated.**
1. **Mechanical.** Top traders are a subset of R's own accounts, so some shared movement is arithmetic.
   This was pre-declared as biasing the test toward refutation.
2. **Substantive, and not explained away by (1).** A slope of **+0.94** is near one-for-one: the
   highest-margin-balance accounts are not merely *included* in the crowd's direction, they move in
   **the same direction by nearly the same amount**. Inclusion alone would attenuate a distinct
   top-trader signal toward the crowd; it would not make the two legs near-parallel. H2's premise that R
   isolates "small, leveraged, uninformed position-takers" is not supported by the account-counted data.

## What this means for later sub-claims

- **H2's identity premise now joins its mechanism legs.** D6 (concession) and D4 (liquidity demand) were
  already refuted; D5 says the movers are not a distinct small-account population either. D12 still runs
  under the explorer rule, but a D12 effect can be credited neither to Kang-Rouwenhorst-Tang nor to "the
  crowd" as a distinct group.
- **D11 must be widened, and this is a change to how it is run.** D11 was written to control for "Δlog T"
  on the strength of cell_07's −0.22 — which was **T_s**. There are two different T legs with opposite
  signs, so D11 must control for **both** T_c and T_s. Recorded here; D11's rule file will say so.
- **H1's C10 is now its decisive row.** C10 asks whether the gap G is "a count-vs-notional weighting
  artifact" and proposes rebuilding it as G_cc = log R − log T_c. D5 has effectively pre-answered much of
  it: since Δlog R and Δlog T_c are +0.81 correlated with slope ≈ 0.94, G_cc's *changes* largely cancel.
  From this cell's own printed slopes (β_xy 0.9432, β_yx 0.6987, r 0.8118), Var(ΔG_cc)/Var(Δlog R) ≈
  **0.34** — a derivation from the printed numbers, not a separate measurement. **H1 must not be resumed
  before C10 is run.**
- **Running order unchanged:** D12 is next, per PLAN.md.

## Effect on the ledger

`cell_12_rule.md` pre-committed **REFUTED → H2 LR 0.55** (tier 1). Odds 0.440 × 0.55 = 0.242, so
**H2 moves 0.31 → 0.19.**

**Cross-move to H1, stated and deliberately NOT applied.** D5's finding is prima facie adverse to H1,
whose gap is built on the T_s leg whose distinctness this cell has re-framed. No D5→H1 likelihood ratio
was pre-committed, and picking one now would be a post-hoc choice. Had I applied one it would have been
roughly LR 0.6, taking H1 from 0.49 to about 0.37. **H1 stays at 0.49 pending C10**, which is flagged in
`BELIEFS.md` as its decisive row. This follows the precedent set for D4→H1 in cell_11.

**No cross-move to H3 either.** H3 is built on **T_s**, the leg D5 did *not* find to co-move with R, so
"H2 collapses toward H3" — the wording in PLAN.md's D5 row — is **too loose**: H2 collapses toward the
*count*-weighted top-trader leg, which is not H3's quantity. Recorded rather than applied.

## Observations recorded, not chased (future-hunt candidates)

- The two top-trader columns are distinct series with **opposite-signed** relations to R (+0.81 vs −0.22).
  Slice of birth: FULL-TRAIN descriptive, no forward return.
- Co-movement **strengthens with window length** (0.61 at 5m → 0.85 at 24h) — the two account ratios
  agree more about the day than about the minute.
- The co-movement is **weakest in the two most recent populated quarters** (0.457, 0.501 vs 0.64–0.81
  earlier). A drift in how the top-trader tier is populated or defined. Not chased.
- **Census discrepancy, flagged not chased:** this cell counts 261,580 usable R stamps under its
  pre-committed filter (on exact 5-min grid, R > 0, de-duplicated) against cell_01's 267,339 non-null.
  It cannot affect D5, whose pairs require exact-grid stamps on both legs by construction and whose 1h
  count matches cell_07's G hours to within 39 pairs. Worth a check before any cell relies on R's
  absolute census.

## Fixed this invocation

Nothing broken was found. One pre-emptive edit **before** the run: panel 3's title asserted "both readings
sit far below the 0.10 line at every window", which would have been an un-verified claim — it was changed
to report the computed maximum instead. No rule file was touched. The cell ran first time and was not
re-run.

## Holdout

Nothing after 2023-03-19 was loaded, sliced, counted or read. The cell opens **one** file, slices to the
TRAIN bound at read, and asserts the bound in-cell. **No price column and no forward return anywhere.**
No off-limits path was opened, listed or grepped.

## Files

- Rule (written first, never edited): `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_12_rule.md`
- Cell: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\cell_12.py`
- Plot: `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\plots\cell_12_d5_r_is_not_the_top_traders.png`
- Logs: `ACCESS_LOG.md` (2 rows: one schema pre-probe, one load), `ATTEMPTS.md` (#22), `PLAN.md` (D5 status, carry-forward), `BELIEFS.md` (e12, H2 0.31 → 0.19)

**HALT after cell 12.** D12 not started.
