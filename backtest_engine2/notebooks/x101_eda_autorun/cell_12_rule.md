# cell_12 — pre-committed decision rule (H2 sub-claim D5)

**Written BEFORE cell_12.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**D5 (assumption, floor row 2)** — *The accounts that move R (`count_long_short_ratio`) are **not** the
top traders.* Falsified, per PLAN.md's D5 row, by the **R² of Δlog R on Δlog `count_toptrader_long_short_ratio`
at 1h**, on the hours where the top-trader column exists.

## What dies if it fails

H2's claim names its movers: *"small, leveraged, uninformed position-takers."* R is an **all-account**
ratio, and Binance's top-trader tier is a **subset of those same accounts** — so if the top-trader leg
explains most of R's hour-to-hour variation, R is not a small-account series at all. It is a
top-trader series wearing a crowd label, and H2 collapses toward **H3** (follow the top traders, P 0.33),
with the sign depending on the slope.

This is an **identity** row, not an effect row. It asks *whose* accounts move R; it does not ask what
they do (D4, refuted) or what follows (D12). **D5 cannot kill D12** — a refutation would relabel the
predictor, not remove it.

**Direction of the mechanical bias, stated before the result.** Top traders are *inside* R's own
population (Binance describes the tier as the highest-margin-balance accounts; the exact share is not
verified here and is not needed). Their moves therefore push R and T together **by construction**. The
test is consequently biased **toward refutation**: a low R² found despite that push is conservative
evidence for the sub-claim, and a high R² is partly mechanical and must be read with the slope.

## Test — named, and where it comes from

**Coefficient of determination R² of a univariate OLS with intercept**, x_k regressed on y_k,
re-estimated on a fixed calendar-quarter grid. For a univariate OLS this equals the squared Pearson
correlation, which is how the cell computes it.

- Skill-14c menu row: **"The RELATIONSHIP between X and Y is stable / drifts over time → rolling-window
  regression of the coefficient itself"** — implemented as in cells 07, 10 and 11, with the regression
  re-estimated on **non-overlapping calendar quarters** rather than a rolling window, so each quarter is
  an independent read and the grid cannot be tuned. The decay-first gate reads that table before any
  pooled number.
- **R² rather than the correlation itself** is the variance-share reading of that same regression, and
  it is what PLAN.md's D5 row names. *Which claim it tests:* "how much of R's movement is the top
  traders' movement" is a share-of-variance question, and R² is that share; the bare correlation would
  not answer it.
- Changes, not levels — 14c's standing caution *"run them on returns, not levels"*. cell_07 showed the
  two legs' **levels** slowly co-drift (BTC +0.78 in 2020, negative from 2021Q4) while their **changes**
  oppose in every quarter, so a level R² here would measure co-drift, not shared movement.
- Both quantities are trailing at t. Predictor-versus-predictor (`x101_SPLITS.md` rule 5), so it runs on
  the **desc** slice — all TRAIN where both columns exist. **No forward return anywhere in this cell.**

### Engine primitives — gap declared

The engine package (`C:\Users\User\backtest_engine\backtest\`, one level above `backtest_engine2`)
ships **no** general regression, R², or rank-correlation primitive. The only correlation code is
`alpha_pipeline/alpha_correlation.py` (`_pnl_corr`, `_pos_corr`) — Stage 9, correlating a **new alpha's
PnL or positions against the winners pool**, which is not a statistical relation between two raw data
columns — and `simulation/validator.py`'s internal `_ljung_box_r2_pvalue` / `_corr_frobenius_ratio`,
which validate synthetic paths. Local `data_hygiene.py` offers only `load_mid_panel`,
`roll_effective_spread`, `gross_tripwire`, `spread_by_hour`. Three options: (1) use the closest
existing primitive, (2) extend the engine separately, (3) drop the sub-claim. **Option (1) is taken:**
`scipy.stats.pearsonr` / `spearmanr` and `numpy`, exactly as cells 07/09/10/11 used. A squared Pearson
correlation is not a methodology fork — there is no engine version of it to fork.

I also checked **skill 21 (correlation)** before writing this cell, since the subject is a correlation:
it governs **Stage 9 alpha-vs-pool** correlation and its 0.7/0.3 thresholds are about duplicate alphas.
It does **not** govern an EDA relation between two predictor columns, so its thresholds are not used here.

## Data and what each column IS

`data/btcusdt_metrics_5m.parquet` — Binance USD-M futures BTCUSDT **PERP** positioning archive, 5-min
snapshots. Columns read:

| column | what it IS | knowable |
|---|---|---|
| `count_long_short_ratio` (**R**) | long/short ratio across **all accounts**, counted in **accounts** | at its stamp (cell_08 measured the window closes at `create_time`) |
| `count_toptrader_long_short_ratio` (**T_c**) | the same ratio among **top traders**, counted in **accounts** — the leg D5 names, directly comparable to R because both count accounts | at its stamp |
| `sum_toptrader_long_short_ratio` (**T_s**) | top traders' ratio weighted by **position value**, not accounts — the leg cell_07 used. Read for **context only** | at its stamp |

**No price column is read.** The file's `o,h,l,c,v,n,tbv` are **NOT** touched (cell_08 trap: its `c` =
P(t+5m), a 5-min look-ahead). No perp kline file is opened; this cell needs no price at all.
TRAIN only, sliced at read to ≤ 2023-03-19 23:59:59 and asserted in-cell.

**Coverage scope, stated before the result.** T_c is blank across most of 2022 (cell_05: 2022 is 12.73%
present at source — Binance's own defect, not our puller's). So D5 runs on the **G hours**, which
cell_04 established are a **state-biased sample** (C19 REFUTED: 59.5% of usable hours are 2021, and
2022's bear market is largely absent). D5's verdict therefore carries C19's scope caveat, exactly as
D11 does. This is a limit on generality, not a reason to withhold.

## Definitions fixed here

- x_k(t) = log R(t) − log R(t − k); y_k(t) = log T_c(t) − log T_c(t − k), over the **same** window k.
- Both endpoints of **both** legs must be present, positive, and on the exact 5-min stamp grid. A pair
  with any missing endpoint is dropped, **never bridged or interpolated**.
- Non-overlapping pairs on the UTC grid anchored at **00:00**, every k (same anchor as cells 10 and 11;
  fixed here and not varied).
- **R²_{q,k}** = squared Pearson correlation of (x_k, y_k) within calendar quarter q. **Pooled R²_k** =
  squared Pearson over all pairs in populated quarters.
- **Rank twin** ρ²_s = squared Spearman, same pairs — the heavy-tail-robust reading of the same share.
- **β_k** = OLS slope of x on y (sign only matters, for interpretation).
- Quarter = calendar quarter of t. **Populated** = at least 3,000 pairs at 5m, **300 at 1h**, 75 at 4h,
  30 at 24h (thresholds mirror cell_11).
- **k ∈ {5m, 1h, 4h, 24h}.** The decision uses **1h alone**, fixed in PLAN.md's D5 row before this file
  existed. The other three are a census, printed with no verdict weight.

## Decision rule (decay-first: the quarter table is printed before any pooled number)

Let P = pooled R²_1h, S = pooled rank twin ρ²_s at 1h, and f_hi = share of populated 1h quarters with
R²_{q,1h} ≥ 0.35.

- **SUPPORTED** if **P ≤ 0.10** *and* **S ≤ 0.10** *and* R²_{q,1h} ≤ 0.10 in **≥ 75%** of populated quarters.
- **REFUTED** if **P ≥ 0.35** *or* **f_hi ≥ 0.50**.
- **INCONCLUSIVE** otherwise — including the case where P and S fall on **opposite sides** of either
  threshold (heavy tails then decide the answer, and I will not pick the reading that suits me).
  Also **withheld (INCONCLUSIVE)** if fewer than 3 quarters are populated at 1h.

**Why 0.10 and 0.35.** 0.10 means at least 90% of R's hour-to-hour variation is *not* the top-trader
leg — comfortably a distinct population. 0.35 would mean the top-trader leg is a dominant driver of R,
which is what "R is really a top-trader series" has to look like. The band between them is genuinely
ambiguous and is left as INCONCLUSIVE rather than forced.

**Slope is interpretation, not verdict.** A high R² with a **positive** β means R echoes the top
traders; a high R² with a **negative** β means R is their mirror. Either way R carries little
independent information and D5 is refuted — which is why the verdict statistic is R², unsigned, as
PLAN.md specifies. β is printed to say *which* of the two a refutation would be.

## Parameters — the four required items

1. **Full sweep:** every k ∈ {5m, 1h, 4h, 24h} × every quarter, plus the pooled row, is printed.
2. **PIT selection mechanism: NOT constructible, and none is claimed.** k never enters a signal, a
   position or a forward return in this cell. This is a census of a contemporaneous relationship with
   no objective a selector could optimise. The decision k (1h) was fixed in PLAN.md before this file.
3. So there is **no chosen-value series.**
4. So there is **no headline from a best k.** The verdict uses the pre-fixed k = 1h.

## Context (printed, explicitly NO verdict weight)

- **Is T_c a distinct series from T_s?** Pearson and Spearman of (T_c, T_s) in **levels** and in **1h
  changes**, plus the share of stamps where they are numerically equal. cell_05 noted the two
  top-trader columns track each other closely in *coverage*; whether their **values** coincide has not
  been measured in this run. This decides whether cell_07's −0.222 (measured on T_s) transfers to T_c,
  and it is the reason the cell reads T_s at all.
- **Comparability with cell_07:** Spearman(x_1h, y_1h) on T_c, next to cell_07's −0.222 on T_s.
- **Reverse R²** (T_c's variation explained by R) — the same share read the other way.
- **Staleness guard:** share of exactly-zero changes on each leg at each k (cell_07 found ≤ 0.18% on
  R and T_s; if T_c is materially staler, its R² is mechanically depressed and that must be visible).
- **β and its sign** per quarter and pooled.

## What the verdict does to the ledger (pre-committed planning LRs, tier 1)

- **SUPPORTED → H2 LR 1.10.** Mild by design: it closes the "R is really H3" route and protects the
  claim's identity, but it says nothing about whether the effect exists. With both mechanism legs (D4,
  D6) already refuted, confirming *whose* accounts these are cannot rescue the stated reason.
- **REFUTED → H2 LR 0.55.** H2 would collapse toward H3, and H2's distinctness from H3 — the thing that
  earned it its own ledger entry — would be gone.
- **INCONCLUSIVE → LR 1.0.**

## Look count

**+1 descriptive cell on the G hours (all TRAIN, both slices); 0 forward-return looks; 0 CONFIRM
looks.** Only contemporaneous changes of two predictor columns are correlated.

## What I expect

cell_07 measured Pearson(Δ_1h log R, Δ_1h log **T_s**) = −0.135, so R² on the *sum* leg is about
**0.018** — far inside SUPPORTED. The open question is the leg D5 actually names: **T_c counts
accounts**, exactly as R does, so it may couple to R more tightly than the position-value-weighted T_s
does, since both are driven by the same account-population arithmetic. If T_c and T_s turn out to be
near-identical columns, this is close to a re-reading of cell_07 and should land near 0.02. Rough odds:
**SUPPORTED 75%, INCONCLUSIVE 20%, REFUTED 5%.**
