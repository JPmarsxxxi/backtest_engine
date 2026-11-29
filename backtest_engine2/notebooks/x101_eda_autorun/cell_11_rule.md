# cell_11 — pre-committed decision rule (H2 sub-claim D4)

**Written BEFORE cell_11.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**D4 (assumption, floor row 2)** — *A rise in R (`count_long_short_ratio`) is **liquidity demand**: it
comes with net **taker** (aggressive) buying over the same window.* Tested at the claim's own window
(24h) and at 1h.

## What dies if it fails

The second leg of H2's stated reason. H2 says the accounts that move R are *position-takers whose
position changes are liquidity demand*, absorbed by suppliers who are paid by a partial reversal.
"Liquidity demand" has a measurable footprint: the demanders cross the spread, so their buying shows
up as **taker buy volume**. If R rises while the aggressive flow is net **selling** over the same
window, the R accounts are not the demanders in that window — they are on the passive side, or they
are a small enough share of volume that the aggregate flow is driven by someone else. The
"liquidity demand" wording in the claim would then be unsupported and any D12 effect would need a
different reason.

D6 is already REFUTED (`cell_10_report.md`): over 24h, R rises when price **falls**. D4 is the
independent flow-side read of the same window. The two together decide which story D7 must defeat:
- R up + net taker **buying** + price down → the R accounts buy aggressively into a fall (dip-buying
  that pays the spread) — still liquidity demand, but demanded in the *opposite* direction to the
  price move, which is not what H2's concession-then-reversal describes.
- R up + net taker **selling** → the aggressive flow is not the R accounts at all.

**D4 does not kill the effect row.** D12 still runs (explorer rule). D4 decides whether a D12 result
may be credited to the liquidity-demand mechanism.

## Test — named, and where it comes from

**Spearman rank correlation of contemporaneous changes**, ρ_k = Spearman(x_k(t), imb_k(t)),
re-estimated on a fixed calendar-quarter grid.

- Skill-14c menu row: **"The RELATIONSHIP between X and Y is stable / drifts over time → rolling-window
  regression of the coefficient itself"**, implemented as in cells 07 and 10 — the coefficient
  re-estimated on **non-overlapping calendar quarters**, so each quarter is an independent read and the
  grid cannot be tuned. The decay-first gate reads that table before any pooled number.
- Rank (not Pearson), because both x and imb are heavy-tailed; 14c standing caution "run them on
  returns/changes, not levels" is met — x is a log change and imb is a normalised flow share, neither
  is a level.
- Both quantities are **trailing** at t. This is a predictor-versus-predictor relation
  (`x101_SPLITS.md` rule 5), so it runs on **all of TRAIN** where R exists (PLAN.md "desc" slice).
  **No forward return is computed anywhere in this cell.**

### Engine primitives — gap declared

The engine ships **no** taker-imbalance or order-flow primitive (`backtest/` — no match for
imbalance/taker/aggressor/signed-flow) and **no** rank-correlation or IC primitive (no match for
spearman/ic/rank_corr); local `data_hygiene.py` offers only `load_mid_panel`,
`roll_effective_spread`, `gross_tripwire`, `spread_by_hour`. Three options: (1) use the closest
existing primitive, (2) extend the engine separately, (3) drop the sub-claim. **Option (1) is taken**:
`scipy.stats.spearmanr`, exactly as cells 07/09/10 used it, and the imbalance is plain arithmetic on
two columns the **exchange itself labels** — it is not a primitive being forked.

## Data and what each column IS

- `data/btcusdt_metrics_5m.parquet`: Binance USD-M futures BTCUSDT **PERP** positioning archive.
  Columns read: `t`, `count_long_short_ratio` (R = all-account long/short **account** ratio, a 5-min
  snapshot; cell_08 measured that its window **closes at the stamp**, so it is knowable at t).
  **The file's `o,h,l,c,v,n,tbv` are NOT read** (cell_08 trap: its `c` = P(t+5m), a 5-min look-ahead).
- `data/binance_btcusdtperp_5m.parquet`: BTCUSDT **PERP** 5-min klines. Columns read `t`, `t_close`,
  `close`, `volume`, `taker_buy_base`.
  - `taker_buy_base` = base-asset volume of trades in the bar where the **buyer was the aggressor**.
    This is **Binance's own aggressor label**, carried in the kline schema (verified column mapping,
    cell_06) — no Lee-Ready or tick-rule inference is involved, which is why this is preferred over
    re-deriving signed flow from aggTrades.
  - `volume` = total base-asset volume of the bar. So taker sell volume = `volume − taker_buy_base`.
  - `close` is a **TRADE PRINT** (there is no quote for BTC inside TRAIN; D3 INCONCLUSIVE, trade
    prints allowed with the straddle recorded as a caveat). Used **only** for the trailing same-window
    return in the context/partial statistics, never for a forward return.
  - A bar is knowable at `close_time`; P(u) = close of the bar that ends at u.
- TRAIN only, sliced at read to ≤ 2023-03-19 23:59:59 and asserted in-cell.

## Definitions fixed here

- x_k(t) = log R(t) − log R(t − k), as in cell_10.
- **imb_k(t) = 2 · Σ`taker_buy_base` / Σ`volume` − 1**, both sums over the 5-min bars **ending in
  (t − k, t]**. Range [−1, +1]; positive = net aggressive **buying**. Computed by differencing
  cumulative sums at the two endpoints, which is exact because the perp 5m series has **zero missing
  bars** (cell_06, asserted again here).
- r_k(t) = log P(t) − log P(t − k), in bp. **Trailing**, for context only.
- Both R endpoints must be exact 5-min stamps with R > 0 present; a pair with a missing endpoint is
  dropped, **never bridged**. A window whose volume sum is 0 is dropped.
- Non-overlapping pairs: t on the UTC grid anchored at **00:00**, every k. The anchor is fixed here
  and not varied (same as cell_10).
- Quarter = calendar quarter of t; sample 2020-09-01 → 2023-03-19 = 11 quarters (2020Q3 = September
  only). **Populated** = at least 300 pairs at 1h, 75 at 4h, 30 at 24h.
- **k ∈ {1h, 4h, 24h}.** The decision uses **1h and 24h** (fixed in PLAN.md before this file). 4h is a
  census, printed with no verdict weight.
- Pooled ρ_k = Spearman over all non-overlapping pairs in populated quarters, with a naive 95% Fisher-z
  CI (pairs are non-overlapping, so the naive n is honest). f_k = share of populated quarters with
  ρ_{q,k} > 0.

## Decision rule (decay-first: the quarter table is printed before any pooled number)

- **SUPPORTED** if, at **both** k = 1h and k = 24h: pooled ρ_k ≥ **+0.05** **and** its 95% CI excludes 0
  **and** f_k ≥ **0.75**.
- **REFUTED** if, at **either** k = 1h or k = 24h: (pooled ρ_k ≤ **−0.05** **and** its 95% CI excludes 0)
  **or** f_k ≤ **0.25**.
- **INCONCLUSIVE** otherwise — pooled |ρ| < 0.05, a CI straddling 0, quarter signs mixed between 25%
  and 75%, or one k positive while the other is near zero. Also **withheld (INCONCLUSIVE)** if fewer
  than 3 quarters are populated at either decision k.

SUPPORTED needs both k positive and REFUTED needs one k negative, so the two cannot both fire. If one
k passes at SUPPORTED level while the other trips REFUTED, the verdict is **REFUTED** and the split is
reported plainly. (Same logic as cell_10, so the two mechanism rows are read on one scale.)

**Attenuation caveat, stated before the result so it cannot be used as an excuse afterwards.** The
aggregate taker imbalance nets **every** account on the venue; the accounts that move R are a subset
of unknown size. A true per-account effect is therefore **diluted toward zero** in this statistic. So
a near-zero pooled ρ is genuinely INCONCLUSIVE — it is *not* evidence for the assumption, and it is
*not* a refutation either. Only a clearly **negative** ρ refutes, because dilution cannot flip a sign,
it can only shrink one.

## Parameters — the four required items

1. **Full sweep:** every k ∈ {1h, 4h, 24h} × every quarter, plus the pooled row, is printed.
2. **PIT selection mechanism: NOT constructible, and none is claimed.** k never enters a signal, a
   position or a forward return in this cell. This is a census of a contemporaneous relationship with
   no objective for a selector to optimise. The decision pair (1h, 24h) was fixed in PLAN.md before
   this file existed.
3. So there is **no chosen-value series.**
4. So there is **no headline from a best k.** The verdict uses the pre-fixed pair under the
   both/either logic above.

## Context (printed, explicitly NO verdict weight)

- **Sanity that the flow column means anything:** pooled Spearman(imb_k, r_k) at each k. Aggressive
  buying should move price up; if this is not clearly positive, the imbalance column is not measuring
  what its name says and D4's own number cannot be read.
- **Rank-partial correlation** ρ(x_k, imb_k | r_k), off the 14c menu. *Which claim it tests:* it
  separates "aggressive buying accompanies R's rise" from "aggressive buying accompanies the price
  move that D6 showed accompanies R's rise". Computed as the Spearman correlation of the residuals of
  rank(x_k) and rank(imb_k) after each is least-squares-regressed on rank(r_k). Context only — the
  verdict uses the raw ρ that PLAN.md's D4 row names.
- Unconditional distribution of imb_k (mean, median, IQR) — is the venue's aggressive flow balanced?
- Mean imb_24h by x_24h quintile, the flow twin of cell_10's concession table.
- Pooled ρ_k on EXPLORE-only and CONFIRM-only quarters (no forward return, so this spends **no**
  CONFIRM look).

## What the verdict does to the ledger (pre-committed planning LRs, tier 1)

- SUPPORTED → H2 LR **1.20** (the liquidity-demand leg has its flow footprint).
- REFUTED → H2 LR **0.70** (with D6 already refuted, the stated mechanism loses its second leg; the
  effect could still hold for another reason, so this is not brutal).
- INCONCLUSIVE → LR **1.0**.

Downstream, either way: D7 is unchanged as the row most likely to decide H2, and D18 (new positions vs
rotations) inherits whatever D4 finds about whose flow this is.

## Look count

**+1 descriptive cell on all TRAIN (R era); 0 forward-return looks; 0 CONFIRM looks.** Only
contemporaneous/trailing quantities are correlated.

## What I expect

D6 found R rises on days price fell, and aggressive flow is strongly positively correlated with
contemporaneous return. If that channel dominates, x_24h vs imb_24h will come out **negative** — which
under this rule is REFUTED. The partial (controlling r_k) is where I expect the interesting number: it
could be positive even when the raw is negative, which would say the R accounts do buy aggressively
*relative to* the price move. Rough odds: REFUTED 45%, INCONCLUSIVE 35%, SUPPORTED 20%.
