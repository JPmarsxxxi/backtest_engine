# cell_10 — pre-committed decision rule (H2 sub-claim D6)

**Written BEFORE cell_10.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**D6 (side bet, floor row 6)** — *The accounts that move R pay a concession when they enter: when R
(`count_long_short_ratio`) rises, the perp price rises over the same window.* Tested at the claim's own
window (24h) and at 1h.

## What dies if it fails

The mechanism's first leg. H2 says a rise in R is liquidity demand that the suppliers absorb and are paid
for by a partial reversal. A reversal needs something to reverse: a price move in the direction of the
demand, over the same window. If R rises while price **falls** over the same window, there is no
concession to recover. The default reading then becomes dip-buying (R rises because price fell) or
liquidation mechanics, and D7 has to carry the claim against that reading. **The effect (D12) is NOT
killed**: it still runs (explorer rule). But a D12 result could then not be credited to the
liquidity-provision story.

The positive sign is **necessary, not sufficient**: short liquidations in a rally also raise R and also
give a positive same-window co-movement (PLAN.md D6 row). A pass therefore does not prove the concession.

## Test — named, and where it comes from

**Spearman rank correlation of contemporaneous changes**, ρ_k = Spearman(x_k(t), r_k(t)), re-estimated
on a fixed calendar-quarter grid.

- Skill-14c menu row: **"The RELATIONSHIP between X and Y is stable / drifts over time → rolling-window
  regression of the coefficient itself"**. It is implemented, as in cell_07, as the coefficient re-estimated
  on non-overlapping calendar quarters, so each quarter is an independent read and the grid cannot be tuned.
- Changes, not levels (14c standing caution "run them on returns, not levels").
- The same-window return is a **trailing** quantity at t, not a forward label. This is a
  predictor-versus-predictor relation (`x101_SPLITS.md` rule 5), so it runs on **all of TRAIN** where R
  exists (the PLAN.md "desc" slice). No forward return is computed anywhere in this cell.

## Data and what each column IS

- `data/btcusdt_metrics_5m.parquet`: Binance USD-M futures BTCUSDT PERP positioning archive. Column read:
  `t` and `count_long_short_ratio` (R, the all-account long/short **account** ratio, a 5-min snapshot;
  cell_08: its window closes at the stamp and it is knowable at t). **The file's `o,h,l,c` are NOT read**
  (cell_08 trap: `c` = P(t+5m)).
- `data/binance_btcusdtperp_5m.parquet`: BTCUSDT PERP 5-min klines. `close` is a **TRADE PRINT** (no
  quote inside TRAIN; D3 INCONCLUSIVE, trade prints allowed with a caveat), knowable at close_time.
  P(u) = close of the bar that ends at u (open time u − 5m). Columns read: `t`, `t_close`, `close`.
- TRAIN only, sliced at read to ≤ 2023-03-19 23:59:59 and asserted.

## Definitions fixed here

- x_k(t) = log R(t) − log R(t − k); r_k(t) = log P(t) − log P(t − k), in bp for display.
- Both endpoints must be exact 5-min stamps with R > 0 present; a pair with a missing endpoint is dropped,
  never bridged.
- Non-overlapping pairs: t on the UTC grid anchored at 00:00, every k. The anchor is fixed here and not
  varied.
- **k ∈ {1h, 4h, 24h}.** The decision uses **1h and 24h** (fixed in PLAN.md before this file). 4h is a
  census, printed with no verdict weight.
- Quarter = calendar quarter of t. Sample runs 2020-09-01 → 2023-03-19, which gives 11 quarters (2020Q3 is
  September only). **Populated** means at least 300 pairs at 1h, 75 at 4h, or 30 at 24h.
- Pooled ρ_k = Spearman over all non-overlapping pairs in populated quarters, with a naive 95% CI from the
  Fisher z (pairs are non-overlapping, so the naive n is honest). f_k = the share of populated quarters
  with ρ_{q,k} > 0.

## Decision rule (decay-first: the quarter table is printed before any pooled number)

- **SUPPORTED** if, at **both** k = 1h and k = 24h: pooled ρ_k ≥ +0.05 **and** its 95% CI excludes 0
  **and** f_k ≥ 0.75.
- **REFUTED** if, at **either** k = 1h or k = 24h: (pooled ρ_k ≤ −0.05 **and** its 95% CI excludes 0)
  **or** f_k ≤ 0.25.
- **INCONCLUSIVE** otherwise. That covers pooled |ρ| < 0.05, a CI straddling 0, quarter signs mixed
  between 25% and 75%, and one k positive while the other is near zero. The verdict is also **withheld
  (INCONCLUSIVE)** if fewer than 3 quarters are populated at either decision k.

SUPPORTED needs both k positive and REFUTED needs one k negative, so the two cannot both fire. If one k
passes at SUPPORTED level and the other trips REFUTED, the verdict is **REFUTED** and the split is
reported plainly.

**Decay-first reading (reported, not a verdict input):** the quarter sequence at 24h is read for
monotone decay or on/off alternation and described in words, before the pooled number is quoted.

## Parameters — the four required items

1. **Full sweep:** every k in {1h, 4h, 24h} × every quarter, plus the pooled row, is printed.
2. **PIT selection mechanism: NOT constructible, and none is claimed.** k never enters a signal, a position
   or a forward return here. This is a census of a contemporaneous relationship with no objective for a
   selector to optimise. The decision k's were fixed in PLAN.md before this file.
3. So there is **no chosen-value series.**
4. So there is **no headline from a best k.** The verdict uses the pre-fixed pair (1h, 24h) under the
   both/either logic above.

## Context (printed, no verdict weight)

- **Concession size:** mean same-window r_24h (bp) by x_24h quintile (pooled edges), and top minus bottom.
  D17 will need a concession size, but it recomputes on EXPLORE itself; this number is descriptive only.
- Pooled ρ_k on EXPLORE quarters only and on CONFIRM quarters only (context; no forward return, so this
  spends no CONFIRM look).
- cell_08's 5-min in-window ρ = +0.301 (EXPLORE, already logged) is quoted next to the 1h and 24h values,
  giving the time-scale profile 5m → 1h → 4h → 24h.

## What the verdict does to the ledger (pre-committed planning LRs, tier 1)

- SUPPORTED → H2 LR **1.15** (the mechanism's footprint is present; not sufficient).
- REFUTED → H2 LR **0.80** (the stated mechanism has no concession to recover; the effect is still possible
  under another reason, so the LR is mild).
- INCONCLUSIVE → LR **1.0**.

And downstream:
- SUPPORTED → D7 must defeat price reversal of a demand-driven move; D17 compares the reversal with this
  concession.
- REFUTED → D7's default reading is dip-buying or liquidation; any D12 effect is recorded as lacking this
  mechanism's footprint, and a redirect (if any) is a NEW sub-claim with its own rule file.
- INCONCLUSIVE → D17 carries the open question.

## Look count

**+1 descriptive cell on all TRAIN (R era); 0 forward-return looks; 0 CONFIRM looks.** Only contemporaneous
changes are correlated.

## What I expect

A split is my guess. cell_08 found +0.30 inside 5 minutes, but R also rises 10–30 minutes after price
**fell** (ρ −0.06 to −0.12 at k = −2..−6). Over a day the dip-buying response may dominate. Rough odds:
REFUTED (at 24h) 40%, SUPPORTED 35%, INCONCLUSIVE 25%.
