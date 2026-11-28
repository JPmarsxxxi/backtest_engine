# cell_13 — pre-committed decision rule (H2 sub-claim D12)

**Written BEFORE cell_13.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**D12 (the effect, floor row 5)** — *lagged x has a **negative** Spearman IC with the forward
BTCUSDT-perp return at h ∈ {4, 8, 12, 24}h*, where x(t) = log R(t) − log R(t−24h) and
R = `count_long_short_ratio`.

This is **H2's central row**. Every other D-row is about whether the stated *reason* holds; this one
asks whether the predicted *thing* happens at all.

## What dies if it fails

H2's effect proposition — the thing `BELIEFS.md` scores P on — dies. The claim's three premises are
already refuted on their own pre-committed rules (D6 concession, D4 liquidity demand, D5 identity of
the movers), so D12 is the last leg standing. If D12 also fails, H2 is refuted end to end and the
hunt redirects (a redirect is a NEW claim with a NEW rule file, never a rescue of this one).

**Conversely — and this is why the cell still runs — a D12 effect would NOT restore the claim's
reason.** Under the explorer rule, a surviving effect here is a predictor in search of a mechanism:
it could be credited neither to Kang-Rouwenhorst-Tang nor to "the crowd" as a distinct population,
and it would need a **new stated reason** plus the impostor rows (D7 price, D8 vol, D9 funding/OI)
before it meant anything.

## Test — named, and where it comes from

**Spearman rank information coefficient (IC) of the lagged predictor against the forward return, at
horizons, read era by era before pooling.**

- **Skill-14c menu row, quoted:** *"X predicts forward Y → IC (Pearson/Spearman) at horizons
  τ ∈ {1, 5, 20}; lead-lag cross-correlation."* This is exactly that row's claim type — D12 says a
  predictor predicts a forward return at a stated horizon in a stated direction.
- **Spearman rather than Pearson**, as in cells 07/09/10/11: crypto forward returns are heavy-tailed
  and x is a log-ratio change with its own tails; a rank IC is the reading the rest of this run has
  used, so the numbers are comparable across cells.
- **Sign accuracy** of the claim's own directional bet (short when x > 0) is printed as
  corroboration. It is **not** the decision statistic — PLAN.md's D12 row names the IC.

### Skills read for this cell, and what governs

- **14c** governs (menu row above).
- **20-evaluate** was read: it governs Stage-8 PnL scoring (positions, cost, IR, drawdown). It does
  **not** govern this cell, and 14c is explicit that *"if you're computing PnL, you've left EDA"*.
  **No PnL, no positions, no book, no cost model is built here.** Cost enters only as the context
  line described below, and the real cost row is D22.
- **19-decay** was read: it governs Stage-7 smoothing of a finished signal. Nothing is smoothed here;
  x is the raw 24h log change the claim names.
- **06-splitters** was read for the sampling — see the primitive gap below.

### Engine primitives — gap declared

The engine package (`C:\Users\User\backtest_engine\backtest\`) ships **no IC, no rank-correlation and
no general correlation primitive**. `backtest/metrics/core.py` holds `sharpe_ratio`, `sortino_ratio`,
`calmar_ratio`, `value_at_risk`, `conditional_value_at_risk`, `modified_sharpe`, `psr`, `min_trl`,
`hit_rate`, `turnover`, `margin`, `information_ratio` and `beta` — note that `information_ratio`
there is **excess-return-over-benchmark on a PnL series**, not an information *coefficient*, and is
not a substitute. `alpha_pipeline/alpha_correlation.py` correlates a new alpha's PnL/positions against
the winners pool (Stage 9). Local `data_hygiene.py` offers only `load_mid_panel`,
`roll_effective_spread`, `gross_tripwire`, `spread_by_hour`.

Three options: (1) use the closest existing primitive, (2) extend the engine separately, (3) drop the
sub-claim. **Option (1) is taken:** `scipy.stats.spearmanr`, exactly as cells 07/09/10/11/12 used. A
rank correlation is not a methodology fork — there is no engine version of it to fork.

**Second gap, on the sampling.** `backtest/splitters/splitters.py` ships `WalkForward`
(`embargo_bars`) and `CombinatorialPurgedCV` (`purge_bars`, `embargo_pct`). Both index by **integer
bar position over one contiguous series** and neither expresses the split this run froze in
`x101_SPLITS.md` — calendar-quarter parity, a 24h embargo at each quarter **start**, and a purge of
**the horizon's own length** at each quarter end. Using CPCV would mean scoring on a *different*
split from the one declared before any forward return was measured, which `x101_SPLITS.md` forbids
revising. **Option (1) again, with the closest fit being the declared split itself:** the quarter
mask is built in-cell exactly as cells 08 and 09 built it, and is asserted to yield 6 EXPLORE
quarters. Stated here rather than taken silently.

## Data and what each column IS

| file | column | what it IS | knowable |
|---|---|---|---|
| `data/btcusdt_metrics_5m.parquet` | `count_long_short_ratio` (**R**) | long/short ratio across **all accounts**, counted in **accounts**. Not a price | at its stamp — cell_08 (D2) measured that the snapshot window **closes** at `create_time` |
| `data/binance_btcusdtperp_5m.parquet` | `close` | Binance USD-M **PERP** 5-min kline close = a **TRADE PRINT**. Not a bid, not an ask, not a mid, not indicative | at `close_time`; P(u) = close of the bar whose `close_time` is u − 1 ms, the convention cells 08/09/10/11 used |

**The metrics file's own `o,h,l,c,v,n,tbv` are NOT read** — cell_08's hygiene finding: its `c` equals
P(t+5m) on 100% of rows, a 5-minute look-ahead. Prices come only from the perp kline file.

**Mid vs trade print — the standing hygiene exception, restated.** Returns should come from the mid.
There is **no BTC bid/ask on disk intersecting TRAIN** (cell_03 audited this and found the only
quote files wholly post-TRAIN; fetching post-TRAIN quotes is forbidden). So the forward return is a
**trade-print-to-trade-print** return. D3 (cell_09) measured what that costs: the worst-case Roll
bounce share of a 4h return's variance is 0.67% pooled, but 2 of 6 quarters exceed 1% on the 1h
sampling — **INCONCLUSIVE, not clean**. Per D3's own pre-committed rule, D12 proceeds on trade prints
**with the straddle recorded as a caveat**, and D13 (the lag sweep) is the tighter test of whether
any effect found here is a print artifact.

TRAIN only, sliced at read to ≤ 2023-03-19 23:59:59 and asserted in-cell. **No label may reach past
the TRAIN bound** — enforced by the purge below, and asserted.

## Definitions fixed here

- **x(t) = log R(t) − log R(t − 24h)** on the exact 5-min stamp grid. Both endpoints must be present
  and positive; a pair with a missing endpoint is **dropped, never bridged or interpolated**. The 24h
  lookback is the claim's own and is **not swept here** — D10 is the attribution row that sweeps L.
- **Execution lag ℓ = 2 five-minute bars**, handed down by D2/cell_08 (ℓ_final 1 from 2020Q3's
  one-bar-late stamp, plus 1 bar publication allowance). Entry instant **t_e = t + 10 min**. ℓ is
  **fixed, not swept** in this cell, so it needs no PIT rule here; **D13 sweeps it** at {0,1,3,6,12}.
- **fwd_h(t) = log P(t_e + h) − log P(t_e)**, h ∈ {1, 2, 4, 8, 12, 24}h.
- **Slice: EXPLORE only** (`x101_SPLITS.md`: Q1 and Q3 of every year). CONFIRM is not opened by this
  cell; D20 is the one CONFIRM look and it comes after every EXPLORE row.
- **Embargo:** t ≥ quarter start + 24h. **Purge:** t_e + h ≤ min(quarter end, TRAIN_HI) — so a 24h
  label loses the last 24h of every quarter, horizon by horizon.
- A **feature lookback may cross a quarter boundary** (`x101_SPLITS.md`); a **label may not**.
- **Quarter** = calendar quarter of t. **Populated** = ≥ 2,000 usable pairs at that h on the primary
  sampling. Expected EXPLORE quarters: 2020Q3, 2021Q1, 2021Q3, 2022Q1, 2022Q3, 2023Q1 (asserted = 6).

### Two samplings, both reported

1. **PRIMARY (overlapping):** every usable 5-min stamp. The Spearman point estimate is unbiased under
   overlap; what overlap damages is the **standard error**, not the estimate. So the primary sampling
   gives the quarter table its power, and **no p-value or CI is claimed from it**.
2. **NON-OVERLAPPING census:** stamps on a grid of step h anchored 00:00 UTC (the anchor cells 10/11/12
   used), so labels do not overlap. Printed beside the primary at every h.

**Inference is explicitly deferred to D14** (effective n, Newey-West at lag ≥ L+h, non-overlapping
subsamples, block bootstrap). This cell decides on **size and sign consistency**, not on significance.

## Decision rule (decay-first: the quarter table is printed BEFORE any pooled number)

Let **D = {4, 8, 12, 24}h** (the claim's own band; 1h and 2h are census outside the claim).
Let **IC_h** = pooled primary-sampling Spearman over populated EXPLORE quarters.
Let **f_neg(h)** = share of populated EXPLORE quarters with IC_{q,h} < 0.
Let **IC^PIT** = the result of FOLLOWING the PIT horizon rule (defined below) — **the headline**.

- **SUPPORTED** if **all** of:
  (a) IC^PIT ≤ −0.02;
  (b) IC_h ≤ −0.02 at **≥ 3 of the 4** horizons in D;
  (c) f_neg(h) ≥ 0.75 at **every** horizon in D that satisfies (b);
  (d) the decay-first gate passes (below).
- **REFUTED** if **either**:
  (e) **no effect of the claimed size anywhere in the band** — max over h ∈ D of |IC_h| < 0.02; or
  (f) **the effect is present with the OPPOSITE sign** — IC_h ≥ +0.02 at ≥ 2 of the 4 horizons in D.
- **REFUTED by the decay-first gate**, regardless of (a)–(c), if at the horizon with the most negative
  IC_h in D the per-quarter series either
  - **alternates**: ≥ 4 sign flips across the 5 quarter-to-quarter transitions (noise); or
  - **decays monotonically**: Spearman of quarter order vs IC_{q,h} ≥ +0.80 **and** the two most
    recent populated quarters are both > −0.02 (crowded out).
- **INCONCLUSIVE** otherwise — including a sign split across the band, and a band that clears (b) but
  fails the quarter consistency in (c).

**Why ±0.02.** This is a **size** floor, not a significance floor. It is the smallest rank IC that a
downstream engine could plausibly turn into an edge surviving the known cost floor (cell_03: Binance
perp taker fee **8–10 bp round trip**, plus a spread bracket and funding). An |IC| under 0.02 at a
4–24h horizon is not worth handing to the engine whatever its t-statistic. The value is **not**
inherited from any earlier study and is not tuned: it is the same order as the ICs this run has
already measured on descriptive relations, one order below them.

## Parameters — the four required items

1. **Full sweep.** IC at **every** h ∈ {1,2,4,8,12,24} × **every** EXPLORE quarter × **both**
   samplings, plus the pooled row and sign accuracy. Every number printed, none hidden.
2. **PIT selection mechanism, stated before running.** The horizon is the only swept parameter that
   could be selected. Rule: entering EXPLORE quarter q, choose
   **h\*(q) = argmin over the full grid {1,2,4,8,12,24}h of the pooled IC computed on the EXPLORE
   quarters strictly EARLIER than q** (most negative wins, because the claim predicts a negative IC).
   Only data strictly before q enters the choice. **The first EXPLORE quarter has no earlier data, so
   it makes no PIT choice and is EXCLUDED from the followed series** — no arbitrary default horizon is
   invented to fill it.
3. **The chosen-h series** h\*(q) is printed as a series across quarters 2…6, not as one number. If it
   flips around, that is itself the finding and it is reported as such.
4. **The result of FOLLOWING the mechanism** — IC^PIT, the n-weighted pooled Spearman over quarters
   2…6 with each quarter scored at its **own** h\*(q) — **is the headline** and enters criterion (a).
   The best cell's number (the most negative IC_h anywhere in the sweep) is printed and **labelled
   CONTEXT, not a result**.

## Context (printed, explicitly NO verdict weight)

- **Sign accuracy** of the claim's contrarian bet (short when x > 0, long when x < 0) at every h.
- **Mean forward return by x quintile** at each decision horizon, in bp — the shape preview D15 will
  test properly.
- **Cost sanity (runner rule 4a), context only, D22 is the real row.** The top-minus-bottom x-quintile
  mean forward move in bp, set beside cell_03's **8–10 bp round-trip taker fee**. If the spread between
  the extreme quintiles is not at least the same order as that fee, the effect cannot pay for itself
  however clean the IC — stated now so the number is read against cost from the start.
- **Trailing-return IC** at each h: the Spearman IC of the trailing 24h perp return itself against the
  same forward returns, on the same stamps. This is the comparison D7 needs, printed here so the two
  rows can be read side by side. **It is not a control in this cell** — D7 does the residualisation.
- **The D3 straddle caveat** is restated next to the verdict.

## What the verdict does to the ledger (pre-committed planning LRs, tier 1)

H2 currently stands at **P 0.19, odds 0.242**.

- **SUPPORTED → LR 3.0** → odds 0.726 → **P ≈ 0.42**. Large, because this is the claim's own effect
  row and it is the only leg left standing. Even so it does not restore the *reason*: the ledger
  entry must record that a supported D12 is a predictor without a mechanism until D7/D8/D9 clear it.
- **REFUTED → LR 0.30** → odds 0.073 → **P ≈ 0.07**. If the effect row fails after all three premises
  have failed, H2 is done as stated.
- **INCONCLUSIVE → LR 1.0.**
- If the refutation is of the **opposite-sign** kind (f), that is additionally a **new candidate claim**
  born on EXPLORE. It is recorded in `BELIEFS.md` as an observation with its slice of birth and is
  **not chased in this run** — its confirming test would have to be on CONFIRM.

## Look count

**+1 EXPLORE forward-return cell.** 6 horizons × 2 samplings × 6 quarters, all reported; one PIT rule
followed; **0 CONFIRM looks** (CONFIRM is not opened by this cell).

## What I expect

Genuinely uncertain, and leaning against the claim. Against it: all three premises are refuted; cell_10
found x_24h is about **−0.44** rank-correlated with the **trailing** 24h return, so x is largely a
slow-moving mirror of the past day's price move, and cell_09 found unconditional hourly **reversal** in
2 of 6 quarters — meaning a negative forward IC could appear here for reasons that have nothing to do
with positioning, which is exactly what D7 exists to catch. For it: the account ratio is a real
position series, the stamp is clean (D2), and contrarian readings of retail L/S are widely claimed.

**Rough odds, stated before running: SUPPORTED 20%, INCONCLUSIVE 30%, REFUTED 50%** — and within the
REFUTED half I think the null branch (e) is more likely than the opposite-sign branch (f).
