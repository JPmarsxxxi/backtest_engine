# cell_09 — pre-committed decision rule (H2 sub-claim D3)

**Written BEFORE cell_09.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**D3** — *Binance BTCUSDT-perp trade-print closes are a usable proxy for mid returns at 1–24h: the
bid-ask bounce embedded in them is a negligible share of the variance of a return at the claim's
horizons.*

## What dies if it fails

Not the claim. The effect rows do. D12–D19 measure forward returns on trade prints because no BTC quote
exists inside TRAIN (cell_03). If the bounce is a material share of a 4h return's variance, those rows
would need a mid we do not have, and they are **blocked** (PLAN.md D3 row). A refutation is recorded
plainly, and where the bounce lives (which quarter, which sampling) is described.

## Tests — named, and where they come from

1. **PRIMARY: Roll (1984) effective half-spread**, via the engine primitive
   `data_hygiene.roll_effective_spread(price)` → c = √(−cov(Δp_t, Δp_{t−1})), in bp of price; NaN when the
   serial covariance is ≥ 0 (no detectable bounce).
   - Source: `finding-alphas/data-hygiene.md` standing rule 5 ("Unknown/one-sided series → run the Roll
     check to size the embedded spread before trusting fine-scale patterns") and PROTOCOL §6.
   - Skill-14c menu: no row covers "is this price a clean proxy". This is an **off-menu tool, and it
     tests D3 directly**: under Roll's model p = m + c·b, the only thing separating a print return from a
     mid return is the bounce term c(b_end − b_start), whose variance is 2c² for a return of **any**
     length. Sizing c sizes the gap between our proxy and the mid.
   - **Not re-implemented.** The engine also ships `backtest.costs.spread_source.estimate(method="roll")`.
     That is the rolling **cost** estimator of 04-costs §4b. It is not used here, because D3 prices no
     cost (see "04-costs §4b" below).
2. **CONTEXT (no verdict weight): Spearman ACF of 5-minute perp returns at lags 1, 2, 3**, per quarter.
   Skill-14c menu row **"X has long memory / momentum → ACF/PACF"**. Roll's bounce acts at lag 1 only, so
   negative autocorrelation at lags 2–3 is price dynamics, not bounce.

## Data and what each column IS

- `data/binance_btcusdtperp_1m.parquet` (banked in cell_06): Binance USD-M futures **BTCUSDT PERPETUAL**
  1-minute klines. `close` is a **TRADE PRINT** (the last trade in the minute), not a quote and not a
  mid. It is knowable at `close_time` (= bar end − 1 ms). P(u) = close of the bar that ends at u.
  Columns read: `t`, `t_close`, `close`. TRAIN only, sliced at read to ≤ 2023-03-19 23:59:59.
- No bid, ask or mid is read, because none exists for BTC inside TRAIN (cell_03 audit).
- Price grid: the perp tick is 0.01 until 2022-02-16 and 0.1 from then on (cell_06). The per-quarter
  table carries this era change; 2022Q1 straddles it and is also reported split at 2022-02-16 as
  context.

## Sample (x101_SPLITS.md)

- **EXPLORE quarters where D12 will actually run**, i.e. the 6 quarters in which R exists: 2020Q3,
  2021Q1, 2021Q3, 2022Q1, 2022Q3, 2023Q1. (Perp prices also exist for 2020Q1, but D12 has no predictor
  there, so 2020Q1 is not D12's sample and is not used.)
- Window per quarter: W_q = [max(quarter start + 24h, 2020-09-01 00:00), min(quarter end, 2023-03-19
  23:59:59)]. The embargo applies. Every return is computed with both endpoints inside W_q.
- This cell measures **unconditional** return autocovariances and variances. No predictor enters, so
  no forward return is conditioned on anything.
- **Quarters are never concatenated into one price series.** A diff across a quarter junction would be
  a months-long return that swamps every autocovariance. Pooled numbers are aggregations of the
  per-quarter outputs (below).

## Definitions fixed here

- Samplings s ∈ {1m, 5m, 1h}: P taken at every s-grid instant inside W_q (5m and 1h grid instants are
  1-minute bar ends, so P at a 5m instant is the last print in that 5-minute bar).
- c_{q,s} = `roll_effective_spread(P_s restricted to W_q)`, in bp. **NaN is recorded as "no detectable
  bounce" and enters every aggregation as 0.**
- Worst case c^wc_q = max_s c_{q,s}. Most favourable c^min_q = min_s c_{q,s} (NaN as 0).
- V_{q,h} = sample variance, in bp², of **non-overlapping** h-hour log returns of P on the UTC grid
  anchored at 00:00, both endpoints inside W_q, for h ∈ {1, 2, 4, 8, 12, 24}h (D12's grid, inherited).
- **Bounce share** S_{q,h} = 2·c² / V_{q,h}, with c in bp. This is the fraction of a print return's
  variance that is bounce under Roll's model.
- **Pooled:** c_pool,s = √(Σ_q n_{q,s} · c_{q,s}² / Σ_q n_{q,s}), where n_{q,s} is the number of s-returns in
  quarter q; V_pool,h = Σ_q m_{q,h} · V_{q,h} / Σ_q m_{q,h}, where m is the count of h-returns. The pooled
  shares use c^wc and c^min built from the pooled c_pool,s.
- **Decision horizon h = 4h**, fixed now: it is the shortest horizon inside the claim's 4–24h. Because
  2c² does not depend on h while V grows with h, 4h is also the least favourable horizon in the claim.
  The other horizons are a census.

## Decision rule

- **SUPPORTED** if BOTH:
  - (a) pooled worst-case share S^wc_pool,4h ≤ 1%; AND
  - (b) S^wc_{q,4h} ≤ 1% in **≥ 5 of the 6** quarters.
- **REFUTED** if EITHER:
  - (c) pooled most-favourable share S^min_pool,4h > 1% (even the kindest sampling puts the bounce above
    1%); OR
  - (d) S^min_{q,4h} > 1% in **≥ 2** quarters.
- **INCONCLUSIVE** otherwise. That covers the samplings straddling the 1% line, and c_pool,s being NaN at
  all three samplings (the bounce cannot be sized at all).

The two branches cannot both fire, because c^wc ≥ c^min.

## Parameters — the four required items

Three things take more than one value: the sampling s, the horizon h, and the quarter. The value this
cell hands downstream is a **bounce allowance c**, so the PIT mechanism is built for c.

1. **Full sweep:** every c_{q,s} (6 quarters × 3 samplings), every V_{q,h} and S_{q,h} (6 × 6, worst and
   most favourable), and the pooled row are all printed.
2. **PIT selection mechanism for the allowance, fixed now:** walk the EXPLORE quarters in calendar
   order. The allowance used in quarter q is A_q = max of c^wc over EXPLORE quarters **strictly before**
   q (the worst seen so far). The first quarter, 2020Q3, has no earlier quarter and is **not scored**.
3. **The chosen series:** A_q for each quarter is printed.
4. **The result of following it (the headline for the mechanism):** for each scored quarter, the share
   2·A_q²/V_{q,4h}. Two counts: quarters where that share exceeds 1%, and quarters whose own c^wc_q
   exceeded A_q (an allowance that would have been too small).
- Sampling s: **no PIT rule is constructible, and none is claimed.** s is not tuned; the decision uses the
  pre-committed worst-case and most-favourable aggregations over all three samplings, never a best s.
- Horizon h: fixed at 4h in advance. The other five are a census, and none gives a headline.

## Context (printed, no verdict weight)

- **Sampling invariance.** If Roll's model holds, c is the same at every sampling. If the negative
  covariance grows at coarser sampling, it is price reversal and not bounce.
- **ACF of r5 at lags 1..3**, per quarter and pooled (the mean of the quarter values weighted by n).
- **Mechanical part of cell_08's k = +1 dip.** Take cell_08's in-window co-movement
  ρ(ΔR, r5(t)) = +0.301. If ΔR is linked to r5(t+5m) only through r5(t), the mechanical expectation is
  ρ(ΔR, r5(t+5m)) ≈ 0.301 × ac1(r5). Compare it with the observed −0.034. This product-of-correlations
  reading is an approximation for rank correlations, and it is labelled as one.
- **Execution-lag independence.** D2 fixed entry at 2 bars after the stamp, so the forward return starts
  at P(t+10m). Its starting bounce b(t+10m) is ≥ 2 bars away from the bounces inside R's window. Under
  Roll's model those are independent, so the bounce cannot couple the predictor to the forward return.
  The ACF at lags 2–3 is the empirical check of that statement.
- 2022Q1 split at the tick change (2022-02-16): c at 1m before and after.

## 04-costs §4b — why the mandatory fork is not taken here

§4b's measured-versus-estimated spread fork is mandatory **whenever a spread is priced as a cost**. D3
prices no cost. It sizes the bounce as noise in the return proxy. The Roll number from this cell **must
not** be carried into D22 as the spread cost: cell_02b showed that OHLC estimators on liquid crypto
degenerate. The fork is re-surfaced in full at the C1b re-run before D22, as PLAN.md already records.

## What the verdict sets downstream (pre-committed)

- SUPPORTED → D12–D19 use log returns of perp trade prints, with the 4h bounce share quoted as the
  noise the proxy adds. No row is blocked.
- REFUTED → D12–D19 are blocked for want of a mid. The next action becomes finding a quote source inside
  TRAIN (rungs 1–3 of the data ladder), not a forward-return test.
- INCONCLUSIVE → D12 proceeds on trade prints with the straddle recorded as a caveat. D13's lag sweep
  (bounce is lag-1 only) is the tighter test.

## Look count

**+1 EXPLORE cell, 0 predictor-conditional forward-return looks.** Only unconditional price
autocovariances and variances are measured. The context product uses cell_08's already-logged number.

## What I expect

SUPPORTED, at about 85%. cell_02 measured Roll 5.4 bp at 5m on SPOT (NaN at 1m and 1h). A BTC 4h return
sd of order 100 bp puts 2c² near 0.3% of V. The risk is a calm quarter (2023Q1?) with a small V and a
5m reversal that Roll reads as a wide bounce.
