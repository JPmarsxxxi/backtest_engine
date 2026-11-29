# cell_C4.5 — pre-registered rule

## Sub-claim (copied exactly from `SUBCLAIMS.md`, row C4.5)

| field | value |
|---|---|
| id | C4.5 |
| claim | C4 |
| floor question | shape |
| sub-claim | Does the effect require large RoC (tail) or hold across the full RoC distribution? |
| falsified if | quintile-monotonicity check: Spearman rank correlation between RoC quintile and effect size <0.6 (i.e. not monotonic, suggesting a tail-only or noisy effect) |
| columns | `sum_open_interest`, `o/h/l/c` |
| depends on | - |

`CLAIMS.md` C4: OI direction relative to price direction over a matched window predicts
continuation vs. reversal of the perp's return — rising OI + rising price = fresh leverage
(continuation fuel); rising OI + falling price = fresh short-building (reversal/squeeze risk);
falling OI on a move = covering/unwind (a move running out of fresh leverage to extend it).

## Where this comes from

- **Named test:** none of `skills/14c-eda.md`'s Step-2 tool menu rows fit directly by name, but the
  design is the direct analogue of the menu's `"X is monotone in Y"` row (*"quantile sorts of Y, plot
  mean(X) by quantile bin"*) applied to floor question **#7 Shape** (*"monotone across the range, or
  carried by one tail or bucket?"*). The exact falsification threshold (Spearman <0.6 across
  quintiles) is copied verbatim from `SUBCLAIMS.md`'s C4.5 row, not invented here — same shape-row
  family as `cell_C1.5`/`cell_C3.6` (decile-dummy vs linear), but this row's own text specifically
  asks for a **quintile-monotonicity / Spearman** check, not a decile-dummy-vs-linear R² comparison,
  so that is the design used.
- Serves **C4**: if the OI-price effect only shows up in the most extreme RoC quintile, it is a tail
  artifact (plausibly related to the known zero-OI glitch, see below) and C4.3's four-quadrant test
  would be reporting a tail effect as if it were general. If it holds gradedly across the whole
  distribution, that is a materially stronger form of the claim.
- **Independent of C4.3.** C4.5 has no listed dependency in `SUBCLAIMS.md` and C4.3 has not been run
  yet in this folder (checked: no `cell_C4.3.*` files exist as of this writing). This cell is
  self-contained; it builds its own quintile/effect-size construction rather than reusing C4.3's
  quadrant table.

## The construction (decided here, before code runs)

The claim's mechanism is an **interaction**: whether rising/falling OI predicts continuation or
reversal depends on which way price was already moving. A single pooled Spearman between signed OI
RoC and raw forward return (ignoring price direction) would conflate two opposite-signed
relationships (continuation on the price-up side, reversal-related effects on the price-down side)
and could look "non-monotonic" even if the claim's own mechanism holds perfectly within each side.
To keep the shape test faithful to the mechanism (same logic `cell_C4.2`'s impostor check already
used: hold price-direction fixed, then look at the OI axis), this cell:

1. Computes causal 24h OI RoC (`RoC_t = OI_t/OI_{t-288} - 1`, 5-min bars, BTC) — same lookback and
   construction as C4.1/C4.3/C4.4 (C4's own pre-registered 24h PIT choice).
2. Computes a **matched-window price direction**: `sign(c_t / c_{t-288} - 1)`, the trailing 24h price
   return, same lookback as the OI RoC, causal, no lookahead.
3. Splits bars into two **price-direction buckets**: price-up (`sign > 0`) and price-down
   (`sign < 0`); exact-zero price return is dropped (expected to be rare/absent given continuous
   price).
4. **Within each price-direction bucket separately**, quintile-sorts bars by **signed** 24h OI RoC
   (`pd.qcut`, 5 bins, static full-explore-window cutoffs — a descriptive/shape characterization, not
   a live trading threshold, so no expanding-window PIT rule is needed here; consistent with how
   `cell_C1.5`/`cell_C3.6`/`cell_C5.4`'s decile buckets were also cut statically over the full explore
   window for the same reason).
5. **Effect size per quintile** = mean forward 12h return (`G.forward_return`, entry_lag=1, 144 bars)
   of the bars in that (price-bucket × OI-quintile) cell. 12h matches C4.3's own horizon
   (`SUBCLAIMS.md` C4.3: "Four-quadrant table ... forward 12h return").
6. **Headline:** Spearman rank correlation between quintile index (1=most negative OI RoC ... 5=most
   positive) and mean forward return, computed **within the price-up bucket**. This is the single
   quadrant-pair the claim states most directly and unambiguously as a monotonic-in-OI relationship
   (OI↓ price↑ = unwind/running-out-of-fuel → weaker continuation; OI↑ price↑ = fresh leverage →
   stronger continuation — a clean, one-directional prediction across the whole OI-RoC range holding
   price direction fixed).
7. **Price-down bucket is reported in full alongside the headline, but is not the decision number.**
   The claim's own mechanism does not predict a single monotonic direction there (both OI↑price↓
   "squeeze reversal" and OI↓price↓ "unwind reversal" point toward the same qualitative reversal
   outcome, i.e. a U-shape/non-monotone pattern is what the mechanism itself would predict on this
   side) — testing a monotonicity criterion against a mechanism that does not predict monotonicity
   there would not be a fair test of "is the effect tail-only." This asymmetry is stated here, before
   any number is seen, specifically so it cannot be chosen after the fact to rescue a bad headline
   number.

## Known defect handling (`DATA_CARD.md`, `cell_C4.1_report.md`, `cell_C4.4.py` precedent)

`sum_open_interest` reads exactly 0.0 on 127 BTC bars in 3 dated episodes (2021-05-22 04:25→05:10;
2022-03-07 15:30→2022-03-08 01:05; 2022-03-08 07:10) — a confirmed upstream pull glitch, not a real
reading. Before computing any RoC: any bar where `sum_open_interest` reads exactly 0.0
(`np.isclose(x, 0.0, atol=1e-12)`) is set to `NaN`. `NaN` propagates through the shifted RoC
automatically (any RoC using a zeroed bar as base or endpoint becomes `NaN`, not a spurious ±100%+
spike), which is exactly the failure mode `DATA_CARD.md` warns about for this column. This matches
`cell_C4.4`'s handling (nulling before any ratio is computed), applied here to the single column this
row actually uses.

## Swept parameter

This row inherits C4's PIT choice from `SUBCLAIMS.md`'s PIT table (OI RoC lookback, pre-registered at
**24h**) — no new sweep is introduced by C4.5 itself. Quintile cut points are a fixed, static,
full-explore-window `pd.qcut(5)` (not swept, not PIT-relevant — see construction step 4 above for why).

## Data / window

- Coin: **BTC**, matching C4.1/C4.3/C4.4's coin choice (C4's headline coin).
- Window: **explore only**, 2020-09-01 → 2022-12-31. This row has no dependency and is not the
  confirm-opening row; no confirm data is touched here.
- Minimum cell size: any (price-bucket × OI-quintile) cell with **n < 500** bars is flagged as
  underpowered in the printed table; if the **price-up bucket's** quintile means are built from any
  cell below 500, the headline Spearman is downgraded to inconclusive (see below).

## Decision rule — pre-committed before any code is run

Let `rho` = Spearman rank correlation between quintile index (1..5) and mean forward-12h-return,
computed on the 5 quintile-level means within the **price-up bucket** (the headline).

- **Supported if:** all 5 price-up quintile cells have n ≥ 500, **and** `rho ≥ 0.6` — the effect is
  graded across the OI-RoC distribution within the continuation-quadrant pair, not concentrated in
  one extreme quintile.
- **Refuted if:** all 5 price-up quintile cells have n ≥ 500, **and** `rho < 0.6` — the relationship
  is not monotonic across quintiles, consistent with a tail-only or noisy effect.
- **Inconclusive if:** any of the 5 price-up quintile cells has n < 500 (too few observations in that
  cell to trust its mean as an "effect size" point at all, regardless of what `rho` computes to).

The price-down bucket's own Spearman is computed and reported in the same table for completeness and
as a check on the defect-handling and construction, but per the construction section above it is
**not** part of the pass/fail decision — reported as context, never substituted for the headline if
the headline is unfavorable.

No other threshold, number, or escape hatch is available after the code runs.
