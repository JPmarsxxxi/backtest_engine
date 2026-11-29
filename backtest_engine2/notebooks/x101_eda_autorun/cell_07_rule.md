# cell_07 — pre-committed decision rule (sub-claim C9)

**Written BEFORE cell_07.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**C9** — *The two legs are opposite sides of the same book: when retail's account long/short ratio
(`count_long_short_ratio`, R) rises, the top traders' position long/short ratio
(`sum_toptrader_long_short_ratio`, T) falls.*

## What dies if it fails

The claim's causal clause "the accounts absorbing the other side [of retail's price-insensitive long]
must be induced to carry unwanted inventory" names the **top traders** as the absorbing side. That is
what licenses reading G as an inventory transfer and "the direction the top traders leaned" as the
side that gets paid. If R and T do not move against each other, the top traders are not (visibly)
retail's counterparty; the absorbing side is someone outside both series, and G's economic reading
fails. **The mechanism clause dies; the effect (C4) is NOT killed** — C4 still runs (explorer rule),
but no C4 result could then be credited to this mechanism.

## Test — named, and where it comes from

**Spearman rank correlation of contemporaneous CHANGES**, `ρ_k = Spearman(Δ_k log R, Δ_k log T)`,
re-estimated on a fixed calendar-quarter grid.

- skill-14c menu row: **"The RELATIONSHIP between X and Y is stable / drifts over time → rolling-window
  regression of the coefficient itself"**. Implemented as the coefficient (Spearman ρ) re-estimated on
  NON-overlapping calendar quarters rather than a rolling window, so each quarter is an independent
  read and the grid cannot be tuned.
- Off-menu element, and which claim it tests: correlating **changes rather than levels**. This follows
  14c's standing caution *"Run them on returns, not levels"* — two slowly drifting ratio levels can
  correlate either way by drift alone. C9 is a claim about who moves against whom, which is a claim
  about changes. **Level correlations are printed as context only**, to reconcile the known conflict
  (+0.269 BTC hourly level / −0.745 ETH hourly level from cell_01 / −0.120 prior art in the tracker),
  and they are not decision inputs.

## Definitions fixed here

- Data: `data/btcusdt_metrics_5m.parquet` (decision), `data/ethusdt_metrics_5m.parquet` (context),
  Binance USD-M futures perp positioning archive. TRAIN only, sliced at read to
  2017-08-18 → 2023-03-19 23:59:59. Neither leg is a price; no return, mid or cost enters this cell.
- Usable stamp: both legs non-null and > 0 (cell_01's definition). Hourly series = LAST 5-min
  observation at or before each hour stamp (cell_01's definition, which reproduces C1's 14,633 hours).
- `Δ_k` = log difference between two usable stamps exactly k apart; a pair with either endpoint
  unusable is dropped, never bridged. For k ≥ 1h pairs are **non-overlapping** (anchored on the UTC
  grid: every k-th hour from 00:00), so n is honest and no pair is counted twice.
- Frequencies swept: **k ∈ {5m, 1h, 4h, 24h}**.
- Decision frequency: **k = 1h**, fixed in advance because it is the sampling cell_01 pre-committed
  for every later cell — not chosen on outcome.
- Quarter populated = **≥ 300** non-overlapping 1h change pairs in that quarter.
- Staleness guard (declared before the look): if either leg shows an exactly-zero change on > 50% of
  its pairs at some k, that k is flagged STALE and excluded from criterion (c).

## Decision rule (BTCUSDT decides; ETH carries zero verdict weight, pre-declared in C8)

- **SUPPORTED** if ALL of:
  (a) pooled BTC `ρ_1h ≤ −0.10`, AND
  (b) `ρ_1h < 0` in **≥ 75%** of populated quarters, AND
  (c) `ρ_k < 0` at **every** non-stale k in {5m, 1h, 4h, 24h}.
- **REFUTED** if ANY of:
  (a) pooled BTC `ρ_1h ≥ −0.03` (no meaningful opposition, or co-movement), OR
  (b) `ρ_1h < 0` in **< 50%** of populated quarters.
- **INCONCLUSIVE** otherwise (e.g. `−0.10 < ρ_1h < −0.03`, or quarter share in [50%, 75%), or sign
  disagreeing across k without a refute trigger) — **and the verdict is withheld** if fewer than 3
  quarters are populated.

Decay-first: the quarter table is computed and printed **before** any pooled number, and read for
monotone decay / alternation before the pooled value is looked at.

## Parameters — the four required items

1. **Full sweep**: every k and every quarter reported, for changes and (as context) for levels.
2. **PIT selection mechanism: NOT constructible, and none is claimed.** k and the quarter grid never
   enter a signal, a position or a forward return — this is a census of a structural relationship,
   with no objective function for a selector to expand-window over. A PIT rule here would be theatre.
3. Consequently there is **no chosen-value series**.
4. Consequently **no headline is taken from a best k**. The decision uses the pre-fixed k = 1h plus
   the pre-committed all-k sign agreement (c); neither involves selection on outcome.

## Consequences pre-committed now

- SUPPORTED → the counterparty clause holds on changes; C10 (count-vs-notional artifact) and C12
  (attribution) proceed as planned.
- REFUTED → recorded plainly as a failed mechanism clause. C4 still runs. Where the data points
  (sign, era, frequency) is described, and any redirect is a NEW sub-claim with its own rule file,
  not run in this cell.
- INCONCLUSIVE → carried to C10/C12 as an open question; a tighter test is proposed, not run.

## What I expect

Weakly positive or near-zero on BTC changes, i.e. REFUTED on (a). Reasons: cell_01's BTC level
Spearman is +0.269, and "all accounts" in R includes the top-trader accounts themselves, which
mechanically pushes R and T together. I have no confident prior for the frequency profile.
