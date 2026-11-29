# cell_C4.5 — report

## Sub-claim tested

**C4.5** (claim C4, floor question: shape): Does the effect require large 24h OI RoC (tail) or hold
across the full RoC distribution? Falsified if the quintile-monotonicity check — Spearman rank
correlation between RoC quintile and effect size — is <0.6 (i.e. not monotonic, suggesting a
tail-only or noisy effect).

Full pre-registered rule and construction: `cell_C4.5_rule.md` (written before `cell_C4.5.py`).

## Test

Off-menu by name (no exact row in `skills/14c-eda.md`'s Step-2 table), built as the direct analogue
of the menu's `"X is monotone in Y"` row ("quantile sorts of Y, plot mean(X) by quantile bin") applied
to decomposition-floor question **#7 Shape**. Threshold (Spearman <0.6) copied verbatim from
`SUBCLAIMS.md`'s C4.5 row.

Because C4's mechanism is an **interaction** (whether OI direction predicts continuation or reversal
depends on which way price is already moving — the same logic `cell_C4.2`'s impostor check used),
this cell holds price direction fixed and tests the OI axis within it, rather than pooling both
directions into one Spearman that would conflate two opposite-signed relationships:

1. Causal 24h `sum_open_interest` RoC (`RoC_t = OI_t/OI_{t-288} - 1`, BTC, 24h = C4's own
   pre-registered PIT lookback).
2. Matched-window (24h) trailing price-return sign, same lookback, causal.
3. Split into price-up / price-down buckets.
4. **Within each bucket**, quintile-sort signed OI RoC (static full-explore `pd.qcut(5)` — a shape
   characterization, not a live signal, so no expanding-window PIT rule was needed; same convention
   as `cell_C1.5`/`cell_C3.6`/`cell_C5.4`'s decile buckets).
5. Effect size per quintile = mean forward-12h return (matches C4.3's own horizon), `entry_lag=1`.
6. **Headline** = Spearman rho, quintile index (1..5) vs. quintile mean, **price-up bucket only** —
   the one quadrant-pair the claim states as an unambiguous, single-direction, monotonic prediction
   (OI↓+price↑ = unwind/no fuel → weaker continuation; OI↑+price↑ = fresh leverage → stronger
   continuation).
7. Price-down bucket computed and reported alongside but pre-declared **not decisive**: the claim's
   own mechanism predicts a non-monotone (U-shaped) pattern there (both OI↑price↓ "squeeze reversal"
   and OI↓price↓ "unwind reversal" point the same qualitative way), so a monotonicity bar is not a
   fair test of that side and was excluded from the decision *before* any number was seen.

**Defect handling:** `sum_open_interest` reads exactly 0.0 on 127 confirmed-glitch BTC bars (3 dated
episodes, `DATA_CARD.md` / `cell_C4.1_report.md`). Nulled to `NaN` before any RoC was computed (same
handling as `cell_C4.4`), so a zero never entered the ratio; `NaN` propagates through the shifted RoC
automatically rather than producing a spurious extreme-tail value.

## Numbers

**Price-up bucket (headline)** — 24h OI-RoC quintile vs. mean forward-12h return:

| quintile (1=most −OI RoC ... 5=most +OI RoC) | n | mean fwd-12h (bp) | t-stat |
|---|---|---|---|
| 1 | 25,099 | −9.73 | −6.44 |
| 2 | 25,099 | −7.53 | −5.00 |
| 3 | 25,098 | −4.71 | −3.09 |
| 4 | 25,099 | +3.12 | +1.95 |
| 5 | 25,099 | +8.91 | +4.85 |

**Headline Spearman rho (quintile index vs. quintile mean) = 1.0000** (p<0.001, all 5 points
perfectly ordered), min cell n = 25,098 (≥ 500 floor by ~50x).

**Price-down bucket (context only, not decisive)**:

| quintile | n | mean fwd-12h (bp) | t-stat |
|---|---|---|---|
| 1 | 23,737 | +2.95 | +1.49 |
| 2 | 23,736 | +9.25 | +5.40 |
| 3 | 23,737 | +8.72 | +5.19 |
| 4 | 23,736 | −0.06 | −0.04 |
| 5 | 23,737 | +6.21 | +3.45 |

Context Spearman rho = −0.2000 (p=0.75, n=5 points) — not monotone, as the rule pre-registered was
the expected shape there (see below).

CSV artifacts: `cell_C4.5_quintiles_price_up.csv`, `cell_C4.5_quintiles_price_down.csv`,
`cell_C4.5_summary.csv`.

## Verdict against the pre-committed rule

**Price-up min cell n** = 25,098 ≥ 500 → inconclusive branch does not fire.
**Headline rho** = 1.0000 ≥ 0.6 → refuted branch does not fire.

**SUPPORTED.** Within the price-up bucket, mean forward-12h return rises **strictly and perfectly
monotonically** across all 5 OI-RoC quintiles, from −9.73bp (OI falling hardest while price rises —
the "unwind, no fuel left" quadrant) to +8.91bp (OI rising hardest while price rises — the "fresh
leverage" quadrant), a spread of ~18.6bp that is graded across the entire distribution, not
concentrated in one extreme bucket. This clears the shape bar comfortably — the relationship does not
require the tail to exist; every one of the 5 quintiles sits in its predicted rank order.

## What this means for claim C4

C4.5 does not by itself establish "the effect" (that is C4.3's job, not yet run in this folder) — but
the price-up bucket's quintile table is, in substance, a strong piece of corroborating evidence for
C4's central mechanism: within price-up bars, OI direction is monotonically associated with
forward-return direction exactly as the claim's story predicts (unwind → weaker/negative continuation,
fresh leverage → stronger continuation), and this shape result says that association is not an
artifact of one extreme bucket. This makes a tail-only-artifact explanation for C4.3's forthcoming
quadrant test less likely — a genuinely useful thing to know before C4.3 spends a cell on it.

## The number that worries me (report it either way, per instructions)

Two things, both flagged plainly rather than dropped:

1. **The per-quintile t-stats shown above assume independent observations.** `fwd_12h` is built on
   overlapping 144-bar (12h) windows sampled every 5 minutes, so successive observations within a
   quintile are heavily serially correlated — the naive `std/sqrt(n)` standard errors understate the
   true uncertainty and the printed t-stats are inflated, the same overlapping-sample caveat this
   folder's other cells (`cell_C1.4`, flagged in `ATTEMPTS.md`) have already surfaced. This does
   **not** change the verdict here, because the decision rule is a rank correlation across 5 quintile
   *means*, which does not depend on the (inflated) t-stats at all — but anyone using this table's
   t-stats as if they were a properly-powered significance test would be over-trusting them. A
   non-overlapping re-sample would be the correct way to size a real significance claim, and is left
   for C4.3/C4.8 (the effect and economics rows), not repeated here.
2. **The price-down bucket is not simply flat or noisy — it has real, large point estimates (up to
   +9.25bp, t=+5.4) that just don't line up monotonically with OI-RoC quintile rank.** This was the
   pre-registered expectation (the mechanism predicts a U-shape there, not monotonicity), so it is not
   a surprise, but it does mean this row cannot be read as "OI RoC has no relationship with forward
   return on down-days" — only that whatever relationship exists there is not the simple monotone-in-
   RoC shape this row was built to test. This is exactly why the rule pre-declared that side as
   context, not decisive, before any number was seen.

## Cost

Not applicable — this is a shape/diagnostic row, not the economics row (C4.8 owns the cost
comparison at C4.3's strongest quadrant). For scale only: the headline spread (quintile 5 − quintile 1
in the price-up bucket) is ~18.6bp gross at a 12h hold; whether that clears a stated round-trip cost
estimate is C4.8's job, not measured here, and the overlapping-sample caveat above means this number
should not be read as a properly-sized effect estimate on its own.

## Plot

`plots/cell_C4.5_oi_roc_quintile_shape.png` — left: price-up bucket, bar chart of mean fwd-12h return
by OI-RoC quintile with ±1 SE bars, titled with the headline rho (1.000) against the 0.6 bar. Right:
price-down bucket, same construction, titled with its own (non-decisive) rho (−0.200).

## Files

- `cell_C4.5_rule.md` — pre-registered rule and construction rationale, written first.
- `cell_C4.5.py` — code, run end-to-end, output above.
- `cell_C4.5_quintiles_price_up.csv`, `cell_C4.5_quintiles_price_down.csv`, `cell_C4.5_summary.csv` —
  saved tables backing every disclosed number.
- `plots/cell_C4.5_oi_roc_quintile_shape.png` — plot.
