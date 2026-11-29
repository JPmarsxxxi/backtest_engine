# cell_C7.4 — report

## Sub-claim tested

**C7.4** (shape, claim C7 — Open-interest buildup → volatility spike, `CLAIMS.md`): *"Monotonic across
deciles or top-decile-only."* Falsified if: Spearman rank correlation between RoC decile and forward
vol **< 0.6**. Full construction, PIT rules and supported/refuted/inconclusive thresholds pre-registered
in `cell_C7.4_rule.md`, written before `cell_C7.4.py` (rule mtime 2026-09-20T19:59:38 UTC, code mtime
2026-09-20T20:03:42 UTC — rule strictly precedes code).

## Test

Menu: `skills/14c-eda.md`, floor question **#7 Shape**, tool row *"X is monotone in Y"* (quantile sorts
of Y, mean by quantile bin). Coin: BTC. Window: explore only, 2020-09-01 → 2022-12-31. Reused C7.1's
own audited constructions verbatim (12h causal RoC of `sum_open_interest`, 4h forward realized vol from
5-min log returns of `bar_close`, `entry_lag=1`) — not re-audited here, since `cell_C7.1_report.md`
(read first-hand) already independently verified both as causal (0/500 manual-loop mismatches) and
non-degenerate (0.021% exact-zero RoC readings).

**Zero-OI handling (my decision, stated per the task instructions):** `sum_open_interest` was set to
`NaN` on the 127 BTC bars across the 3 dated episodes `DATA_CARD.md` and `cell_C7.1_report.md` document
(2021-05-22 04:25→05:10, 2022-03-07 15:30→2022-03-08 01:05, 2022-03-08 07:10), **before** computing any
RoC. This nulls both the numerator and denominator of any RoC touching a contaminated bar at the
source, rather than filtering by an after-the-fact `|RoC|` magnitude cutoff. Effect: exact-zero OI
readings went from 127 to 0, and observations with `|RoC|>0.5` fell from the 133 `cell_C7.1` found
(before any nulling) to **7 remaining** (residual large-but-plausible moves, not the zero-division
artifact) — the intervention worked as intended.

**Decile cut:** expanding-quantile thresholds on the 12h-RoC series itself (already 5-min resolution,
no separate print series), `min_periods=8640` (~30 days), no lookahead. **Headline statistic:** Spearman
rank correlation between decile index (0–9) and each decile's mean forward 4h realized vol (10 points).

## Numbers

| decile (0=most negative RoC .. 9=most positive/largest buildup) | n | mean fwd 4h realized vol |
|---|---|---|
| 0 | 19,078 | 0.017247 |
| 1 | 21,779 | 0.014327 |
| 2 | 23,298 | 0.013453 |
| 3 | 26,223 | 0.012657 |
| 4 | 28,038 | 0.012241 |
| 5 | 27,555 | 0.012644 |
| 6 | 25,679 | 0.013589 |
| 7 | 23,461 | 0.014413 |
| 8 | 21,250 | 0.015759 |
| 9 | 19,430 | 0.018186 |

| statistic | value | threshold | result |
|---|---|---|---|
| buckets present | 10/10 | 10/10 required | pass |
| min bucket n | 19,078 | ≥1,000 required | pass (19x the floor) |
| **HEADLINE: Spearman(decile index, mean fwd vol), n=10 points** | **ρ = 0.2727** (p=0.446) | refuted if <0.6 | **refuted** |
| robustness: Spearman at quintile resolution (5 points) | ρ = 0.3000 (p=0.624) | context only | consistent, still well under 0.6 |
| context only, not decision-driving: bar-level Spearman IC(raw RoC, fwd vol), n=244,430 | ρ = 0.0618 (p≈4e-205) | not part of this row's rule | small but non-zero, statistically "significant" only because n is huge |

## Verdict against the pre-registered rule

**REFUTED.** Buckets are trustworthy (10/10 populated, min n=19,078, far above the 1,000 floor), so the
row resolves to a decision. The headline Spearman rank correlation between decile index and mean
forward vol is **0.27, under the 0.6 bar**, and the associated p-value on the 10-point series (0.446) is
nowhere near conventional significance even on its own terms — this is a genuinely poor fit to a
monotone-across-deciles shape, not a borderline call.

## What this means for claim C7

This closes off the "monotonic across the full range" reading of C7's mechanism story. But it does
**not** confirm the sub-claim's other named alternative either ("top-decile-only"/tail effect) — the
actual shape is neither. **The pattern is symmetric and U-shaped**: decile 0 (most negative RoC, i.e.
large OI *decreases*/unwinds) has almost the same elevated forward vol (0.0172) as decile 9 (most
positive RoC, i.e. large OI *increases*/buildup: 0.0182), while the middle deciles (near-zero RoC, OI
roughly flat) have the lowest forward vol (~0.0122–0.0126, decile 4). I checked this directly: Spearman
correlation between each decile's **distance from the center** (|decile − 4.5|) and its mean forward vol
is **0.94** (p=7e-5) — a much cleaner fit than the signed-decile correlation this row's rule tests.

That is a genuinely different, and arguably more interesting, shape than either option the sub-claim's
own falsification text anticipated. It says forward volatility tracks the **magnitude of OI change in
either direction**, not specifically upward "leverage buildup" the way C7's stated mechanism (fresh
marginable contracts sitting near a liquidation price) requires — large OI *unwinds* precede vol spikes
about as much as large OI *increases* do. This is symmetric with a simpler, unrelated-to-fragility
explanation: periods of unusually large position turnover (of either sign) are just periods that are
already more volatile or about to become so, which is closer to the `alpha_log.md:524` OI/turnover-as-
volatility-artifact prior CLAIMS.md itself flags as the reason C7 was ranked last.

**Per the instructions on refutations:** I am not rescuing C7.4 by reframing it as "supported by the
U-shape." The row's own pre-registered rule tests decile-index monotonicity and that test fails clearly.
The U-shape is reported as a **new observation** worth naming as a **candidate new sub-claim for the
planner** — something like *"forward realized vol correlates with |12h OI RoC| (unsigned magnitude),
not with signed OI RoC"* — which is a different, testable claim (closer to a turnover/activity-vol proxy
than a directional-leverage-fragility one) and should not be chased inside this sub-claim.

## What worries me about my own result

- **The bar-level context correlation (ρ=0.0618) is technically "significant" at n=244,430** purely
  because of sample size — a reminder that with a quarter-million points almost any non-zero
  correlation clears a p-value threshold. It is not part of this row's decision rule and should not be
  read as contradicting the REFUTED verdict; it is reported so a reader does not later rediscover it and
  wonder why it wasn't disclosed.
- **The U-shape itself is the more informative fact I would flag prominently to anyone reading this row**
  — a plain "REFUTED, ρ=0.27" without the shape description would undersell what is actually a fairly
  clean, symmetric, and mechanistically-suggestive pattern in the decile table. I have surfaced it above
  rather than letting the single summary number stand alone.
- **Same caveats C7.1 already disclosed still apply**: 152 anomalous (non-5-min) bar-to-bar gaps in
  explore mean the fixed 144/48-bar windows are approximately, not exactly, 12h/4h wall-clock on a small
  minority of bars — this does not change today's verdict but is inherited, not re-derived, here.
- **BTC only, explore only, one RoC lookback (12h) and one vol horizon (4h)** — the pre-registered
  headline combination for C7. The other 8 grid cells (per `SUBCLAIMS.md`'s C7 PIT table) are
  explore-only robustness for the effect test (C7.3), not re-run here; this row does not claim the shape
  finding generalizes across the full 3×3 grid.
- **This row does not depend on C7.3 and C7.3 has not been run yet** (`RUN_STATE.json`: C7.3 =
  `pending`) — C7.4's own decile construction is self-contained and does not borrow C7.3's bucket table,
  by design (per `SUBCLAIMS.md`'s dependency column, which lists none for C7.4).

## Cost

Not applicable — pure shape/functional-form check on a volatility-magnitude construction, no P&L
claim. Per `04-costs.md` §4b and C7.7 (dropped in writing elsewhere in this claim), a vol-magnitude
finding has no direct cost comparison without a strategy wrapper.

## Files

- `cell_C7.4_rule.md` — pre-registered rule (written first, unchanged)
- `cell_C7.4.py` — code
- `cell_C7.4_results.csv` — headline/robustness/context statistics
- `cell_C7.4_decile_buckets.csv` — decile bucket table (n, mean, median forward vol)
- `plots/cell_C7.4_decile_vs_fwd_vol.png` — plot, titled "C7.4 refuted: decile-vs-fwd-vol Spearman
  rho=0.27 vs 0.6 bar (BTC, explore)"
