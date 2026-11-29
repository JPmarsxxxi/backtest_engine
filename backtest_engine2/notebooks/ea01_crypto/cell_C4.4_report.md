# cell_C4.4 — report

## Sub-claim tested

**C4.4** (claim C4, floor question: attribution): Confirm `sum_open_interest` (contracts) diverges
enough from `sum_open_interest_value` (USD) in *this* sample to justify using the coin-denominated
column at all — compute their correlation on explore. Falsified if correlation between the two RoC
series >0.95.

Full pre-registered rule: `cell_C4.4_rule.md` (written before `cell_C4.4.py`).

## Test

Off-menu (no direct row in `skills/14c-eda.md`'s tool table) — built from the decomposition-floor
question **#4 Attribution**, threshold copied verbatim from `SUBCLAIMS.md`'s C4.4 row. Pearson
correlation of causal rate-of-change (`RoC_t = X_t/X_{t-n} - 1`, no centering) between
`sum_open_interest` and `sum_open_interest_value`, BTC, explore window (2020-09-01 → 2022-12-31), at
lookbacks 1h/4h/24h. **24h is the headline**, inheriting C4's own pre-registered lookback
(`SUBCLAIMS.md`'s PIT table); 1h/4h are robustness-only, no headline number attached. Raw-level
Pearson correlation is reported as context only, never decided on, per `skills/14c-eda.md`'s standing
caution against deciding claims on two co-trending non-stationary levels.

**Defect handling (per `DATA_CARD.md` / `cell_C4.1_report.md`):** `sum_open_interest` reads exactly
0.0 on 127 confirmed-glitch BTC bars in explore (3 dated episodes: 2021-05-22 04:25→05:10;
2022-03-07 15:30→2022-03-08 01:05; 2022-03-08 07:10). Before computing any RoC, any bar where
**either** column reads exactly 0.0 was set to `NaN` on **both** columns (`np.isclose(x, 0.0,
atol=1e-12)`), so a zero never entered a ratio or a log on either series, and `NaN` propagated
through the shifted RoC automatically.

## Numbers

| lookback | n finite pairs | Pearson corr |
|---|---|---|
| 1h (12 bars) | 244,426 | 0.9498 |
| 4h (48 bars) | 244,354 | 0.9121 |
| **24h (288 bars, headline)** | **244,046** | **0.8619** |
| raw level (context only, not decided on) | 244,461 | 0.5057 |

**Defect check:** `sum_open_interest_value` reads exactly 0.0 on **the same 127 bars** as
`sum_open_interest` (127/127 overlap) — confirms the upstream pull glitch hits both columns
identically, as expected since they come from the same OI pull, and validates that a single
either-column nulling step correctly removed the defect from both series before any ratio was
computed. Coverage on both raw columns is 100.000% in explore.

## Verdict against the pre-committed rule

**n_finite (24h)** = 244,046 ≥ 500 → inconclusive branch does not fire.
**corr_24h** = 0.8619 ≤ 0.95 → refuted branch does not fire.

**SUPPORTED.** The two OI series' 24h rate-of-change correlate at 0.8619, comfortably below the 0.95
falsification bar. In this sample, `sum_open_interest` (contracts) and `sum_open_interest_value`
(USD) diverge enough at the 24h horizon that the coin-denominated column choice is not moot — C4's
stated reason for preferring the contract-denominated column (avoiding the already-logged
price-appreciation contamination on the USD column, `alpha_log.md:522`) has real teeth in this
specific sample, not just in principle.

## What this means for claim C4

This does not re-test whether the USD column is contaminated — that finding (`corr +0.527` of
`z(OI in USD)` with trailing 30-day return) already stands from prior work and is not touched here.
C4.4 answers a narrower, necessary question: given that contamination exists in principle, does it
actually bite hard enough in *this* sample's 24h window to matter? Yes — a 0.86 correlation leaves
~26% of variance unexplained between the two series at the horizon C4.1/C4.3/C4.5 all use, which is
a real, non-trivial divergence. This supports having built C4 on the contract-denominated column
rather than the USD one, and closes the attribution question cleanly: the column choice was not an
arbitrary preference between two near-identical series.

## The number that worries me (report it either way, per instructions)

The correlation is **lookback-dependent in a way that is mechanistically expected but worth flagging
plainly**: 1h correlation (0.9498) sits right at the edge of the 0.95 falsification threshold —
had the PIT rule for this attribution check inherited a shorter lookback instead of 24h, this sub-claim
could plausibly have gone the other way. The pattern (correlation falling from 0.95 at 1h to 0.86 at
24h) is exactly what the stated mechanism predicts: `RoC(value) ≈ RoC(contracts) + RoC(price)`, and
price's own RoC is a larger share of the total variance the longer the window, so divergence should
grow with lookback — which is what is observed, not a contradiction. But it does mean this verdict is
lookback-sensitive near a threshold that was set as a single number, and a different (still
defensible) lookback choice inside C4's own explore-only 1h/4h robustness sweep would have produced a
materially different headline story. This is reported as a caveat on the verdict's margin, not a
reason to override the pre-committed 24h PIT choice.

Separately, the raw-level correlation (0.506, context-only) is much lower than either RoC
correlation — a reminder that even two versions of "the same" open-interest series can decouple
substantially at the level, driven by BTC's roughly 20x price range across the discovery window
inflating the USD series' scale independent of the contract count. This is consistent with, not
contradictory to, the RoC-based headline finding, and is not itself decided on.

## Cost

Not applicable — this is an attribution/data-quality check on which column to use, not an effect
test. No P&L, no cost comparison required at this row.

## Plot

`plots/cell_C4.4_oi_contracts_vs_usd_roc.png` — left: scatter of 24h RoC, contracts (x) vs USD (y),
with a y=x reference line, titled with the Pearson r and n. Right: both 24h-RoC series overlaid across
the explore window (thinned to ~4h spacing), showing broadly co-moving but visibly non-identical
paths — consistent with the 0.86 correlation, not a near-duplicate pair.

## Files

- `cell_C4.4_rule.md` — pre-registered rule, written first.
- `cell_C4.4.py` — code, run end-to-end, output above.
- `cell_C4.4_results.csv` — per-lookback correlation table.
- `plots/cell_C4.4_oi_contracts_vs_usd_roc.png` — plot.
