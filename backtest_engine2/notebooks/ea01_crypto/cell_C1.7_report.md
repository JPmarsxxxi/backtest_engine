# cell_C1.7 — report

## Sub-claim tested

`SUBCLAIMS.md` row **C1.7** (floor question: "the mechanism's side bets"): *If "maximally tilted, no
incremental buying power" is the real mechanism, the effect should be stronger when
`sum_open_interest` is simultaneously near a local high (leverage genuinely maxed) than when OI is
flat/falling at the same crowd-ratio extreme.* Falsified if the interaction term (crowd-extreme ×
high-OI) has t < 1.5, i.e. no incremental lift from also being levered up. Belongs to **C1 —
Retail-crowd fade** (`CLAIMS.md`).

## Test

Menu: `skills/14c-eda.md`, floor question #6 ("the mechanism's side bets"), the row's own literal
title. No menu row is named "interaction term" directly; on-menu by the same combination logic
`cell_C1.4_rule.md` used: the "X predicts forward Y" row supplies the target (forward return), and
the "X is monotone in Y" row's own named tool — a **custom basis-matrix least-squares fit**
(`np.linalg.lstsq`, `rcond=None`) — supplies the interaction term directly as one column of the
design matrix. Full construction pre-registered in `cell_C1.7_rule.md` before any code was written:

- **Crowd-extreme leg (D):** exact reuse of `cell_C1.4`'s construction — 7-day trailing causal z of
  `count_long_short_ratio` (2016 bars, `min_periods=288`), quintile cuts computed once on the full
  explore-window distribution. `D=+1` for Q1 (crowd net-short extreme, mechanism predicts +return),
  `D=-1` for Q5 (crowd net-long extreme, mechanism predicts −return), `D=0` for Q2-Q4.
- **High-OI leg (H):** 24h causal rate-of-change of `sum_open_interest` (same construction as
  `cell_C4.1`/`cell_C7.1`), with the known 127-bar zero-artifact episodes (`DATA_CARD.md` §1) masked
  to NaN before the ratio is computed. Terciles cut once on the full explore distribution: `H=1`
  (top tercile, "near a local high") vs `H=0` (bottom tercile, "flat/falling"); middle tercile
  excluded from the headline regression. A median-split variant (no exclusion) is reported as
  robustness context only.
- **Forward return:** 144 bars = 12h (`entry_lag=1`), matching `cell_C1.4`'s own horizon.
- **Window:** explore only, 2020-09-01 → 2022-12-31.
- **Overlap control:** non-overlapping sample, stepped every 144 bars from the same first-valid-index
  phase `cell_C1.4` used.
- **Regression:** `fwd ~ const + D + H + D*H`, fit by `np.linalg.lstsq`, standard OLS homoskedastic
  covariance for standard errors. The `D*H` coefficient and its t-stat are the decision statistic.

## Results

| statistic | value |
|---|---|
| explore rows (panel) | 244,588 |
| `sum_open_interest` zero-artifact bars masked before RoC | 127 |
| z-score Q1/Q5 cuts | −1.1470 / +1.2925 |
| 24h OI RoC tercile cuts (lo / hi) | −0.01316 / +0.02037 |
| non-overlapping headline sample, n (D,H,fwd present, middle tercile excluded) | **1,133** |
| of which extreme (D≠0) | 482 |
| smallest D×H cell | 86 (D=+1, H=0) |

**Headline OLS (`fwd ~ const + D + H + D*H`, non-overlapping, tercile-split H):**

| term | coef | t |
|---|---|---|
| const | +0.000319 | 0.28 |
| D | +0.004976 | 2.48 |
| H | −0.000526 | −0.32 |
| **D·H (interaction)** | **−0.003317 (−33.2 bp-equiv)** | **−1.29** |

**Robustness (context only — median-split H, no middle-tercile exclusion, n=1,651):**

| term | coef | t |
|---|---|---|
| D·H_med (interaction) | −0.003441 (−34.4 bp-equiv) | **−1.65** |

**Fade payoff (D × fwd_return, bp) on extreme bars only, by High-OI state** (saved in
`cell_C1.7_cell_means.csv`):

| High-OI (H) | mean fade payoff (bp) | n |
|---|---|---|
| 0 (flat/falling) | **+49.48** | 189 |
| 1 (near local high) | **+16.33** | 293 |

Full headline regression table: `cell_C1.7_results.csv`. Robustness table:
`cell_C1.7_robustness_median_split.csv`. Plot: `plots/cell_C1.7_crowd_extreme_x_high_oi_interaction.png`.

## Verdict against the pre-registered rule

**REFUTED.** The headline interaction coefficient (D·H) is t = −1.29, which fails the |t| ≥ 1.5 bar
outright — no incremental lift is detected. The pre-registered rule also specified a second
refutation path (a statistically significant but wrong-signed coefficient), which is the more
informative way to read this result: **the coefficient is negative, not merely insignificant**, and
in the median-split robustness check (all bars kept, no exclusion) the same negative interaction
clears the significance bar in the wrong direction (t = −1.65). The descriptive cell means point the
same way without any regression machinery: on extreme crowd-ratio bars, the fade earns **+49.5 bp**
when OI is flat/falling but only **+16.3 bp** when OI is simultaneously near a local high — a 3x
*smaller* payoff exactly when the mechanism predicted a larger one.

## What worries me about this result — flagged, not dropped

1. **This is not a "no evidence either way" refutation — the point estimate runs the wrong way, and
   two independent constructions (tercile-split headline, median-split robustness) agree on sign.**
   The headline t=−1.29 alone would already refute under the plain "t<1.5" reading; the fact that a
   different, less-restrictive cut of the same OI variable pushes the same coefficient to a
   significant −1.65 makes this a genuine directional finding, not a underpowered null.
2. **The main effect (D) is intact and significant on its own (t=2.48, coef ≈ +49.8 bp-equiv over 12h)
   in the same regression that produced the negative interaction** — this regression is not somehow
   failing to find the fade at all; it finds the fade and then finds that adding leverage-buildup
   information on top *weakens* it rather than strengthens it. That is a specific, informative signal
   about which side bet failed, not a generic "underpowered" result.
2b. **Sample sizes are thinner than C1.4's own extreme-quintile cell (658 there vs 482 D≠0 here)**,
   because this row further splits on the OI tercile. The smallest D×H cell (86, at D=+1/H=0) is well
   above the pre-registered 30-per-cell inconclusive floor, so this is not flagged as underpowered,
   but a reader should note the interaction estimate rests on cells roughly a third the size of
   C1.4's own headline sample.
3. **The direction found here (leverage-buildup *weakens* the fade) suggests a different mechanism
   than the one in `CLAIMS.md`.** One plausible alternative, not tested here and offered only as a
   candidate for a future sub-claim, not a rescue of this one: when OI is simultaneously rising into
   a crowd extreme, the extreme may be driven by *fresh, still-active* directional flow (new leverage
   entering, consistent with the mechanism in **C4** — OI-price divergence/continuation) rather than
   by an already-maxed, immobile crowd — i.e., rising OI at a crowd extreme may signal the crowd
   still has incremental buying/selling power left (contradicting this mechanism's premise directly),
   while flat/falling OI at the same extreme is closer to the "genuinely stuck" state the mechanism
   describes. This is consistent with the direction of the numbers (lower OI-change performing
   *better*, not worse) but is a new observation, not something C1.7 was built to confirm.
4. **Cost sanity:** not applicable in the sense of a P&L claim — this row tests an interaction
   coefficient, not a stand-alone tradable spread. For scale, the low-OI cell's own mean fade payoff
   (+49.5 bp, n=189) is in the same ballpark as C1.4's own overall spread (44.67 bp) and would clear
   the same ~10-15 bp estimated round-trip cost mentioned there (`skills/04-costs.md` §4b — no
   measured spread exists in this dataset, so this remains an estimate); the high-OI cell's +16.3 bp
   is thinner and closer to that cost estimate, though still nominally positive. This comparison is
   descriptive context only, not a formal economics test (that is C1.9's job for the headline effect;
   no sub-claim currently owns the low-OI-subset economics question).

## What this means for C1

This mechanism's side bet **fails**, and fails in the direction that argues against the "maximally
tilted, no incremental buying power" story specifically: being simultaneously near a local high in
open interest does not add lift to the fade, it *subtracts* from it (49.5 bp → 16.3 bp, and a
regression interaction term that is negative in both the headline and robustness construction). This
does not by itself refute C1's headline effect (C1.4 already stands on its own, independent of this
row, at a thin t=2.14) — C1.7 tests one specific auxiliary prediction of the *stated reason* for the
effect, not the effect's existence. What it does say: the story "extreme crowd ratio + high leverage
= no one left to push price the other way" is not what this data shows: the fade is strongest exactly
when leverage is *not* being freshly built up. Combined with C1.4's already-flagged thin t-stat margin
and non-monotone quintile shape, and C1.6's stability question still open, this adds a third
independent reason to treat C1's mechanism narrative (not just its headline number) with caution
going into confirm.

## Files

- Rule (written first): `cell_C1.7_rule.md`
- Code: `cell_C1.7.py`
- Results tables: `cell_C1.7_results.csv`, `cell_C1.7_cell_means.csv`,
  `cell_C1.7_robustness_median_split.csv`
- Plot: `plots/cell_C1.7_crowd_extreme_x_high_oi_interaction.png`
