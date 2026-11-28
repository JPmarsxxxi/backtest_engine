# cell_C1.4 — report

## Sub-claim tested

`SUBCLAIMS.md` row **C1.4** (floor question: "the effect"): *7d-z quintile portfolio (top vs bottom
quintile, fade direction) forward return, 12h horizon, explore only.* Falsified if mean spread <5bp
OR t<2 on explore. Belongs to **C1 — Retail-crowd fade** (`CLAIMS.md`).

## Test

Menu: `skills/14c-eda.md`, floor question #5 ("the effect"), combining the "X predicts forward Y"
(IC-at-horizon) tool row with the "X is monotone in Y" quantile-sort machinery, applied at the two
extreme buckets. Full construction pre-registered in `cell_C1.4_rule.md` before any code was written:

- `count_long_short_ratio` (BTC), 7-day **trailing causal** z-score (2016 bars, min_periods=288) —
  the pre-registered lookback from `SUBCLAIMS.md`'s C1 PIT-rule table (not swept here).
- Quintile boundaries computed **once from the full explore-window distribution** of that z-score
  (a portfolio-sort construction; documented explicitly in the rule file as a design choice, since
  C1's PIT table only fixes the z-lookback, not the quantile-cut method).
- Forward return: 144 bars = 12h, `entry_lag=1` (guard-enforced minimum).
- Window: explore only, 2020-09-01 → 2022-12-31.
- Fade portfolio defined **before running**: long Q1 (lowest z / most net-short crowd) minus short
  Q5 (highest z / most net-long crowd) — the direction implied by the claim's mechanism and by the
  already-logged TRAIN sign (`alpha_log.md:76-101`, negative IC).
- Decision statistic: **non-overlapping** sample (one observation per 144-bar/12h window) to avoid
  the serial-correlation inflation that comes from computing a 12h forward return on every 5-minute
  bar. The full overlapping sample is also reported, but only as context, per the rule file.

## Results

| statistic | value |
|---|---|
| explore rows (panel) | 244,875 |
| usable rows (z & fwd both present) | 238,397 |
| `count_long_short_ratio` coverage, discovery | 97.85% |
| **Non-overlapping decision sample, n** | **1,656** (329 in Q1, 329 in Q5) |
| Q1 mean fwd 12h return | +23.65 bp |
| Q5 mean fwd 12h return | −21.03 bp |
| **Fade spread (Q1 − Q5), non-overlapping** | **+44.67 bp** |
| **Welch t-stat, non-overlapping** | **2.14** (p = 0.033) |
| [context only] full overlapping sample spread | +62.57 bp |
| [context only] naive overlapping t-stat | 35.50 (inflated — not the decision stat) |

Quintile-by-quintile mean forward return (non-overlapping sample, bp): Q1 +23.65, Q2 +32.77, Q3
−2.58, Q4 −19.71, Q5 −21.03.

## Verdict against the pre-registered rule

**SUPPORTED**: spread = 44.67 bp ≥ 5 bp bar, **and** t = 2.14 ≥ 2 bar. Both legs of the
supported/refuted rule clear, so the row is supported, not refuted.

## What worries me about this result — flagged, not dropped

1. **The t-stat clears the bar by only 7%.** 2.14 vs a 2.00 threshold is a thin margin. This is a
   pre-registered rule and the number is what it is, but a reader should not treat "supported" here
   as a comfortable margin — a small change in window boundary, min_periods, or the non-overlap
   phase offset (which 5-minute bar within the first 144 is chosen as the anchor) could plausibly
   flip this call. I did not re-run alternate phase offsets — that would be a new look, not part of
   this pre-registered cell — but it is the first thing I would check if this claim proceeds further.
2. **The overlapping-sample t-stat (35.50) is wildly larger than the non-overlapping one (2.14) for
   the same effect.** This is exactly the inflation the rule file anticipated and is why the
   overlapping number was pre-declared as context-only, not the decision stat — but it is reported
   here explicitly because a naive reader who grabbed the overlapping number instead would call this
   an overwhelmingly strong effect, when the real, non-overlapping-corrected signal is much weaker
   (still supported, but barely).
3. **Non-monotonicity: Q2 (+32.77 bp) is bigger than Q1 (+23.65 bp).** The fade spread is measured
   at the two extreme quintiles as instructed, and that comparison passes — but the effect is not a
   clean straight line from Q1 to Q5 (Q2 > Q1 defeats a strictly monotone story). Q3 is near zero,
   Q4 and Q5 are similar and both negative. This is exactly the kind of shape question C1.5 exists to
   test formally with a proper linear-vs-decile-dummy comparison; flagging it here as a caveat on
   "the effect" being clean, not as a re-litigation of C1.4's own binary pass/fail.
4. **Cost sanity (required disclosure, `skills/04-costs.md` §4b / `DATA_CARD.md` rule 6): there is no
   measured spread in this dataset.** A rough, stated estimate: Binance USD-M perpetual taker
   commission is ~4 bp per side (~8 bp round trip) plus an unmeasured bid-ask half-spread — no
   quote data exists here to estimate it properly, so this is a placeholder, not a measurement. Even
   a generous all-in round-trip estimate (commission + a few bp of assumed spread, call it 10-15 bp)
   is comfortably below the 44.67 bp gross spread found here. This is **not** the formal economics
   test — that is C1.9's job, using the `data-hygiene.md` §4b spread-estimation method properly — but
   it is stated now because I am reporting an edge number and the instructions require the comparison
   to be visible next to it, not deferred silently.

## What this means for C1

This is the "the effect" row for C1, and it clears its pre-registered bar on the same discovery
(TRAIN) window that `alpha_log.md` already found the reversal in. It is **not** new evidence that
the effect will hold going forward — `CLAIMS.md` is explicit that this run's discovery window **is**
the TRAIN window the original positive result came from, and that the effect inverted sign on VAL
(2023-03-25 → 2023-11-30, outside this run entirely). C1.4 confirms the TRAIN-side magnitude is
economically non-trivial (44.67 bp gross at 12h) and statistically significant at the pre-registered
bar, but only just — the thin t-stat margin (point 1 above) and the non-monotone shape (point 3)
are reasons for caution that should carry into C1.6 (stability across explore sub-periods) and
C1.10 (rolling IC drift), which test exactly whether this in-sample result is fragile.

## Files

- Rule (written first): `cell_C1.4_rule.md`
- Code: `cell_C1.4.py`
- Results table: `cell_C1.4_results.csv`
- Plot: `plots/cell_C1.4_quintile_spread.png`
