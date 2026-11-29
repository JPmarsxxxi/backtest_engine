# cell_C5.1 — report

## Sub-claim tested

**C5.1** (claim C5 — taker-flow momentum, floor question: existence): `sum_taker_long_short_vol_ratio`
has genuine bar-to-bar variance and is not dominated by the ~14-28% missingness (BTC 86.06%/ETH
72.71%) in a way that would bias a naive forward-fill. **Falsified if:** forward-filled bars, if
included, change the headline sign relative to missing-bars-excluded.

Full pre-registered rule: `cell_C5.1_rule.md` (written before `cell_C5.1.py`).

## Test

Off-menu — no single row of `skills/14c-eda.md`'s Step-2 tool table covers "does missingness bias a
naive fill." Built from decomposition-floor question **#1 Existence**, the same floor item C4.1 used
for `sum_open_interest`, extended with the specific forward-fill sign-bias check this sub-claim's
falsification text names. Two parts, both BTC, explore only (2020-09-01 → 2022-12-31):

- **Part A — genuine variance:** on non-missing raw ratio values, distinct-value count, std, and a
  "stuck-repeat" share (fraction of non-missing bars exactly equal to the immediately preceding
  non-missing bar — a snapshot-style column would show high repeat share even with many distinct
  values overall).
- **Part B — missingness-bias:** Spearman ρ between the raw ratio and forward return, at all four
  pre-registered C5 horizons (5/15/30/60 min, entry_lag=1), computed two ways: **excluded** (NaN rows
  dropped, i.e. missing bars never enter the correlation) vs. **filled** (`ratio.ffill()`, unlimited —
  the naive, worst-case forward-fill the falsification text describes). Per `SUBCLAIMS.md`'s own C5
  PIT-rule ("no single horizon pre-registered... full curve, no single headline number"), the sign
  comparison is run at all 4 horizons separately, not collapsed to one pick.

## Numbers

**Part A:**

| metric | value | floor/threshold |
|---|---|---|
| bars in explore window | 244,588 | — |
| coverage (non-missing) | 84.76% | (card: BTC 86.06% over full discovery; explore-only window differs slightly, expected) |
| distinct non-missing values | 207,242 | ≥ 50 |
| std (raw, non-missing) | 0.4939 | > 0 |
| stuck-repeat share | 0.005% | refute if ≥ 50% |

**Part A: PASS** — this is a continuously-moving flow ratio, not a step function or rarely-updated
snapshot.

**Part B — Spearman ρ, ratio vs forward return, excluded vs naive-filled:**

| horizon | ρ excluded (n) | ρ filled (n) | sign agree? |
|---|---|---|---|
| 5 min | −0.01242 (n=207,315) | −0.01075 (n=244,586) | yes |
| 15 min | −0.02319 (n=207,313) | −0.02041 (n=244,584) | yes |
| 30 min | −0.00938 (n=207,310) | −0.00816 (n=244,581) | yes |
| 60 min | −0.00626 (n=207,304) | −0.00541 (n=244,575) | yes |

All four horizons clear the pre-registered noise floor (|ρ| ≥ 0.005) and n floor (≥2,000) in both
treatments, so all four count as meaningful comparisons. **No sign flip at any horizon** — the
naive-filled ρ is consistently a touch smaller in magnitude than the excluded ρ (the forward-filled
bars slightly dilute the signal, as expected from adding stale/duplicated readings), but the sign and
rough shape of the curve are unchanged.

## Verdict against the pre-committed rule

**Part A** passes (distinct ≥ 50, stuck-repeat 0.005% ≪ 50%, std > 0).
**Part B**: sign agrees between excluded and naive-filled at all 4/4 meaningfully-estimated horizons
— zero flips.

**SUPPORTED.** `sum_taker_long_short_vol_ratio` has genuine bar-to-bar variance, and a naive
forward-fill through its ~15% missingness in this window does **not** change the sign of its
relationship with forward return at any of the four pre-registered horizons. This clears the
existence gate for C5.3 ("the effect").

## What this means for claim C5

C5.1 says nothing about whether the ratio actually predicts returns usefully — only that the input is
not degenerate and that the specific missingness-handling risk named in this row (a naive fill
flipping the answer) does not materialize here. It is now clear to proceed to C5.2 (impostor, already
run separately) and C5.3 (the effect) without a data-quality veto from this row. Note, however, that
**all four ρ values are consistently negative** — i.e. in the excluded-bars treatment, on the raw
un-smoothed ratio, the sign is a **reversal**, not the momentum/continuation direction C5's stated
mechanism predicts. That is a live tension for C5.3 to adjudicate directly (with proper significance
testing and Bonferroni correction across the 4 horizons), not something resolved or glossed over here
— C5.1 only tests existence and fill-robustness, not direction of the effect.

## The number that worries me

The sign consistency (0/4 flips) is clean, but two things are worth carrying forward rather than
quietly dropping:

1. **Every one of the four raw-ratio correlations is negative**, opposite to the momentum/continuation
   direction the claim's mechanism describes (aggressive taker imbalance should predict continuation,
   i.e. a positive sign). This is not what C5.1 was designed to test (that is C5.3's job, on
   Bonferroni-corrected significance), but it is visible in this cell's own output and should not be
   held back from the reader: the raw, unconditioned relationship here looks like reversal, not
   momentum, at all four horizons, in this explore window.
2. **Coverage in the explore window (84.76%) is slightly below the card's full-discovery BTC figure
   (86.06%)** — expected, since explore excludes the 2023 tail of the sample, but noted so the two
   numbers are not mistaken for a discrepancy.

## Cost

Not applicable — this is an existence/data-quality gate, not an effect or economics test. No P&L, no
cost comparison required at this row (C5.8 is the economics row for this claim).

## Plot

`plots/cell_C5.1_variance_and_fillbias.png` — left: histogram of the raw non-missing ratio (0.1%/99.9%
clipped for display only; Part A's reported stats use the unclipped series), titled with the distinct
count and stuck-repeat share. Right: grouped bar chart of Spearman ρ at each of the four horizons,
excluded (blue) vs naive-filled (red), with the ±0.005 noise floor marked — visually, the two bars at
each horizon sit on the same side of zero, confirming no sign flip.

## Files

- `cell_C5.1_rule.md` — pre-registered rule, written first.
- `cell_C5.1.py` — code, run end-to-end, output above.
- `cell_C5.1_results.csv` — full per-horizon/per-treatment Spearman results.
- `plots/cell_C5.1_variance_and_fillbias.png` — plot.
