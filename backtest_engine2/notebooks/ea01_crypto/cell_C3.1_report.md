# cell_C3.1 — report

## Sub-claim tested

**C3.1** (existence, claim C3 — Funding-extremity reversal, `CLAIMS.md`): Raw Spearman IC between
`funding` (BTC, causal expanding z) and forward BTC perp return exists at 8h/24h/48h on explore.

**Falsified if:** |IC| < 0.03 at all three horizons on explore. Full rule, PIT construction and
supported/refuted criteria pre-registered in `cell_C3.1_rule.md` before this code was written.

## Test

Menu: `skills/14c-eda.md`, floor question #1 (Existence) + "X predicts forward Y" (Spearman IC at
multiple horizons).

- Funding z: expanding mean/std computed print-by-print on the raw 8-hourly BTC `funding` series
  (`min_periods=90`, ~30 days), using only that print and everything published before it — no
  lookahead, matching `SUBCLAIMS.md`'s pre-registered PIT rule for C3's z-construction.
- Aligned to the 5-minute BTC panel via `ffill` (last published value only) — same alignment
  `guard.panel(with_funding=True)` uses internally.
- Forward return via `G.forward_return(..., entry_lag=1)` at 96/288/576 five-minute bars (8h/24h/48h).
- Window: explore only, 2020-09-01 → 2022-12-31 (fixed boundary from `SUBCLAIMS.md`).
- Statistic: raw Spearman correlation on all overlapping 5-minute bars (this row asks about IC
  magnitude only, not a non-overlapping significance test — that is later rows' job).

## Result

| horizon | bars | n | Spearman IC | p-value | naive t (overlapping, informational only) | \|IC\| | clears 0.03? |
|---|---|---|---|---|---|---|---|
| 8h | 96 | 244,778 | -0.0032 | 0.109 | -1.60 | 0.0032 | No |
| 24h | 288 | 244,586 | -0.0087 | 1.5e-05 | -4.32 | 0.0087 | No |
| 48h | 576 | 244,298 | +0.0084 | 3.1e-05 | +4.17 | 0.0084 | No |

funding_z coverage in explore: 100.00% (funding has no comparable gap per `DATA_CARD.md` §3 — the
2022 top-trader blackout that constrains C1/C2 does not apply here). n at every horizon is
~244,300–244,800 out of 244,875 explore rows (only rows lost to the forward-return shift at the tail
of the window).

**Max |IC| across all three horizons = 0.0087 — roughly 3.5x below the 0.03 bar, at every horizon,
not just marginally.**

## Verdict against the pre-registered rule

**REFUTED.** |IC| < 0.03 at all three of 8h/24h/48h on explore (0.0032, 0.0087, 0.0084). The rule
required at least one horizon to clear 0.03 for "supported"; none does, and none is close — the
closest (24h, 0.0087) is under a third of the threshold.

## What this means for claim C3

C3.1 was the first, existence-level row of the C3 decomposition (`SUBCLAIMS.md` puts it before C3.2,
C3.3, ..., and gates confirm-opening at C3.5 on C3.1/C3.2/C3.8 passing). A raw, undirected Spearman
IC test between BTC funding's own expanding z and BTC's forward return, at exactly the three horizons
the claim names, finds no relationship of the size the claim needs — not "weak but present," but flat
by any conventional standard (|IC| under 0.01 at two of three horizons). This is a genuine
existence-level refutation of C3, not a downstream nuance (shape, mechanism, cost). Per the EDA skill
(`14c-eda.md` Step 3.2): "If refuted for an atomic claim that the hypothesis cannot survive without,
stop the hunt and report." C3.1 is exactly that atomic claim for C3 — the effect must first exist as
a raw correlation before any threshold rule, mechanism check, or confirm spend is worth pursuing on
top of it.

## What worries me about my own result (report even though it argues for the same verdict)

- **Sign instability across horizons.** 8h and 24h are (weakly) negative, consistent with the
  claimed reversal direction (high funding -> price falls). But 48h flips positive. If there were a
  real, monotonically-decaying reversal effect I would expect the sign to be consistent even as
  magnitude decays toward zero at longer horizons — a sign flip at the longest horizon looks more
  like noise wobbling around zero than a decaying real effect. This argues the refutation is not an
  artifact of an unlucky horizon choice; it looks like there is genuinely nothing there across the
  whole 8–48h band the claim names.
- **The 24h and 48h p-values are formally "significant" (p<0.0001) despite the IC itself being tiny.**
  With n≈244,000 overlapping 5-minute bars, even a correlation of 0.008 clears a naive p<0.05 easily
  — this is the classic large-n trap the rule was built to guard against by setting the bar at
  |IC|>=0.03 rather than at p<0.05. I flag this explicitly so the p-values are not later mistaken for
  evidence of an effect: statistically-detectable-from-zero and economically-meaningful are different
  claims here, and this row's own threshold was chosen precisely to require the latter.
- **Overlapping bars inflate correlation persistence, not shown here as inflating IC itself** — the
  reported "naive t" column is explicitly flagged inconclusive/informational only in the rule and is
  not part of the decision; it is not a valid significance test given massive autocorrelation in
  overlapping 5-minute windows over 8–48h horizons. I did not use it to decide anything; it is shown
  only so a reader does not mistake the tiny IC for something a large t-stat is compensating for.
- **This does not by itself kill the entire fire-triangle/threshold framing of C3** (C3.5's ±1.5σ
  threshold rule tests something more specific — return conditional on being past a discrete
  threshold, not the full-range linear correlation). A raw linear/rank correlation across the whole
  distribution being flat is compatible with a real effect concentrated only in the extreme tail
  (the shape question, C3.6). But C3.1 as written is a raw, whole-distribution IC test, and by its own
  pre-registered rule it is refuted. If C3.6's tail-only shape test later shows something, that is a
  new observation for the planner to weigh — not a rescue of this row.

## Cost

Not applicable to this row — C3.1 is an existence/correlation check, not a P&L or spread comparison.
Per `04-costs.md` §4b, cost comparison belongs to C3.9 (economics), downstream and conditional on
C3.5 surviving first.

## Files

- `cell_C3.1_rule.md` — pre-registered rule (written first)
- `cell_C3.1.py` — code
- `cell_C3.1_results.csv` — result table
- `plots/cell_C3.1_ic_by_horizon.png` — plot (titled with the takeaway and the number)
