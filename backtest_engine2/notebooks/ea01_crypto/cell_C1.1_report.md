# cell_C1.1 — report

**Session note:** this measurement was interrupted mid-session (hit a session limit) after the
result had already been computed and written to disk. Resuming per instructions: `cell_C1.1_rule.md`
and `cell_C1.1.py` were read only, not touched. Neither the rule nor the code was re-run to produce
this report — `cell_C1.1_results.csv` and `plots/cell_C1.1_ic_by_horizon.png` were both already
present on disk from the earlier run, with file timestamps consistent with the pre-registration order.
Per `TIMESTAMPS.tsv` (UTC, the authoritative filesystem record): `rule.md` 2026-09-20T11:15:30+00:00 →
`.py` 2026-09-20T11:15:55+00:00, `PRE_COMMIT_OK = YES`. The plot's title and per-bar numbers were checked
against the CSV and match exactly (6h −0.0633/n=238,469, 12h −0.0827/n=238,397, 24h −0.0777/n=238,253),
so the code was not re-run — nothing to reconcile.

## Sub-claim (SUBCLAIMS.md, row C1.1)

| id | claim | floor question | sub-claim | falsified if |
|---|---|---|---|---|
| C1.1 | C1 | existence | Raw Spearman IC between `count_long_short_ratio` z (7d) and forward return exists on explore, BTC, at the three horizons already logged | \|IC\| < 0.03 at all of 6h/12h/24h on explore, OR sign disagrees with `alpha_log.md:81`'s TRAIN sign at all three |

Belongs to claim **C1 — Retail-crowd fade**: an extreme all-account `count_long_short_ratio` predicts
a reversal of BTC's perp return over the next 6-24h.

## Test

`skills/14c-eda.md` floor question #1 (Existence), "X predicts forward Y" IC tool row — Spearman
correlation between a 7-day trailing causal z-score of the raw ratio and the forward return at three
fixed, pre-named horizons (6h/12h/24h), on BTC, explore window only (2020-09-01 → 2022-12-31),
`entry_lag=1`. Same design as `cell_C3.1` (C3's own existence row), for comparability. No swept
parameter belongs to this row: the 7-day z-lookback is fixed by `SUBCLAIMS.md`'s C1 PIT-rule table,
not swept here (other lookbacks are explore-only robustness reserved for other C1 cells).

## Result

| horizon | bars | n | Spearman IC | \|IC\| | clears 0.03 | sign matches TRAIN (−) | naive t (overlapping, context only) |
|---|---|---|---|---|---|---|---|
| 6h | 72 | 238,469 | −0.0633 | 0.0633 | True | True | −30.98 |
| 12h | 144 | 238,397 | −0.0827 | 0.0827 | True | True | −40.53 |
| 24h | 288 | 238,253 | −0.0777 | 0.0777 | True | True | −38.05 |

(source: `cell_C1.1_results.csv`, reproduced in `cell_C1.1.py`'s own printed output per the code on
disk)

All three horizons clear \|IC\| ≥ 0.03, and all three carry the same negative sign as
`alpha_log.md:81`'s TRAIN result (6h −0.0727, 12h −0.0874, 24h −0.0573). Max |IC| = 0.0827 at 12h.

## Verdict against the pre-registered rule

**SUPPORTED.** The rule required \|IC\| ≥ 0.03 at *at least one* horizon with sign matching TRAIN's
negative — that condition holds at *all three* horizons, which is stronger than the minimum bar the
rule set. This also clears the refutation clause's complement comfortably: refutation needed
\|IC\| < 0.03 at all three (false — all three clear it by 2-2.8x) or sign disagreement at all three
(false — sign agrees at all three).

## What this means for the claim

C1's existence floor question is answered: the raw ratio-vs-forward-return relationship exists in
explore, is directionally consistent with the earlier TRAIN discovery, and does not depend on which
of the three horizons is picked — none of the three sit near the 0.03 line, all are comfortably past
it. This existence result does not by itself establish tradable magnitude or survive costs; that is
a separate question already addressed for one horizon by `cell_C1.4` (12h quintile-spread fade,
non-overlapping spread 44.67bp, t=2.14, SUPPORTED with a thin margin) — this row is deliberately the
full-distribution IC check, not the portfolio-magnitude check, per the rule file's own note.

## Numbers that argue against / temper this result

- **The naive overlapping t-stats (−31 to −41) are not the decision rule and are flagged in the code
  itself as such.** 5-minute bars over 6-24h forward windows are heavily overlapping/autocorrelated,
  which inflates naive significance; the \|IC\| ≥ 0.03 magnitude bar exists specifically to sidestep
  that trap. Do not read these t-values as evidence beyond what the IC magnitude already says.
- **No cost comparison is meaningful at this stage.** This is a raw-IC existence test, not a P&L or
  spread-crossing claim, so there is no round-trip cost to net against here. The one place in this
  decomposition where cost matters is `cell_C1.4` (portfolio spread), where costs were already
  flagged as estimates (no measured spread in this dataset, per `skills/04-costs.md` §4b) — that
  caveat lives there, not duplicated here since C1.1 makes no P&L claim.
- **Coverage:** `count_long_short_ratio` is 97.85% covered in BTC discovery per `DATA_CARD.md` §1;
  usable n per horizon here (238,253-238,469) is consistent with that coverage after the 7-day
  warm-up and horizon-tail losses — no unexplained collapse.
- **Magnitude context, not part of the verdict:** the strongest horizon (12h, |IC|=0.0827) is the
  same horizon `cell_C1.4` used for its (thin-margin) portfolio result — consistent, but 12h being
  "best" here is reported as context only, not as the headline, per the no-cherry-pick rule.

## Files

- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C1.1_rule.md` (pre-existing, unchanged)
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C1.1.py` (pre-existing, unchanged)
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C1.1_results.csv` (pre-existing, unchanged)
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\plots\cell_C1.1_ic_by_horizon.png` (pre-existing, unchanged)
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\ea01_crypto\cell_C1.1_report.md` (this file, new)
