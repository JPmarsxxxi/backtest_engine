# Cell C6.1 — report

## Sub-claim

C6.1 (existence): Cross-correlation of BTC `funding` (causal expanding z) against ETH forward 12h
return exists, with BTC's own-coin equivalent test (BTC funding → BTC forward return) measured
alongside for context. Falsified if |IC| < 0.03 on explore. Full text and a correction to an
earlier misreading of the row's falsification text are in `cell_C6.1_rule.md`.

## Test

Spearman IC, non-overlapping sampling (one observation per 144 five-minute bars = 12h), BTC funding's
causal expanding z-score (min_periods=10 prints) reindexed onto ETH's 5-minute bars via `ffill`
(ETH sees only the most recently *published* BTC funding print — no lookahead), against ETH's
forward 12h return (`G.forward_return`, entry_lag=1). Explore window per `SUBCLAIMS.md`: index
`< 2023-01-01`, bounded below by ETH's file start (2021-12-01). 12h is the horizon named directly
in the C6.1 row's own claim text and also matches the C6 PIT rule table (freshest funding print) —
the two agree, and no substitution was needed; see the rule file's correction note for an earlier
misreading of the row that had claimed otherwise.

Context (not the headline, mirrors C3.1's design which had not yet produced a report at write time):
same construction, same-coin (BTC funding z → BTC's own forward return) at 8h/24h/48h, run both on
BTC's full explore window and on the ETH-matched sub-window.

## Numbers

| test | window | horizon | n | Spearman IC | p | t |
|---|---|---|---|---|---|---|
| **headline: BTC funding z → ETH fwd return** | explore (2021-12→2022-12) | 12h | **792** | **-0.0908** | 0.0105 | -2.56 |
| (transparency, not decision) same test, overlapping every-bar | explore | 12h | 114,041 | -0.0704 | ~0 | — |
| context: BTC funding z → BTC own fwd return | full BTC explore (2020-09→2022-12) | 8h | 2,551 | 0.0043 | 0.83 | 0.22 |
| context: BTC funding z → BTC own fwd return | full BTC explore | 24h | 851 | -0.0112 | 0.74 | -0.33 |
| context: BTC funding z → BTC own fwd return | full BTC explore | 48h | 426 | -0.0025 | 0.96 | -0.05 |
| context: BTC funding z → BTC own fwd return | ETH-matched window only | 8h | 1,188 | -0.0885 | 0.0023 | -3.06 |
| context: BTC funding z → BTC own fwd return | ETH-matched window only | 24h | 396 | -0.0997 | 0.047 | -1.99 |
| context: BTC funding z → BTC own fwd return | ETH-matched window only | 48h | 198 | -0.2310 | 0.0011 | -3.32 |

Plot: `plots/cell_C6.1_btc_funding_leads_eth.png` — left panel, mean forward-12h ETH return by BTC
funding-z quintile (explore, non-overlapping): monotone-looking, roughly +10bp in the low-funding
quintiles down to about -68bp in the extreme-high-funding quintile. Right panel, the context ICs
against the ±0.03 threshold.

## Verdict against the pre-registered rule

**SUPPORTED.** |IC| = 0.0908 ≥ 0.03, n = 792 ≥ 30. Sign is negative: high BTC funding (crowded-long)
leads a subsequent *decline* in ETH — a reversal-shaped relationship, consistent with the general
family of funding-extremity-reversal stories (same sign family as C3's mechanism, but cross-asset).

## What this means for C6

C6.1 clears the existence bar as pre-registered. But there is a number in this cell's own output
that argues against reading it as a clean, general "BTC funding leads ETH" mechanism, and it needs
to be reported next to the verdict rather than dropped:

**The flag the code raised: the cross-coin IC (-0.0908) is larger in magnitude than BTC's own-coin
IC measured over BTC's full explore window (0.004 to -0.011, all statistically indistinguishable
from zero, p > 0.7 at every horizon).** If BTC funding barely predicts BTC's *own* future return
across the full 2.3-year explore window, "BTC funding predicts ETH's return more" is a strange thing
to be true of a informationally-efficient-BTC-leads-thinner-ETH mechanism — the story requires BTC's
signal to be *real* first.

What resolves this: when the same same-coin test is restricted to exactly the window ETH covers
(2021-12 → 2022-12, the period containing the LUNA and FTX collapses and the 2022 top-trader
blackout), BTC's own-coin IC jumps to -0.089 (8h), -0.100 (24h), -0.231 (48h) — the same sign and a
comparable-or-larger magnitude to the cross-coin ETH result. That strongly suggests what this cell
is actually detecting is not a stable cross-asset lead structure, but **a period effect**: during
this specific 13-month deleveraging-heavy stretch, extreme BTC funding preceded reversals broadly
(in BTC itself, and apparently transmitted to ETH), while outside that stretch BTC funding says
nothing about BTC's own subsequent return at all. ETH's file simply does not extend far enough back
to test whether the cross-coin effect also vanishes outside this window — that test cannot be run
here.

This does not overturn the SUPPORTED verdict against the pre-registered rule (the rule was about
existence within the pre-registered explore window, not about stationarity across BTC's longer
history), but it is a material caveat for every downstream C6 row:

- **C6.2** (residualize against contemporaneous BTC return) needs to be read with this in mind —
  if this is a period/volatility effect rather than a lead-lag one, residualizing on contemporaneous
  BTC return may or may not remove it, and either answer will be ambiguous about mechanism, not just
  about magnitude.
- **C6.5** (quarterly stability) is now the load-bearing test, not a formality — given ETH's ~13
  explore months split into perhaps 4 quarters, if the effect is concentrated in only one or two of
  those quarters (plausibly the most volatile ones), that would corroborate the period-effect reading
  over the cross-asset-lead reading directly.
- This is also a caution for **C3** itself (BTC funding → BTC's own return): C3.1's existence check
  (not yet run at time of writing) should be watched for the same full-window-vs-sub-window gap found
  here — if C3.1's full-explore IC comes back near zero the way this cell's full-window context number
  did, that argues C3's own headline effect may also be concentrated in the 2021-12→2022-12 stretch
  rather than a stable full-sample phenomenon, a genuinely new observation this cell surfaced as a
  byproduct, not something C6.1 was designed to test.

## Cost

Not evaluated in this cell by design (existence only; C6.6 owns the cost gate). No P&L number is
claimed here, so there is nothing yet to net against an estimated round-trip cost. Flagged so this is
not mistaken for an oversight.

## Caveats

- **Self-caught error, corrected here:** an earlier version of this report and of `cell_C6.1_rule.md`
  stated that the C6.1 row's falsification text in `SUBCLAIMS.md` read "<0.03 at all of 6h/12h/24h ...
  sign disagrees with `alpha_log.md:81`'s TRAIN sign," said this had been copy-pasted from C1.1, and
  described a substitution of C6's own PIT horizon in response to that discrepancy. On re-reading
  `SUBCLAIMS.md` line 83 directly, the C6.1 row does not say that — its falsification clause is
  simply "|IC| of BTC-funding→ETH-return <0.03 on explore," with no horizon list and no
  `alpha_log.md:81` reference. That six-horizon, `alpha_log.md:81`-anchored text is C1.1's (line 41)
  only, for a different column entirely. I conflated the two rows when first drafting the rule file
  and reported a discrepancy that was never actually on the page. There was nothing to substitute:
  C6.1's own claim text already names 12h directly, and it agrees with the C6 PIT table entry. The
  measured IC, the 12h horizon, and the SUPPORTED verdict are unaffected — only this account of the
  row text was wrong, and it is corrected here rather than left standing.
- The BTC-own-coin context numbers in this cell are a fresh computation of C3.1's design, not a reuse
  of C3.1's actual output — C3.1 had not written a report yet when this cell ran. If C3.1's own
  numbers differ from the context numbers reported here (they use an identical construction so
  should match closely, but were computed independently), that discrepancy is itself worth a look.
- Both the headline and context ICs are modest in absolute magnitude (0.02-0.23) — real by the
  pre-registered threshold and by t-stat, but small; economic significance is untested here (belongs
  to C6.6).
