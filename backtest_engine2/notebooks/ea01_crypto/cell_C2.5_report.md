# cell_C2.5 — report

## Sub-claim tested

**C2.5** (coverage gate, claim C2 — Smart-money/retail divergence, `CLAIMS.md`):
> Formal count of coverage-matched bars (both columns present) inside explore and confirm separately
> — this must be reported before any other C2 row is read as conclusive, given the 2022 blackout.

## Test

Off-menu relative to `14c-eda.md`'s Step-2 tool table (a raw coverage count is not a relationship
test) and not one of the ten decomposition-floor questions — it is a claim-specific gate
`SUBCLAIMS.md` inserted ahead of C2.3/C2.7 because C2's design turns on a column
(`sum_toptrader_long_short_ratio`) with a documented 2022 blackout (`DATA_CARD.md` §1). Method, exactly
as pre-registered in `cell_C2.5_rule.md` (written before this code ran): the **headline** number is the
**z-eligible** coverage-matched count — C2.1's own construction (7-day trailing causal window,
`min_periods=288` per leg, both `count_long_short_ratio` and `sum_toptrader_long_short_ratio`) —
because that is what C2.3/C2.4/C2.7 actually need to compute a divergence sign, not merely a raw
print. **Raw non-null presence** (via `guard.declare_split`, built for exactly this split) is reported
as a secondary, more permissive figure. BTC is the operative test (the sub-claim's own falsification
text names "(BTC)"); ETH is reported as context only, feeding C2.6, never this row's verdict. Explore
= 2020-09-01 → 2022-12-31 inclusive, confirm = 2023-01-01 → seal (effectively 2023-03-19). Data loaded
only through `guard.panel()` and `guard.declare_split()`.

## Numbers

| coin | window | raw both-present (n) | raw coverage % | z-eligible coverage-matched (n) |
|---|---|---|---|---|
| **BTC** | explore | 152,731 | 62.37% | **151,558** |
| **BTC** | **confirm** | **22,463** | **100.00%** | **22,463** |
| ETH (context) | explore | 21,908 | 19.21% | 20,735 |
| ETH (context) | confirm | 22,463 | 100.00% | 22,463 |

BTC confirm has 22,464 total 5-minute bars in the window; 22,463 of them are z-eligible coverage-matched
(one bar short of the full count — see caveat below). `guard.declare_split`'s default 60%-usable floor
does **not** refuse either window for BTC.

## Verdict against the pre-committed rule

**SUPPORTED.** Confirm-window z-eligible coverage-matched n (BTC) = **22,463**, which clears the
500-bar floor by roughly **45×**. This is not a borderline read: raw presence and the stricter
z-eligible construction agree exactly (both 22,463/22,464, both effectively 100%), so there is no
definitional ambiguity driving the verdict either way. **C2.7 (the confirm-eligible row) is cleared to
attempt a real, adequately-powered test when it runs** — the 2022 blackout that motivated this gate
does not carry into confirm at all; by 2023-01-01 both legs have been at full coverage for over two
weeks (recovery began 2022-12-14/15, per `cell_C2.1_report.md`), so confirm opens already outside the
blackout-recovery transient, not mid-recovery.

## The number that worries me

None of the coverage numbers themselves are worrying — this is the opposite of a marginal result,
confirm is essentially fully covered. What is worth flagging instead:

1. **This says nothing about the direction or stability of the effect, only its data adequacy.**
   C2.5's SUPPORTED verdict clears the "is there enough data" gate; it does not touch C2.1's own
   flagged caveat that the *disagreement rate itself* trended upward across explore (26% → ~80% by
   Dec 2022, per `cell_C2.1_report.md`), nor C2.2's flagged caveat that raw-level persistence dipped
   below its own supported threshold in three explore months. A fully-covered confirm slice could still
   sit in a regime where the divergence rate or persistence looks nothing like most of explore — this
   cell cannot see that, and should not be read as vouching for it.
2. **Whether confirm is "spendable" at all right now is a genuine open question this cell does not
   resolve.** Per `SUBCLAIMS.md`'s confirm-boundary section, confirm is meant to open at row C3.5. In
   this run, `C3.5` is marked `NOT RUN — premise refuted by C3.1 (whole-distribution) and C3.6
   (tail-only)` in `RUN_STATE.json` — i.e. C3's own confirm-opening row never substantively touched
   confirm data because its explore-side premise died first. This cell proceeded anyway, on the
   reading (stated in `cell_C2.5_rule.md`, written before running) that a coverage *count* is a
   different kind of "spend" than an effect test, and that `SUBCLAIMS.md`'s own dependency table backs
   this by listing no `C3.5` dependency for C2.5 specifically (unlike C2.7, which does list it). I am
   not certain this reading is the one a stricter reader would take, and flag it explicitly rather than
   silently assuming it is fine: **if the run's owner disagrees, this row's numbers should be treated
   as computed-but-not-yet-authorized-for-confirm-spend**, and C2.7 should still wait for an explicit
   confirm-opening decision regardless of what this cell found.
3. **One bar's worth of discrepancy.** BTC confirm has 22,464 total bars but only 22,463 are z-eligible
   — a single bar (almost certainly the very first bar of confirm, 2023-01-01 00:00 UTC, whose 7-day
   trailing window's own head end sits exactly at the boundary) fails the `min_periods=288`
   requirement. Immaterial to the verdict (22,463 vs 22,464 changes nothing), but noted for
   completeness rather than silently rounded away.

## Cost / economics

Not applicable — this is a pure data-adequacy/coverage count, no position or return is computed here,
same treatment as C2.1 and C2.2's own "not applicable" cost sections.

## What this means for the claim

C2's confirm-eligible row (C2.7) is **not** data-starved: the 2022 top-trader blackout that runs
through most of explore is fully resolved by the time confirm opens, and BTC confirm has ~22,500
coverage-matched bars available, several months' worth at 5-minute resolution — an order of magnitude
above the 500-bar adequacy floor. This removes one possible excuse for a weak or noisy C2.7 result
(low n): if C2.7 comes back weak, it will not be because confirm lacked data. ETH's confirm-window
coverage is, perhaps surprisingly, also ~100% (22,463/22,464) — a genuinely new observation, since
`DATA_CARD.md` and `CLAIMS.md` describe ETH top-trader coverage as thin (~3 usable months) in the
*discovery* window overall, but that thinness is concentrated in 2022, not in the Jan-Mar 2023 tail.
This is worth flagging as a candidate correction to how "ETH top-trader coverage" gets described
downstream: **the discovery-wide 32.51% figure understates how covered ETH's confirm slice
specifically is** — a new observation for whoever runs C2.6, not something this row's verdict rests on.

## Still untested (what a later pass would have to do to overturn this)

- Whether the run is actually authorized to have touched confirm data yet, given C3.5's own
  premise-refuted, not-run status (see caveat #2 above) — a process question, not a data question, and
  outside this cell's ability to adjudicate.
- Whether the divergence rate and top-trader persistence properties (C2.1, C2.2's own subject matter)
  hold up on the confirm slice the same way they did in most of explore — this cell only establishes
  that there is enough data to ask the question, not what the answer is.

## Files

- `notebooks/ea01_crypto/cell_C2.5_rule.md` — pre-registered rule (written first)
- `notebooks/ea01_crypto/cell_C2.5.py` — code
- `notebooks/ea01_crypto/cell_C2.5_results.csv` — summary table
- `notebooks/ea01_crypto/plots/cell_C2.5_coverage_matched_explore_confirm.png` — monthly z-eligible
  coverage-matched bar counts, tail of explore through all of confirm
- `notebooks/ea01_crypto/cell_C2.5_report.md` — this file
