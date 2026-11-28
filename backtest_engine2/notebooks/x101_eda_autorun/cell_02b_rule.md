# cell_02b — pre-committed decision rule

**Written BEFORE cell_02b.py was written or run. Never edited after seeing the result.**

## This is a REDIRECT, not a rescue

C1b came back **REFUTED** in cell_02, on criterion (b): the PIT-clean Binance half-spread is positive
on only **5,636 of C1's 14,633 hours (38.52%)**, below the rule's 60% refuted trigger. That verdict
stands and is not revisited. This cell **cannot change it** and is pre-declared unable to: whatever
it finds, C1b's entry in the hypothesis update is REFUTED, and this file may not be cited as grounds
for re-reading that.

What this cell does is the step my instructions require *after* a refutation — *"then look at where
the data actually points"* — because cell_02 conflated two very different worlds into one number and
I cannot report C1b's result accurately until I know which one it is. `cell_02.py` filtered the
estimate with `half_pit > 0`, so a missing hour could be either:

- **World A** — the 168-hour input window genuinely lacks bars, so the estimate is `NaN`. The cost
  input does not exist. Nothing rescues C9; the hunt has no cost gate.
- **World B** — the input bars are all there, but `spread_source._abdi_ranaldo` clips its rolling
  mean at zero (`.clip(lower=0.0)`) and `sqrt(0) = 0`. The estimate *exists* and is **exactly zero**
  — the estimator degenerating on bars where the true spread is far smaller than hourly volatility.
  That is the failure mode `spread_source`'s own docstring warns about: *"there is no accurate OHLC
  spread estimate at intraday frequency."* The cost input exists; this particular **estimator** is
  the wrong tool, and C9 would need a different one.

Reporting "the cost side is missing on 61.5% of hours" when the truth is world B would be a false
statement about the data. That is the only reason this cell exists.

## Sub-claim under test

**C1b-i** (new) — *The cost side's 61.5% shortfall on C1's hours is the Abdi-Ranaldo estimator
returning a degenerate exact zero on bars that are present, not an absence of input bars.*

## Why it matters

It decides what C9's cost gate can be built from, and it decides which sentence about this data is
true. It does not decide whether C1b passed — that is settled.

## Second thing this cell settles, pre-committed here

The 5,636 hours where the estimator *is* positive have a median half-spread of **9.18 bp**
(round trip 18.4 bp). If world B holds, those survivors are the positive tail of a noisy,
mean-near-zero estimator that has been **selected on sign** — keeping only the draws that came out
positive is an upward-biased sample, not a measurement. A plausibility check settles it without
appeal to opinion: Binance BTCUSDT perp quotes on a **0.10 USDT tick**, so the narrowest possible
full spread is one tick and the half-spread floor is `0.05 / price * 1e4` bp. I state the comparison
rule before seeing it: if the surviving median exceeds the one-tick half-spread floor by **more than
20x**, the survivors are not a credible spread measurement and must not be used as a cost anywhere
downstream.

## Parameters

**No parameter is swept or selected.** The 168-hour window, the 1-hour knowability lag and the
0.10 USDT tick are all carried in unchanged from `cell_02_rule.md` and from the venue's contract
spec. Nothing here is chosen by looking at an outcome, so no PIT selection rule is owed.

## Test, named, with its source

**Flag-count classification / gap detection** — skill-14c Step-2 menu row *"Outliers exist beyond
`data_clamp`" → run-length of clipped bars; gap detection; flag-count summaries*. This is literally
that row's tool: count the **clipped** bars. Every one of C1's 14,633 hours is assigned to exactly
one of three classes on the **unfiltered** estimate:

| class | meaning |
|---|---|
| `NaN` | the 168h rolling window had too few input bars — input genuinely absent (world A) |
| `== 0` | window full, rolling mean of `x_t` was <= 0, clipped to zero — estimator degenerate (world B) |
| `> 0` | a positive estimate was produced |

Reported alongside: the share of the raw per-bar `x_t` terms that are negative (the mechanical driver
of the clipping), and the hourly-bar completeness of the input grid, so world A can be excluded on
its own evidence rather than by subtraction.

## Decision rule

Let `M = 14,633 − 5,636 = 8,997` — the hours that were not positive.

I will consider C1b-i:

- **SUPPORTED** if **>= 95%** of those `M` hours are `== 0` (clipped, window full) rather than `NaN`.
  Reading: the input exists, Abdi-Ranaldo is the wrong instrument for this venue at this frequency,
  and C9 must source a cost some other way.
- **REFUTED** if **>= 95%** of those `M` hours are `NaN`. Reading: the input is genuinely absent and
  no change of estimator helps.
- **INCONCLUSIVE** if the split is mixed — neither class reaches 95% — in which case both problems
  are real and both must be reported.

Separately and independently, the survivors are declared **not usable as a cost measurement** if
`median(positive half-spread) > 20 x (0.05 / median price * 1e4)` bp.

## What I expect

World B, decisively — I expect ~100% of the 8,997 to be exact zeros with a full input window, since
cell_02 already showed the 1-min bar grid is 99.89% complete and the hourly aggregation of a
complete minute grid cannot leave 61.5% of a 168-hour window empty. I also expect the survivors to
fail the tick-size check by a wide margin: a 9.18 bp half-spread on a ~$40,000 BTC is about $37 wide,
against a $0.10 tick, and no one has ever seen a $37-wide book on Binance BTCUSDT perp.

If that is what comes back, the honest statement to carry forward is not "we have no cost data" but
the sharper and more damaging one: **this hunt currently has no credible cost number at all** — the
shipped artifact is a post-TRAIN-anchored estimate of a different venue at 0.013x the level, and the
PIT-clean rebuild is a degenerate estimator whose only non-zero output is its own positive noise.
C9's cost gate would have to be built from something else entirely (published Binance perp taker
fees plus a quoted-spread source), and until it is, no downstream statement about whether this edge
survives costs can be made at all.
