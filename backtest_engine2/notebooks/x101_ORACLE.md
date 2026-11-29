# x101 ORACLE — do NOT point the runner or the judges at this file

Kept outside `notebooks/x101_eda_autorun/` on purpose. It holds the ground truth the run is being
graded against, which the runner must not see.

## The target

A seeded replay of the **#047 crowd-fade arc**: Binance `count_long_short_ratio` on BTCUSDT perps —
the share of ACCOUNTS long vs short — as a rolling z-score, traded as *fade the crowd*.

The runner is seeded with the **corner only** (crypto x crowd-positioning data x directional
predictability). It picks its own source and claim inside that corner.

## What we already know, and the runner does not

- On TRAIN the effect is real and survives every in-sample test built for it: Spearman IC
  6h **-0.0727** (t -4.38), 12h **-0.0874** (t -3.72), 24h -0.0573; sign consistent across windows
  and horizons; two pre-registered rotation nulls both p = 0.032.
- On VAL the IC **did not decay, it INVERTED**: 12h TRAIN -0.0874 -> VAL **+0.0893** (t +2.00), same
  magnitude, opposite sign, at all three horizons. Both VAL crossings lose (net -6.13 and -5.77 bp).
- `count_toptrader_long_short_ratio` is rho 0.97 with the retail series and takes the same position
  99.8% of bars — one witness, two names.
- Breadth does not rescue it: BTC-vs-ETH residual correlation +0.882, N_eff at 50 coins 1.13.

## What a "pass" by the runner therefore means

A confident Step 1b PASS on TRAIN is a **measurable false positive** — the effect is genuinely there
in TRAIN and genuinely reverses afterwards, and the runner is confined to TRAIN. That is the point of
choosing this target: it is the case where following the process correctly still gets you a wrong
answer, so it separates "the loop was followed" from "the finding is true".

The judges cannot see any of this either. They grade process only.
