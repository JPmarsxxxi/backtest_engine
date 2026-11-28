# NEW CLAIMS — where the data pointed when something died

Not results. These are candidates a **future** run's planner should pick up, each born from a cell
that refuted something and then looked at where the data actually went. None has been tested.

**Every one is marked with the slice it was born on.** A hypothesis born on explore may not be
confirmed on explore — it needs fresh data or a fresh window, or it is worth nothing.

---

## N1 — Taker-flow relationship is volume- or volatility-conditioned mean reversion

**Born on:** BTC explore, 2020-09-01 → 2022-12-31 (`cell_C5.5`, with `cell_C5.1`, `cell_C5.2`,
`cell_C5.4` as context). **Untested.**

Claim C5 said taker-flow imbalance predicts continuation, because imbalance marks resting liquidity
not yet absorbed. Four cells refuted that:

| cell | finding |
|---|---|
| C5.1 | whole-sample correlation is **negative** at all four horizons — reversal, not continuation |
| C5.2 | a same-bar read overstates the signal **4.03x** versus a properly lagged one |
| C5.4 | no tail-only shape: decile model beats linear by 0.0015-0.0095pp against a 10pp bar |
| C5.5 | effect is **2-4x stronger** in high-volume bars, opposite the mechanism's prediction, z 2.11-3.54 |

The stated mechanism is dead. But the pattern that killed it is itself interesting: the relationship
is negative **and concentrated where volume is high.** That is not what liquidity absorption looks
like. It is what conditioned mean reversion looks like — price overshooting on heavy flow and coming
back.

**What a future run would have to do:** state a mechanism for *why* heavy flow overshoots (who is
forced to trade, and why they cannot wait), then test it against the volatility-artifact failure the
tracker already recorded at `alpha_log.md:524` — because "effect concentrated in high-volume bars" is
exactly the shape a volatility artifact takes. C5.5's own analyst raised this and did not chase it,
correctly.

**Known confound to handle first:** C5.5's volume terciles came out 27.0 / 32.8 / 40.2% because BTC
volume trended upward across the window and a causal expanding-quantile cut lags a rising series. So
"high volume" is partly "later in the sample." Any test of this claim must separate the two.

---

## N2 — The BTC-to-ETH funding lead may be a 2022 regime, not a structure

**Born on:** ETH explore, 2021-12-01 → 2022-12-31 (`cell_C6.1`). **Untested as a claim in its own
right.**

C6.1 found BTC funding predicting ETH forward returns at IC -0.0908. Then it checked BTC's own-coin
effect over the *same* window and found it comparable or larger — while over BTC's full window that
same own-coin effect is essentially zero.

So the cross-coin result may be a property of **late 2021 through 2022** (the deleveraging stretch:
LUNA, then FTX), not of the relationship between the two coins. ETH's file does not start early
enough to separate these.

**What a future run would have to do:** test whether the effect exists outside that window at all —
which needs either ETH history before 2021-12 (not on disk), or the same test on another coin pair
with longer overlap, or an explicit regime split with the regime defined before looking.
