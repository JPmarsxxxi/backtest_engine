# TRIALS — x099 BTC probability / EV arc

Opened **2026-09-03**, before anything crossed out of TRAIN. Exists so that `K` for
`backtest.selection.dsr(returns, K=K)` is a fact read off a file, not a number reconstructed from
memory after the fact. Cf. #045, which closed with *"effective_k pending"*.

**Ledger rule** (`lenses.md`): declare before crossing; undeclared defaults to ALPHA.
**Counting rule:** looking inside TRAIN is free. What is recorded here is the **selection cardinality** —
how many alternatives were on the table at each choice point — because that is what inflates the best
result whether or not the alternatives were "tried" in a modelling sense.

## Status

| | |
|---|---|
| TRAIN | open, unlimited looking |
| VAL | **not opened** |
| TEST | **not opened** |
| SEALED | **not opened** |
| ALPHA trials crossed to date | **0** |
| METHOD trials crossed to date | **0** |

## Selection axes (cardinality carried forward into K)

| date | cell | axis | values | card. | ledger | notes |
|---|---|---|---|---|---|---|
| 2026-09-03 | 01/01b | cost threshold | net-of-cost only | 1 | ALPHA | not swept; fixed at measured x098 cost |
| 2026-09-03 | 01/01b | horizon | 24h (daily) | 1 | ALPHA | base-rate description only |
| 2026-09-03 | 02 | horizon | 1h, 4h, 6h, 12h, 24h, 3d, 5d, 20d | **8** | ALPHA | descriptive base rates; becomes selection the moment one horizon is carried forward |
| 2026-09-03 | 02 | event | up-net, down-net, stall, \|move\|>1x, \|move\|>2x, continuation | **6** | ALPHA | as above |

**Running product if a single (horizon, event) pair is later carried forward: 8 x 6 = 48.**
That is an upper bound and ignores redundancy — the six events are strongly dependent (up-net,
down-net and stall are complementary by construction), so `effective_k` will be materially smaller.
Compute it with the engine's clustering (`skills/09-selection.md`) and **never quote the friendliest
linkage** — #046 lesson 4: `effective_k` ranged 1 to 10 at the same threshold depending on method.

## Log

- **2026-09-03** — opened. Cells 01/01b are descriptive base rates on TRAIN; nothing crossed.
- **2026-09-03 cell 02** — 8 horizons x 6 events computed on TRAIN. Nothing crossed. Two notes for
  later K accounting: (i) the `|move|>1x` event is **definitionally 50%** (threshold is the median)
  and carries no information — it should not be counted as a tested event, so the event cardinality
  is **5, not 6**; (ii) continuation was compared against a 50% null at 8 horizons — if any single
  horizon is later carried forward, that is a selection over 8.
