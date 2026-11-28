# Step 1 report — x105

### Step 1 — belief ledger
Builds `BELIEFS.md`: three candidate positioning→forward-return claims on BTCUSDT perp, each with a
prior anchored on base rates (arithmetic shown) and updated through pre-tiered evidence (tracker ~30%
trust, single paper/practitioner ~50%, web ~25%). Inputs: `alpha_log_provided.md` grep sweep,
`lenses/flow.md` + `lenses/behavioural.md`, two web searches. Output: `BELIEFS.md`, this file, updated
`PLAN.md`/`ATTEMPTS.md`.

## The three claims and their posteriors

| # | claim | mechanism | prior | posterior |
|---|---|---|---|---|
| C1 | retail `count_long_short_ratio` ↑ → forward return **down** | crowd is trend-chasing/late; net-long overhang forces a liquidation-driven unwind | 20% | 14% |
| C2 | top-trader `sum_toptrader_long_short_ratio` ↑ → forward return **up** | top-20%-by-margin bucket selects for skill; their lean is informed flow | 22% | 25% |
| C3 | (top-trader lean − retail lean) → forward return in **top-trader's** direction | nets out the common leverage/vol-clustering noise both legs share; isolates the informed component | 25% | **37%** |

Full arithmetic, discount rule, and the evidence table (source · tier · LR_raw · LR_used ·
running odds→P) for each claim are in `BELIEFS.md`.

## Load-bearing evidence found this step (not previously in `PLAN.md`)

- **`alpha_log_provided.md:388-457`** (#045, tier 3, same underlying data source as this run):
  raw retail-crowding-vs-|move| looked like a clean 5σ result (t +7.38) and was **entirely a
  vol/leverage artifact** — vanished (t −0.56) once vol-controlled. Separately, `z(OI in USD)`
  turned out to be a disguised price/momentum twin (corr 0.527 with trailing 30d return). Both are
  direct instances of the 14c decomposition floor's "impostor" question (#3) on *this exact data
  family* — carried forward as the reason C3 (a difference construct) is chosen over C1/C2 alone.
- **`alpha_log_provided.md:2456-2513`** (#024, tier 3): the closest prior attempt at a
  positioning-contrarian claim (COT, different market) decayed to Sharpe 0 by 2020 with no
  dose-response — the in-house base-rate anchor for all three priors.
- **`lenses/flow.md`**: the lens's own standing position is that positioning should be read as
  **fragility (magnitude)**, not direction — explicitly warns against "treating positioning as a
  direction signal." Recorded as a tension with this run's seeded axis (directional predictability),
  **not obeyed** — the seed axis was fixed at Step 0 and nothing in the repo is law.
- **Web (tier 5)**: no academic consensus on long/short-ratio contrarian value; retail ratio is
  headcount- not size-weighted (gameable by many small accounts); "top trader" = top-20%-by-margin,
  not proven skill.

## Decision: test C3 first

Chosen for expected information, not highest probability: C3 sits closest to 50% among the three
(max uncertainty), no test of it in this **directional** form exists anywhere in the tracker (#045
only tested the magnitude/fragility form of a related construct), and its two legs are literally C1
and C2 — a clean measurement here is informative about all three claims at once, not just one.

What I would have asked a human, had one been available: whether to weight the in-house base rate
(≈17%, small-n, same shop) or the outside literature-decay base rate (≈30%) more heavily in the
priors — I weighted in-house higher (same asset class, same data family, same failure modes already
observed) and said so in `BELIEFS.md` rather than splitting the difference silently.

## Caveat carried into Step 1b

BTC months where **both** legs (retail + top-trader) are simultaneously non-null ≈ 18 within TRAIN
(~15 pre-2022 + ~3 in 2023-01→03) — thin. Any explore/confirm split for C3's sub-claims must be
declared from coverage counts of *both* columns jointly, not either alone, before any forward return
is measured.

## What passed / what didn't

Passed: three claims written with real (non-tautological) economic mechanisms; priors anchored with
shown arithmetic, not intuition; every evidence item tiered with a stated LR and running posterior;
tracker/lens material recorded as ~30%-trust hypotheses, not obeyed (flow.md's direction-vs-magnitude
stance overridden with reasons). No sub-claim decomposition, no rule file, no test run this
invocation — correctly deferred to Step 1b.
