# cell_C3.3 — rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C3.3`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C3.3 | C3 | assumption | Funding is actually a real, continuously-realized cost at the size implied — sanity-check the annualized magnitude of `funding` at its ±1.5σ threshold against a plausible position-holding cost (not a rounding/units error in how funding compounds) | annualized funding at the ±1.5σ threshold is <1%/yr (too small to plausibly force anyone to close) or >10,000%/yr (units error) | `funding` | - |

Belongs to claim **C3 — Funding-extremity reversal** (`CLAIMS.md`): a deeply positive/negative
`funding` (8-hourly, BTC) predicts reversal of the BTC perp's return over the next 8–48h, because
funding is a real, repeatedly-charged cash cost that forces over-levered longs (or shorts) to close.
This row tests the claim's load-bearing **assumption**: that the cost implied by an extreme funding
print is actually large enough, in annualized terms, to plausibly force anyone to act — and not an
artifact of a unit or compounding error in how the raw column is read.

## Named test and menu row

Menu: `skills/14c-eda.md`, floor question **#2 Assumption** ("what does the claim's story take for
granted? Test that directly"). This is **off-menu relative to the Step-2 tool table** (no statistical
test — ADF/IC/KS/etc. — answers "is this dollar amount plausible"); it is a direct arithmetic
sanity-check of a claimed real-world magnitude, which is what the assumption row calls for here. It
serves sub-claim **C3.3** only, feeding claim **C3**.

## Construction (point-in-time)

- **Funding z-score, same construction as C3.1** (the family's shared, pre-registered PIT rule per
  `SUBCLAIMS.md`'s swept-parameter table: "funding z-threshold... Pre-registered at ±1.5σ... on an
  **expanding** z-score"): load raw `funding` via `G.load("funding", "btcusdt", RUN, CELL,
  cols=["funding"])` (8-hourly, discovery-clipped by the guard). Z-score with an **expanding**
  mean/std computed print-by-print, inclusive of the current print (point-in-time: at the moment
  print `t` arrives, we know print `t`), `min_periods=90` (~30 days at 3 prints/day) before the first
  z is emitted — identical construction and burn-in to `cell_C3.1.py`, so the two rows are directly
  comparable within the claim family.
- **Window:** explore only, per `SUBCLAIMS.md`'s fixed boundary — **2020-09-01 → 2022-12-31**. No
  panel/price join is needed for this row (only `funding` itself is in scope per the sub-claim's own
  column list), so no `G.panel` call — `G.load` alone, sliced to `index < 2023-01-01 UTC`.
- **Threshold-crossing bars:** every 8-hourly print in explore where `|z| >= 1.5`, i.e. exactly the
  set of prints at which the pre-registered C3.5 rule would fire a trade. Non-swept for this row —
  ±1.5σ is fixed by the claim family's own PIT rule, not something C3.3 sweeps itself (the 1.0σ/2.0σ
  variants are explore-only robustness for C3.5's headline number, not relevant to this arithmetic
  sanity check, which is pinned to "its ±1.5σ threshold" verbatim in the sub-claim text).
- **Annualization, two ways (to directly address "not a rounding/units error in how funding
  compounds"):**
  - **Simple (headline):** `annualized_% = |funding| * 3 * 365 * 100` — 3 prints/day, 365 days/yr, no
    compounding. This is the conventional convention for quoting an annualized funding rate (each
    8h print is a discrete cash settlement on notional, not a compounding return on itself).
  - **Compounded (cross-check only):** `annualized_%  = ((1 + |funding|) ** 1095 - 1) * 100`. Reported
    alongside to show whether compounding materially changes the order of magnitude at this
    threshold — if it does not (values stay in the same decade), that itself rules out "I forgot to
    compound" as the source of an implausible number; if it does, that is reported as a caveat next
    to the verdict, not silently resolved in whichever direction favors "supported."
- **Summary statistic (the one the verdict is read off):** the **median** of the simple-annualized
  `|funding|` magnitude (%) across all ±1.5σ-crossing bars in explore. Median, not mean, because a
  handful of print-level outliers (e.g. a single print during acute stress) should not by themselves
  swing a units-error verdict — the question is "what does this threshold typically imply," not "what
  is the single worst print."

No swept parameter belongs to this row specifically (the ±1.5σ threshold and the expanding-z
construction are both fixed by the claim-level PIT rule already registered in `SUBCLAIMS.md`, not
re-chosen here). `min_periods=90` is a burn-in constant carried over from `cell_C3.1.py` for
comparability, not a swept parameter.

## Supported / refuted / inconclusive

- **Supported if:** the median simple-annualized `|funding|` magnitude across ±1.5σ-crossing bars in
  explore is **>= 1%/yr and <= 10,000%/yr** (i.e., the complement of the sub-claim's own two-sided
  falsification bar, read directly off the sub-claim's own numbers).
- **Refuted if:** that median is **< 1%/yr** (too small to plausibly force anyone to close) **or
  > 10,000%/yr** (implies a units/compounding error somewhere upstream).
- **Inconclusive if:** fewer than **30** ±1.5σ-crossing bars are found in explore (too few prints to
  trust a median as representative of "the threshold," as opposed to a handful of idiosyncratic
  events) — this would be reported as inconclusive regardless of what the (unreliable) median says.
