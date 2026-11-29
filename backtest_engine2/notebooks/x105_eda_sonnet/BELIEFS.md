# BELIEFS — x105

Discount rule applied to every LR before it moves odds: `LR_used = 1 + trust×(LR_raw − 1)`.
Trust: tier1/2 = 1.0 · tier3 (tracker/lens) = 0.3 · tier4 (single paper/practitioner, publication
bias) = 0.5 · tier5 (web) = 0.25. Odds form: prior_odds × ΠLR_used → posterior odds; **the table
column below runs in ODDS throughout, row over row (each cell = previous odds × that row's
LR_used) — it is only converted to a probability once, on the "Posterior" line after the table.**

Instrument for all three: BTCUSDT perp (deepest top-trader coverage: ~15 clean months 2020-09→2021-11
+ 3 clean months 2023-01→03, per PLAN.md; ETH top-trader clean only 3 months, replication-only).

---

## Claim 1 — RETAIL-CONTRARIAN
A rise in `count_long_short_ratio` (retail accounts, headcount-weighted, more net-long) predicts a
**negative** forward return, because retail leverage in perps is trend-chasing/late, building a
one-sided liquidation overhang that unwinds via forced deleveraging exactly when the crowd is most
net-long.

**Prior anchor:** in-house base rate — positioning-direction arcs tried in this tracker: #024
COT-contrarian killed (decayed to Sharpe 0 by 2020, Pearson −0.02 p=0.42, no dose-response),
#045 fire-triangle (interaction, BTC) refuted at its load-bearing test; one adjacent partial success
(BTC funding-squeeze lead, different variable) scored 0.5. (0+0+0.5)/3 ≈ 17%. Outside anchor: cheap,
public, heavily-disseminated signal in the most liquid crypto instrument → literature-decay reference
class (McLean-Pontiff-style) ≈ 30%. Weighted toward in-house (same shop, same asset, same data
family) → **prior 20%**.

| source | tier | LR_raw | LR_used | running odds |
|---|---|---|---|---|
| #024 COT contrarian effect real-somewhere, decayed to 0, no dose-resp | 3 | 1.3 | 1.09 | .25→.2725 |
| Donnelly (*Alpha Trader*): COT "no predictive power alone…directional not contrarian" | 4 | 0.7 | 0.85 | →.2316 |
| #045 same dataset: raw retail-crowding-vs-\|move\| is 100% vol/leverage artifact (t 7.38→−0.56 vol-ctrl) | 3 | 0.4 | 0.82 | →.1899 |
| #045 same dataset: OI-in-USD "fuel" measure is a disguised price/momentum twin (corr 0.527) | 3 | 0.7 | 0.91 | →.1728 |
| Web: retail ratio is headcount- not size-weighted (gameable by many small accounts); "no consensus" it's contrarian | 5 | 0.8 | 0.95 | →.1642 |

**Posterior odds ≈ 0.164 → P ≈ 14.1% (rounds to 14%).**

---

## Claim 2 — TOP-TRADER-MOMENTUM ("smart money")
A rise in `sum_toptrader_long_short_ratio` (top-20%-by-margin traders, position-size-weighted, more
net-long) predicts a **positive** forward return, because membership in the top-20%-by-margin bucket
selects for skill/information, so their aggregate lean carries information the crowd lacks.

**Prior anchor:** same in-house base-rate reasoning as Claim 1 (positioning-direction arcs ≈17%
survival) but with a theoretical bump for informed-trading/adverse-selection literature (Kyle 1985-style
models: informed order flow does carry price-relevant information in equilibrium) — no in-house
negative result specific to this exact directional form. **Prior 22%.**

| source | tier | LR_raw | LR_used | running odds |
|---|---|---|---|---|
| Kang-Rouwenhorst-Tang (J.Finance): position changes by trader-type carry offsetting-sign information — type matters | 4 | 1.6 | 1.30 | .282→.367 |
| #045 same dataset: top-trader lopsidedness (fuel) FALLS monotonically with extremity — refutes clean dose-response (magnitude test, not direction) | 3 | 0.6 | 0.88 | →.323 |
| #045 same dataset: retail vs top-trader corr −0.120 (opposite lean) — top-trader series is not redundant with retail | 3 | 1.3 | 1.09 | →.352 |
| Web: "top trader" = top-20%-by-margin-balance, not proven-skilled; could be big risk-takers, not informed | 5 | 0.8 | 0.95 | →.335 |

**Posterior odds ≈ 0.334 → P ≈ 25.0%** (net ≈ flat vs prior — evidence pulls both ways).

---

## Claim 3 — DIVERGENCE (top-trader minus retail spread) — chosen first, see below
The **spread** (top-trader lean z-score minus retail lean z-score) predicts forward return in the
**top-trader** direction, because top-trader positioning carries an informed-trading component and
retail positioning carries a leverage/crowding component; both groups share the common leverage-driven
vol-clustering noise #045 found dominates *either raw series alone* — differencing cancels that common
mode and isolates the informed leg.

**Prior anchor:** same base-rate family as Claims 1–2 (≈17–22%) with a **structural bump**: this
construct is explicitly designed to remove the one failure mode (#045's vol/leverage artifact) that
sank the raw single-series version of this idea family — a reasoned mechanism adjustment, not a new
base rate. **Prior 25%.**

| source | tier | LR_raw | LR_used | running odds |
|---|---|---|---|---|
| Kang-Rouwenhorst-Tang: trader-type decomposition carries real information (cross-market) | 4 | 1.6 | 1.30 | .333→.433 |
| #045 same dataset: retail/top-trader corr −0.120 confirms the spread is non-degenerate (existence pre-condition) | 3 | 1.4 | 1.12 | →.485 |
| #045 same dataset: common-mode vol/leverage artifact dominates raw series — mechanism argument that differencing should cancel it | 3 | 1.5 | 1.15 | →.558 |
| Tracker's own framing ("the pooling error that killed #024 is avoidable by construction here") — heavily discounted, it's the source's own enthusiasm about its own finding | 3 | 1.2 | 1.06 | →.591 |
| cell_02 (C3.12, fresh, EXPLORE): `t` is genuinely near-continuous (dup_rate≈0.22%, run≥1h stale share≈0.16%, all 3 legs) — a data-quality gate, not mechanism evidence, by the rule's own pre-commitment | 1 | 1.0 | 1.0 | →.591 (no move) |
| cell_03 (C3.2, fresh, EXPLORE, tier-1): corr(z(retail),z(top-trader), 7d rolling)=+0.0599, all 4 measures small **positive** — legs not redundant (well under +0.5), but sign **disagrees** with #045's −0.120 that motivated Claim 3's mechanism story; INCONCLUSIVE per pre-committed rule, LR from that branch | 1 | 0.9 | 0.9 | →.532 |
| cell_04 (C3.3, fresh, EXPLORE, tier-1): SUPPORTED — corr(spread, trailing_return_7d)=0.0788, corr(spread, trailing_vol_7d)=0.0546, both well under both the 0.2 SUPPORTED and 0.5 REFUTED bars; spread is not a relabeled vol/return twin at its own construction horizon, the exact failure mode (#045 ARTIFACT 1/2) that killed the raw-series version of this idea. Modest LR, not maximal: 1d-window corr(spread,trailing_return)=0.3441 is a real (sub-threshold) short-horizon contamination flag, not clean at every scale checked | 1 | 1.2 | 1.15 | →.612 |

**Posterior odds ≈ 0.612 → P ≈ 38.0% (up from P ≈ 34.7% — the differencing construct clears the
specific artifact that sank Claims 1/2's raw-series ancestor, at the window that matches its own
construction; tempered by the 1d-window flag above).** *Corrected this invocation: the running
value carried forward from the prior row (0.591) is ODDS, not a probability — cell_03's original
update mistakenly read "0.591" as if it were "59% probability," converted that to odds (1.439),
applied LR 0.9, and converted back to a probability (56.4% ≈ "57%"), rather than simply continuing
the odds chain (0.591 × 0.9 = 0.532 → P 34.7%). Fixed here; see `cell_03_report.md` for the
disclosure.* Tension flagged: the same #045 corr(−0.120) also scored a +LR for Claim 2 above (row:
"top-trader series is not redundant with retail") — that item's sign is now in question too, not
re-scored there to keep this invocation to C3.2 only.

---

## Decision — test Claim 3 first

Not the highest prior candidate by design of the rule (37% vs Claim 2's 25% and Claim 1's 14%) — it
*is* here the highest posterior, but that is coincidental to why it is chosen: **it sits closest to
50%** (max uncertainty / max expected information from a fresh tier-1 measurement) among the three,
**no test of it in this directional form exists anywhere in the tracker** (only the magnitude/fragility
form was tested, in #045), and a clean measurement here also yields partial evidence on Claims 1 and 2
for free — the spread's own legs *are* the retail and top-trader series. It directly operationalizes
the decomposition-floor's impostor/attribution checks (#3, #4) by construction rather than needing a
separate cell to discover the same vol-artifact #045 already found the hard way.

Caveat carried forward: BTC clean overlap where **both** legs are simultaneously non-null is only
~18 months within TRAIN (~15 pre-2022 + ~3 in 2023-01→03) — thin, and any explore/confirm split must
respect it (Step 1b, not here).
