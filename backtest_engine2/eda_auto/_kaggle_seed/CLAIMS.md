# CLAIMS — ea01, crypto perpetual positioning

Seal: **2023-03-20**. Discovery: BTC 2020-09-01→2023-03-19 (267,339 rows @ 5m), ETH 2021-12-01→2023-03-19
(136,505 rows @ 5m). All probabilities below are `guard.posterior()` output, prior 0.20 (base rate:
"a plausible, economically-motivated positioning signal survives to become a real, out-of-sample
tradable edge" — anchored on this desk's own track record in `alpha_log.md`, where of the roughly
dozen positioning/flow ideas carried to a VAL or TEST split, most inverted, decayed, or were revealed
as a correlated artifact; see citations per claim). Evidence tiers per `ea-planner.md`: 1–2 fresh
measurement (none here — I measure nothing), 3 tracker/lens (~30% trust), 4 single paper, 5 web post.
`alpha_log.md` line numbers are exact; its verdicts are hypotheses, not law, and are cited, never obeyed.

Ranked by posterior (nearest 50% first — none are close to 50%; the tracker's own history has already
pulled this whole area down near the base rate, which is itself informative: this corner is not virgin).

---

> **C5. Taker-flow momentum** — a change in **`sum_taker_long_short_vol_ratio`** (perp, 5-min taker
> buy÷sell volume — a **flow**, not a positioning stock) predicts **continuation of perp returns over
> the next 5–60 minutes** because aggressive marketable orders reveal urgent, information- or
> liquidation-driven demand that resting liquidity has not yet fully absorbed; the imbalance persists
> for several bars while market makers replenish quotes, producing short-horizon momentum before it
> mean-reverts.

- **Prior:** 0.20, anchored on this desk's general base rate for an untested flow signal.
- **Evidence:** `alpha_log.md:693` — on adjacent (spot, 1-min, TRUE signed) aggressor flow, autocorrelation
  is real and decaying: **+0.128 / +0.069 / +0.044 / +0.022 / +0.009 / +0.007** at 1/5/15/60/240/1440
  min, against a **sign-shuffled null of 0.000 at every lag** (tier 3 — different instrument/granularity,
  flagged as adjacent not on-point). **`guard.posterior(0.20, [(...,3,1.6)])` → 22.78%.**
- **Why this is the least-examined column on the card.** Every prior session tested the *stock*
  columns (`count_long_short_ratio`, `sum_toptrader_long_short_ratio`, `funding`) as the crowd's
  position. `sum_taker_long_short_vol_ratio` is the only **flow** column in the metrics file and I did
  not find it tested standalone anywhere in the log — the closest prior work used a different flow
  series entirely (1-min spot aggressor volume, not this perp 5-min ratio).
- **Coverage constraint:** BTC 86.06%, ETH 72.71% in discovery (`DATA_CARD.md` §1) — good enough for a
  standalone test, gappy enough that missingness must be handled explicitly, not forward-filled through.

---

> **C6. BTC funding leads ETH** — extremity of **BTC's `funding`** (8-hourly) predicts **ETH perp
> returns** (from ETH's `o/h/l/c` in `ethusdt_metrics_5m.parquet` or `ethusdt_5m.parquet`) over the
> next several hours, **beyond what ETH's own `funding` predicts**, because BTC is the deeper,
> more liquid, more informationally-efficient perpetual market and functions as the crowd's aggregate
> risk-appetite gauge; ETH price discovery is slower (thinner book, per the card's own top-trader
> coverage gap) and imports BTC's crowding signal with a lag rather than generating an independent one.

- **Prior:** 0.20.
- **Evidence:** `alpha_log.md:357` — in a model handed both series and told nothing, feature importance
  for predicting ETH gave **`btc_funding_z` 0.166 vs ETH's own `funding` 0.052** — BTC's gauge **3×**
  more useful than ETH's own, independently reproduced (tier 3). Against: `DATA_CARD.md` — **ETH's own
  top-trader history is ~3 usable months in discovery** (tier 1, the card itself), which does not touch
  `funding` coverage (funding is ~fully covered on both coins throughout) but does say ETH's
  microstructure is generally thin — treated as a mild robustness caveat, not a coverage blocker for
  this specific claim, since `funding` is not gapped like the top-trader columns are.
  **`guard.posterior(0.20, [(...,3,1.5),(...,1,0.85)]) → 22.33%.**
- **This is a genuinely different claim from the ML finding it's anchored on.** That finding was a
  feature-importance byproduct inside a larger model built for something else; it was never isolated,
  pre-registered, or tested for the direction, horizon or stability of the lead. All three are open.
- **Gap, recorded:** SOL and XRP have `funding` but **no positioning metrics and no klines**
  (`DATA_CARD.md` §3) — they could receive the BTC-funding signal as a predictor but cannot supply a
  same-coin control (no own-funding-vs-BTC-funding horse race possible), and cannot be priced without
  klines. They stay out of this claim's design; noted as a gap, not folded in.

---

> **C3. Funding-extremity reversal** — a deeply positive or negative **`funding`** (8-hourly, BTC)
> predicts **reversal of the BTC perp's return** over the next 8–48 hours because funding is a real,
> repeatedly-charged cash cost: longs literally pay shorts every 8 hours when funding is very positive.
> Over-levered or late longs face a compounding, continuously-realized drag that shrinks with every
> hour they hold, creating a direct financial incentive (not merely a sentiment one) to close, and the
> resulting deleveraging removes the marginal buyer and pushes price down (symmetric for extreme
> negative funding).

- **Prior:** 0.20.
- **Evidence for:** web search, tier 4 — Inan (SSRN, `papers.ssrn.com/sol3/papers.cfm?abstract_id=5576424`),
  *"Predictability of Funding Rates"*: BTC perpetual funding rate itself is out-of-sample forecastable
  (double-autoregressive models beat a no-change model on error and directional accuracy) — supports
  that funding carries persistent, structured information, a load-bearing precondition for this claim
  even though that paper forecasts funding, not returns.
- **Evidence against:** `alpha_log.md:523` — in the fire-triangle work, **funding-z as the "crowding
  magnitude" proxy came back BELOW 1.0 on both tails once the target was properly vol-controlled**
  (0.94 crowded-long, 0.73 crowded-short @q99, tier 3) — a different framing (does crowding predict
  a *bigger* move) but built on the same column and worth weighing down this one.
  **`guard.posterior(0.20, [(...,4,1.3),(...,3,0.75)]) → 22.33%.**
- **This is the cleanest claim on the list to specify:** one column, one coin, full coverage across
  the entire discovery window (no blackout — `funding` has no analog to the top-trader gap), a
  published anchor, and a single, well-known mechanism. For that reason it is the candidate to **open
  confirm** (see `SUBCLAIMS.md`) — least likely to need an explore-side rebuild before the confirm
  spend is worth it.
- **Distinct from, and not to be confused with, the "fire-triangle" squeeze rule already live-tracked**
  (`alpha_log.md:548`, `funding_z<−1.5 AND adverse move → LONG`). That rule bundles funding with a
  4-hour trailing-loss leg and the log's own later analysis (`:536`) found **almost all of its lift
  was the loss leg — a faster volatility measure than the 24h control, not the funding leg** (0.94–0.73
  above). This claim tests `funding` **alone**, with no loss-leg co-conditioning, specifically to keep
  the two mechanisms from being confounded again.

---

> **C2. Smart-money / retail divergence** — when **`sum_toptrader_long_short_ratio`** (top-20%-by-margin
> accounts, **notional**-weighted) and **`count_long_short_ratio`** (**all** accounts, headcount) lean
> in **opposite directions**, the perp's subsequent return over the next several hours follows the
> **top-trader** side, because top accounts are better capitalized and better informed (their vote is
> weighted by money at risk, not by number of wallets), while the all-account headcount ratio is
> dominated by many small, typically trend-chasing retail positions whose vote is diluted by their own
> multiplicity.

- **Prior:** 0.20.
- **Evidence:** `alpha_log.md:516` — retail (median L/S **1.604**, structurally long) and top-trader
  (median **1.394**) **lean opposite, corr −0.120** — the Kang-Rouwenhorst-Tang smart/dumb-money
  decomposition is directly available here (tier 3). Against: `alpha_log.md:82` — in an unrelated
  scan, **`sum_toptrader_long_short_ratio` alone was "silent"** while the headcount top-trader column
  was just a copy of retail (tier 3) — the *level* of the size-weighted series carried no signal by
  itself; this claim uses it only in its **divergence from retail**, a different construction, but the
  prior null on the raw column is a real caution. Corroborating, tier 5: Binance/Coinglass market
  commentary treats exactly this top-trader-vs-retail spread as a "smart money vs retail" signal.
  **`guard.posterior(0.20, [(...,3,1.4),(...,3,0.85),(...,5,1.2)]) → 21.92%.**
- **Column trap, named explicitly (`DATA_CARD.md` §1):** `count_toptrader_long_short_ratio` (top-trader
  **headcount**) is **not** used here — it is rho 0.97 with retail and "takes the same position 99.8%
  of bars" (`alpha_log.md:82`), i.e. it is retail's ratio wearing a top-trader label. Only the
  **notional**-weighted `sum_toptrader_long_short_ratio` carries a genuinely different vote; using the
  headcount top-trader column here would silently retest C1, not C2.
- **Coverage constraint, hard:** top-trader columns are present **65.53%** of BTC discovery and
  **32.51%** of ETH, with the **2022 blackout** (Jan–Dec 2022 gone except May 14%, June 79%, Dec 56%).
  ETH's file starts 2021-12-01, one month before the blackout opens — **ETH usable top-trader history
  is ~3 months**, a replication check only, never the standalone base (`DATA_CARD.md` §1, explicit).

---

> **C4. Open-interest / price divergence** — the direction of **`sum_open_interest`** (contracts, NOT
> the USD-denominated `sum_open_interest_value`) relative to the direction of price over a matched
> window predicts **continuation vs. reversal** of the perp's return over the next several hours:
> rising OI with rising price signals fresh leveraged longs entering (continuation fuel), rising OI
> with falling price signals fresh short-building (reversal/squeeze risk), and falling OI on a move
> signals covering/unwind (a move running out of fresh leverage to extend it) — because OI is a stock
> of open, marginable contracts and its *change*, not its level, tells you whether a move is being
> built by new leverage or consumed by existing leverage closing out.

- **Prior:** 0.20.
- **Evidence:** `alpha_log.md:522` — **`z(OI in USD)` was measured to be a PRICE SIGNAL, not fuel: corr
  +0.527 with trailing 30-day return**, 87.6% of its "high" bars followed a price rise (tier 3) — this
  is exactly why the claim is written on `sum_open_interest` (**coin/contract-denominated**), which
  the same passage found clean of that contamination (**corr −0.047** with trailing return). Tier 5:
  OI-price divergence is a standard technical heuristic in futures-market commentary generally.
  **`guard.posterior(0.20, [(...,3,1.15),(...,5,1.2)]) → 21.53%.**
- **Column trap, named explicitly:** `sum_open_interest_value` (USD) is the mechanically-contaminated
  version per the evidence above — price appreciation alone inflates USD OI with zero new contracts.
  This claim is written on `sum_open_interest` specifically to avoid re-measuring that known artifact;
  an analyst who substitutes the USD column has silently changed the claim.

---

> **C1. Retail-crowd fade** — an extreme **`count_long_short_ratio`** (all-account headcount, BTC)
> predicts a **reversal** of the perp's return over the next 6–24 hours because the headcount ratio is
> dominated by many small accounts that are structurally slow to reposition; when the ratio reaches an
> extreme, those accounts are already maximally tilted and have no incremental buying (or selling)
> power left, so the marginal price-setting flow — which sets the close, not the crowd's static
> position — must come from the other side, producing reversal.

- **Prior:** 0.20.
- **Evidence, both sides already measured in-house at tier 3 (`alpha_log.md:76-101`):** on **TRAIN**
  (2020-09→2023-03, i.e. this exact discovery window) the effect was real by every in-sample test built
  — IC (Spearman, non-overlapping) **6h −0.0727 (t −4.38) · 12h −0.0874 (t −3.72) · 24h −0.0573**,
  sign-consistent, engine-reproduced on an independent price source, ruled out as mean-reversion-in-disguise
  and as beta. But on **VAL** (2023-03-25→2023-11-30, outside this run's discovery window and untouched
  by the seal) **the sign inverted**: 12h **+0.0893 (t +2.00)**, same magnitude, opposite sign, at all
  three horizons — and the VAL test was underpowered by design (95% CI **[−26.8, +15.2]** bp, containing
  the old sign, the new sign, and zero). **`guard.posterior(0.20, [(...,3,1.9),(...,3,0.35)]) → 20.36%.**
- **Why write it anyway, ranked last, at nearly the base rate.** The posterior lands almost exactly at
  the prior because the two pieces of tier-3 evidence roughly cancel — which is itself the honest
  answer: existing evidence neither confirms nor rules this out, it says the sign is unstable at this
  specific horizon band and z-window. This run's discovery window **is** the TRAIN window the positive
  result came from, so any explore-side replication here is confirming on the same sample that produced
  the original claim — not new evidence. The sub-claims (`SUBCLAIMS.md`) are built to test *why* it
  flipped (regime split, stationarity of the z-window, whether the tracker's λ=1.0 lesson at
  `alpha_log.md:105` — infinite memory never adapts — explains the failure) rather than to re-run the
  same headline test a second time.

---

> **C7. Open-interest buildup → volatility spike (fragility)** — a rapid rise in **`sum_open_interest`**
> (rate of change over 4–24h, BTC) predicts a **spike in realized volatility** (magnitude, not
> direction, of subsequent returns) over the following hours, because a fast buildup of open,
> marginable contracts increases the stock of positions sitting near a liquidation price; once a
> move triggers the first liquidations, forced closes mechanically amplify the price move, so more
> "fuel in the tank" means a bigger cascade once one starts.

- **Prior:** 0.20.
- **Evidence against:** `alpha_log.md:524` — **`OI/turnover` was found to be a VOLATILITY ARTIFACT:
  corr −0.874 with trailing vol; 93% of its "high-fuel" bars sit in the "very calm" bucket** (tier 3).
  This is a *different* construction (a normalized ratio, not the raw rate-of-change this claim uses),
  but it is the same underlying "OI level implies fragility" intuition already measured to point the
  wrong way once, which weighs this claim down materially. Evidence for: tier 5, general
  liquidation-cascade market commentary (leverage buildup precedes cascades) is exactly this claim's
  folk version. **`guard.posterior(0.20, [(...,3,0.55),(...,5,1.3)]) → 18.86%.**
- **Ranked last because the closest prior measurement already argues against the intuition**, not
  because the construction is identical — it isn't, which is exactly why it is still written down
  rather than dropped. If it fails again on a materially different construction, that is a much
  stronger kill than one ratio failing once.

---

## Claims considered and dropped as gaps (not written above)

- **SOL / XRP positioning claim** — the card is explicit: SOL and XRP have `funding` **and nothing
  else** — no `count_long_short_ratio`, no `sum_toptrader_long_short_ratio`, no klines
  (`DATA_CARD.md` §3, and `alpha_log.md:109` independently). Any claim needing a positioning column on
  either coin is not testable here. They appear only as a *predictor target* under C6-style framing if
  that claim is later extended, never as a positioning source.
- **Perp-vs-spot basis** — considered as its own claim (basis = perp price − spot price, a classic
  positioning/funding-adjacent signal). Dropped: the card has no perp **mark price** or index price,
  only a **trade-print close** (`DATA_CARD.md` §2, "close is a trade print, not a mid"), and Binance's
  own `funding` calculation is already built from exactly this basis at the venue level — a
  hand-rolled basis from two trade-print closes at different sampling frequencies (perp 5m vs spot 1m)
  would be a noisier restatement of information `funding` already carries more cleanly. Folded into C3.
- **2022 top-trader blackout as a claim in itself** — the card and `DATA_CARD.md` are explicit this is
  an upstream Binance artifact, identical across two separately-pulled symbols, not a market fact.
  Recorded as a coverage constraint on C2 (and any future top-trader claim), never as tradeable
  structure.
