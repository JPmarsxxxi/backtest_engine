# BELIEFS — the claim ledger for x101

Every candidate claim is held as a probability, moved by evidence, and updated after every test.
This file was created in the Step-1 restart invocation on 2026-09-14. **Tests run against claims in this
file: cell_08 (H2 D2, a method gate that does not move P); cell_09 (H2 D3, a method gate that does
not move P); cell_10 (H2 D6, side bet REFUTED, H2 0.44 → 0.39); cell_11 (H2 D4, assumption REFUTED,
H2 0.39 → 0.31); cell_12 (H2 D5, assumption REFUTED, H2 0.31 → 0.19); cell_13 (H2 D12, **the effect row
SUPPORTED**, H2 0.19 → 0.42); cell_14 (H2 D13, a method gate SUPPORTED — the effect is not a stamp or
print artifact — that does not move P).**

## The proposition being scored

For each claim, P = the probability that **its effect sub-claim holds on TRAIN**. That means:
- the predictor has sign-correct predictive content for the forward BTCUSDT-perp return at the claimed
  horizon;
- that content survives the impostor controls (price, vol, funding);
- it is not era-alternating under the decay-first gate.

P is not the probability that the claim is tradable net of cost. Cost is a later, separate sub-claim.

## How priors are built (the same for every claim unless stated otherwise)

| anchor | value | source | trust and how applied |
|---|---|---|---|
| A1: published-anomaly replication rate | **0.35** | Hou, Xue & Zhang (2020), *Replicating Anomalies*, RFS 33(5): about 65% of 452 published anomalies fail |t| ≥ 1.96 on replication. **Tier 2** (independent replication) | 50%. It covers equities, monthly, published claims only, so it is a different domain from ours. It is blended 50/50 with an uninformative 0.50 |
| A0: uninformative default | 0.50 | — | the other 50% |
| → default | **0.425** | 0.5×0.35 + 0.5×0.50 | |
| A2: batch-tracker base rate, crypto directional claims at intraday-to-day horizons | **2/5 = 0.40** | `alpha_log_provided.md`: #011 BTC intraday TSM, no gross (L3109-3135); #043 flow → price, no (L601-605); #044 flow continuation, clock artifact (L623-666); #045 funding squeeze, real conditional effect (L456-459); #046 weak real directional signal, AUC 0.56 (L155-170). **Tier 3**. ⚑ *coverage unknown*: #045's sample runs to 2026 (see H1-e3), and the other four entries' sample dates were not verified | **30%**: prior = 0.7 × default + 0.3 × A2 |
| → **prior for every candidate** | **0.42** (odds 0.724) | 0.7×0.425 + 0.3×0.40 = 0.4175 | |

## How evidence moves a claim

Evidence enters as a likelihood ratio (LR) on the odds.
- **Tier 3** (tracker verdicts and anything distilled from them, lens `Forbidden` rules included): the raw
  LR is tempered by the 30% trust, so the applied LR is raw^0.3. Examples: 0.5 → 0.812, 1.5 → 1.129,
  2 → 1.231.
- **Tier 4** (single papers and practitioner books): capped at [0.8, 1.3].
- **Tier 5** (web posts and forums): capped at [0.95, 1.05].
- **Tier 1** (fresh pre-registered cells in this run) is uncapped. It is still TRAIN-only and still a
  biased sample (C19).

**Holdout flag:** ⚑ marks a source whose sample overlaps the period after 2023-03-19. Such a source
informs mechanism or method only. It is never evidence that the effect held after TRAIN.
**⚑ *coverage unknown*** (added 2026-09-14, fix invocation) marks a source whose sample dates I did not
verify. Under the runner rule it is treated as overlapping the holdout and handled exactly like ⚑. A source
published before 2023-03-19 is taken as verified pre-holdout by its publication date, and is not flagged.

---

## H1 — the retail-versus-top-trader gap (the previous run's claim, now a candidate like any other)

> **A widening of the gap G = log(`count_long_short_ratio`) − log(`sum_toptrader_long_short_ratio`) predicts
> the sign of the forward BTCUSDT-perp return over the next few hours, in the direction the top traders
> leaned, because retail's long lean is structural and price-insensitive, so the accounts absorbing the
> other side must be induced to carry unwanted inventory, and the price concession that induces them is
> recovered as that inventory is worked off.**

Born from: a source (cookbook `finding-alphas/part-3g-etfs-futures.md` L52, "Follow the (smart) money —
COT"), not from data. Step-0 corner: inside the frozen corner (crowd positioning, Binance USDT perp).

| # | evidence | tier | raw LR → applied | odds after | P after |
|---|---|---|---|---|---|
| prior | anchors above | — | — | 0.724 | 0.42 |
| e1 | cell_07 C9 **SUPPORTED**: leg changes oppose, ρ_1h −0.222, negative in 9/9 quarters (`cell_07_report.md`). The mechanism needs opposite sides of the book, and that is found. It is also what "opposite reactions to price" would produce | 1 | 1.3 | 0.941 | 0.485 |
| e2 | cell_04 C19 **REFUTED**: G's usable hours are a state-biased sample (59.5% in 2021, 2022 bear mostly missing; `ATTEMPTS.md` #8). A general "predicts" claim is harder to establish on a conditioned sample | 1 | 0.9 | 0.847 | 0.459 |
| e3 | tracker #045: retail median L/S 1.604 vs top-trader 1.394, levels lean opposite (corr −0.120); "Kang-Rouwenhorst-Tang's decomposition available directly" (`alpha_log_provided.md` L425). Supports the structure, not the effect ⚑ (sample 2020-09 → 2026) | 3 | 1.5 → 1.129 | 0.957 | 0.489 |
| e4 | `finding-alphas/lenses/flow.md` Forbidden, "positioning as a DIRECTION signal", plus tracker #041 "direction is unpredictable": OOS R² −0.049 to −0.052 across 445 series (L774-789) ⚑. **Recorded, not obeyed.** The #041 forecaster was a naive rolling mean, not a positioning predictor | 3 | 0.5 → 0.812 | 0.777 | 0.437 |
| e5 | cookbook Ch.30: speculator OI changes predict futures returns ("follow the smart money") | 4 | 1.2 | 0.933 | 0.483 |
| e6 | Kang, Rouwenhorst & Tang (2020, JF 75:377-417), abstract as logged in `lenses/flow.md` L103: short-horizon position changes by speculators are *liquidity demand* with opposite-signed expected returns. This supports "the retail side pays". It does not say top traders are informed, since they are speculators too | 4 | 1.05 | 0.979 | **0.49** |

**Posterior: 0.49.** Testability cost, which is not part of P: EXPLORE holds only 6,976 G hours, and its
2022 hours sit almost wholly in CONFIRM (`x101_SPLITS.md`).
Standing measurements carried from the earlier decomposition (`PLAN.md`):
- C1 SUPPORTED;
- C1b REFUTED (flagged CHANGES);
- C19 REFUTED (RELABELLED);
- C9 SUPPORTED.

**C10 is now H1's decisive row (cell_12, 2026-09-16).** C9 established that the two legs' *changes*
oppose (−0.222) — but that was measured on **T_s**, the position-value leg. cell_12 shows the
**account-counted** top-trader leg moves *with* R at +0.812, slope ≈0.943, and that the two top-trader
columns are distinct series (equal on 0.0000% of shared stamps). So G's leg opposition may be a
**count-vs-notional weighting artifact** — exactly what C10 was written to ask. From cell_12's printed
slopes, Var(ΔG_cc)/Var(Δlog R) ≈ **0.34** (a derivation from printed numbers, not a separate
measurement). **H1 must not be resumed before C10 runs.** No LR is applied here; see the cross-move note
under H2.

## H2 — the retail account ratio, read contrarian  ← CHOSEN FOR THE FIRST TEST

> **A rise in Binance BTCUSDT-perp's all-account long/short ratio (`count_long_short_ratio`) over the
> trailing day predicts a negative forward BTCUSDT-perp return over the next 4–24 hours, because the
> accounts that move that ratio are small, leveraged, uninformed position-takers whose position changes
> are liquidity demand. The liquidity suppliers who absorb them (market makers, basis traders) must be
> paid for carrying the other side, and they are paid by the price partly reverting once the demand has
> been absorbed.** This is Kang-Rouwenhorst-Tang's short-horizon speculator premium, carried from COT to a
> perp account ratio.

Born from: sources (KRT via the flow lens; the tracker; `SPLITS.md`), not from data. Step-0 corner:
inside. Nesting: R is one leg of G, so this claim is H1's attribution row (C12) run as a claim of its
own.

**PROVENANCE FLAG (added 2026-09-14, second invocation).** One of the three sources this claim was born
from, `notebooks/x099_prob_ev_btc/SPLITS.md`, is **off-limits**: it records the withheld study's
specification and part of its outcome. I was wrongly directed to read it (the orchestrator's error, now
corrected in the runner definition). So **this claim's birth and its selection as the first test were
not independent of the withheld study.** Entry e1 stays in the table below as a record, with its weight
struck (applied LR 1.0). The other two birth sources (KRT; H1's C12 attribution row, which predates
the restart) would have produced this claim without the file.

| # | evidence | tier | raw LR → applied | odds after | P after |
|---|---|---|---|---|---|
| prior | anchors above | — | — | 0.724 | 0.42 |
| e1 | **STRUCK 2026-09-14 — OFF-LIMITS SOURCE, kept as a record only.** `notebooks/x099_prob_ev_btc/SPLITS.md` L62-64 and L137-139: an earlier study of this exact data froze **"retail_ls z7, stamp shift +1"**, 12h horizon, and reports TRAIN shrunk edges of 8.77 / 11.53 bp. It is the maximum selected from a search over all of TRAIN (including what is now CONFIRM), and its sign is not stated. **Provenance: that file belongs to the withheld study and is off-limits in full. I read it because the orchestrator wrongly directed me to (its error, since corrected). This row cannot count as evidence, so its applied LR is now 1.0. The fact that I have seen it cannot be undone; see "Re-check of the first test" below** | 3 → struck | ~~2 → 1.231~~ **1.0** | 0.724 | 0.42 |
| e2 | KRT (2020), as H1-e6: speculators' short-horizon position changes are followed by an opposite-signed return. This is the mechanism itself | 4 | 1.2 | 0.869 | 0.465 |
| e3 | Dunbar & Owusu-Amoako (2023), *J. Behavioral & Experimental Finance*: the net-short behaviour of speculative retail traders is "an economically strong and statistically significant determinant" of weekly crypto returns (≈0.6–1.05% per week per s.d.). The paper is behind a 403 wall; I read the abstract snippet only. Its venue and data are **unverified** and so is the exact sign. Weekly horizon, not ours ⚑ *coverage unknown* (sample dates not verified; the paper is dated 2023, so its sample may run past 2023-03-19) | 4 | 1.1 | 0.956 | 0.489 |
| e4 | practitioner web (CoinGlass, LuxAlgo library): the account L/S ratio is "a contrarian indicator at extremes" ⚑ | 5 | 1.03 | 0.984 | 0.496 |
| e5 | lens Forbidden plus #041, as H1-e4 ⚑. Recorded, not obeyed | 3 | 0.5 → 0.812 | 0.799 | 0.444 |
| e6 | tracker #045: "retail crowding on the RAW target reads 1.053, t +7.38 … vol-controlled 0.997 … All of it was the leverage→vol channel" (L429) ⚑. That result is about magnitude, but it is a direct warning that retail positioning dresses up as a vol signal | 3 | 0.8 → 0.935 | 0.747 | 0.428 |
| e7 | cell_07 (this run): R is the fast leg (T barely moves hour to hour) and moves against T in every quarter. So R carries the hour-to-hour flow content the mechanism needs | 1 | 1.05 | 0.785 | **0.44** |
| e8 | cell_08 D2 **SUPPORTED** (`cell_08_report.md`): R's stamp closes its window. Its 5-min change co-moves with the perp bar ending AT the stamp (pooled ρ +0.301); same-signed after-stamp content A5 = 0.002; 1-min A1 = 0. This is a **method gate**: it removes the stamp-artifact route to a false effect and fixes the execution lag (2 bars). It says nothing about the sign or size of the forward effect, so it does not move P | 1 | 1.0 | 0.785 | **0.44** |
| e9 | cell_09 D3 **INCONCLUSIVE** (`cell_09_report.md`): the Roll bounce in perp trade prints, taken at its worst sampling and pooled, is 0.67% of a 4h return's variance. Worst-case shares exceed 1% only in 2020Q3 (3.40%) and 2021Q1 (1.14%), and only on the 1h sampling, where c is not sampling-invariant (1m ≤ 1.45 bp, 5m ≤ 6.44 bp, 1h up to 17.35 bp). This is a **method gate** on the return proxy. It says nothing about the sign or size of R's forward effect, so it does not move P. D12 proceeds on trade prints with the straddle recorded as a caveat | 1 | 1.0 | 0.785 | **0.44** |
| e10 | cell_10 D6 **REFUTED** (`cell_10_report.md`): over the claim's own window, R's 24h rise comes with price **falling** over the same day: pooled ρ −0.442 (CI −0.494…−0.388), negative in 9/10 quarters, and stronger from 2021Q3 on. The top x_24h quintile's same-day return is −189 bp (bottom quintile +164). The positive co-movement H2's concession needs exists only at ≤ 1h (+0.079; +0.301 at 5m) and flips sign between 1h and 4h. The stated mechanism has no same-window concession to recover at 4–24h. The default reading becomes "R rises because price fell" (dip-buying, or short accounts closing into a fall); long liquidation would push the other way. Planning LR 0.80 was pre-committed in `cell_10_rule.md`. It is mild because the effect sub-claim can still hold for another reason, but any D12 effect would then be price content first (D7) | 1 | 0.80 | 0.628 | **0.39** |
| e11 | cell_11 D4 **REFUTED** (`cell_11_report.md`): over the claim's own window the aggressive flow runs the **wrong way**. Pooled Spearman(x_24h, same-window taker imbalance) **−0.465** (CI −0.515…−0.411), negative in **10 of 10** populated quarters, strengthening monotonically (0 sign flips, quarter-order trend −0.733). At 1h it is **+0.136**, positive in 11/11 quarters, which passes at SUPPORTED level — so this is a **split of exactly D6's shape**, and the rule pre-declared a split as REFUTED. Controlling for the same-window return halves the 24h figure but does not flip it (rank-partial −0.273), so it is not merely the price channel. The pre-committed attenuation caveat does not rescue it: dilution shrinks a correlation toward zero and cannot flip its sign. So over a day, R rises while the aggressive flow is net **selling** — the R accounts look like the passive/absorbing side, the opposite of the liquidity demanders the claim names. Planning LR 0.70 was pre-committed in `cell_11_rule.md` | 1 | 0.70 | 0.440 | **0.31** |
| e12 | cell_12 D5 **REFUTED** (`cell_12_report.md`): the accounts that move R **are** largely the top traders, measured on the account-counted leg the claim's own wording implies. Pooled R²_1h of Δlog R on Δlog `count_toptrader_long_short_ratio` = **0.6590**, ≥0.35 in **9 of 9** populated quarters, rank twin 0.6794 agreeing (no straddle), slope **+0.943** — near one-for-one — and positive in 9/9. The sweep strengthens with window (5m 0.6117 → 24h 0.8516). Only **34.1%** of R's hourly variation is not shared with that leg. The mechanical-inclusion confound was **pre-declared** in the rule file as biasing toward refutation; it does not explain the result, because inclusion attenuates a distinct signal toward the crowd, it does not make two legs near-parallel. **The decisive context:** `count_toptrader_ls` and `sum_toptrader_ls` are **distinct series** (numerically equal on 0.0000% of 175,194 shared stamps, level Pearson +0.2487) with **opposite-signed** relations to Δlog R (+0.812 vs −0.222, cell_07) — so the smart-money/crowd opposition in this data is a **count-vs-notional weighting** effect, not a population split. H2's premise that R isolates "small, leveraged, uninformed position-takers" is unsupported. Planning LR 0.55 was pre-committed in `cell_12_rule.md` | 1 | 0.55 | 0.242 | **0.19** |

| e13 | cell_13 D12 **SUPPORTED** (`cell_13_report.md`): the effect row, and the claim's last leg standing, holds on EXPLORE. **IC^PIT = −0.1104** — the result of FOLLOWING the pre-committed PIT horizon rule (chosen-h series [8,24,24,24,24] over quarters 2..6, each scored at its own h\*), which is the headline and not a best-cell number. Pooled primary IC is negative at **4 of 4** band horizons (4h −0.0447, 8h −0.0784, 12h −0.0941, 24h **−0.1138**), f_neg 0.83/1.00/1.00/1.00, and the non-overlapping census agrees at the decisive horizons (24h −0.1118 on 439 pairs). Decay-first passes cleanly: at 24h the quarter signs are `------`, **0 sign flips**, and Spearman(quarter order, IC) = **−0.60** — the effect *strengthens* across TRAIN rather than decaying. Neither refute branch fires. The verdict went **decisively against the rule file's own pre-stated odds** (SUPPORTED 20%, REFUTED 50%). **What it does NOT do is restore the reason:** with D6, D4 and D5 all refuted, this is a **predictor in search of a mechanism** — creditable neither to Kang-Rouwenhorst-Tang nor to "the crowd" as a distinct population — and D7/D8/D9 must clear it before it means anything. **The trailing-price impostor points the wrong way:** the trailing 24h return's own IC against the same forward returns is only −0.020…−0.036, and cell_10 put Spearman(x, trailing return) at −0.44, so the price channel's product-of-correlations contribution is ≈ **+0.009**, opposite in sign to the −0.11 observed; D7 should expect the effect to strengthen under the control, not vanish. Caveats: trade-print returns, not mid (D3 INCONCLUSIVE); 2022Q3 is positive at 1h/2h/4h; sign accuracy only 0.4988→0.5346, so the content is in magnitude and tails. Planning LR 3.0 was pre-committed in `cell_13_rule.md` | 1 | 3.0 | 0.726 | **0.42** |
| e14 | cell_14 D13 **SUPPORTED** (`cell_14_report.md`): D12's effect is **not a stamp or print artifact**. Walking the entry instant forward gives a **smooth, monotone** IC profile at every band horizon with **no cliff anywhere**: retention₁ = IC(ℓ=1)/IC(ℓ=0) is **0.972 / 0.986 / 0.990 / 0.992** at 4/8/12/24h (absolute drop 0.0009–0.0013 of IC), against a 0.80 support floor and a 0.60 cliff floor. Following the pre-committed PIT lag rule (restricted to the implementable lags {2,3,6,12}, since D2 licensed 2 bars) gives **IC^PIT ≤ −0.02 at 4 of 4** horizons — −0.0468 / −0.0789 / −0.0979 / **−0.1155** — on a chosen-ℓ series of **[2,2,2,2,2]** with 0 switches. The cell reproduces cell_13's pooled IC at ℓ=2 to within **0.00004** (asserted), so the two cells cannot silently disagree. A full hour of entry delay costs only 7.4% of the IC at 24h (16.2% at 4h), which is window geometry, not an artifact. First-bar context: Spearman(x, the 5-min print at [t,t+5m]) = **−0.0086** and that bar is **0.38%** of 24h return variance, so the print segment adjacent to the stamp cannot arithmetically produce −0.1138. This also answers most of what D3/e9 left open — bounce acts at lag 1 and cell_09's reversal at lag 2, yet the IC survives a full hour past both. **LR 1.0 was pre-committed in `cell_14_rule.md` as a method gate**, exactly as for e8 and e9: it removes a route to a false effect and says nothing new about the effect's sign or size, so crediting it would double-count cell_13. What it cannot do is recover a mid that does not exist on disk, so the trade-print caveat stands for magnitudes | 1 | 1.0 | 0.726 | **0.42** |
| e15 | cell_15 D14 **SUPPORTED** (`cell_15_report.md`): D12's IC is **not manufactured by overlap**, and the overlap is now priced rather than assumed away. cell_13 measured on ~127,000 stamps whose neighbours share 23h55m of a 24h lookback and nearly all of the label; its rule file declined to claim a p-value and deferred here. **The correction is enormous and the effect survives it.** Effective n collapses from 126,771 to **768** at 24h (**165x**, about **one independent observation per 13.8 hours**), and the naive t of **−40.8** becomes a worst-case Newey-West **−2.91** — a **14x** shrink (7x/9x/11x/14x across the band). Taking the **worst** value of both swept nuisance parameters, HAC t ≤ −2.0 at **4 of 4** band horizons (−2.35 / −2.97 / −3.03 / −2.91) and the **widest** block-bootstrap CI excludes zero at **4 of 4** (upper bounds −0.0040 / −0.0236 / −0.0326 / −0.0436). Three structurally different treatments agree: the parametric effective-n Fisher t (−3.16 at 24h), the HAC t (−2.91), and the non-parametric bootstrap. The engine's own `BlockBootstrapGenerator` was used for T4 rather than a hand-rolled bootstrap. **What it does NOT say, kept in the ledger rather than in a footnote:** the effect is significant but **not overwhelmingly so** — the honest t sits between 2.3 and 3.0, which is a normal-sized finding, not the 40-sigma the naive number implied; and only **2 of 6** quarters clear t ≤ −2.0 on their own at 24h, so the pooled significance rests on **sign consistency across eras** rather than on any single era. 2022Q3 remains the exception (−0.32). **LR 1.0 was pre-committed in `cell_15_rule.md` as a method gate**, exactly as for e8, e9 and e14: cell_13's LR of 3.0 was granted on the assumption that its IC meant something, and this row confirms that assumption rather than adding to it — crediting it again would double-count the same measurement | 1 | 1.0 | 0.726 | **0.42** |

**Posterior: 0.42** after e15 (unchanged from e13; e14 and e15 are method gates by pre-commitment) (0.19 after e12, 0.31 after e11, 0.39 after e10, 0.44 before it). **All
three of H2's premises are refuted on their own pre-committed rules — the concession (D6), the liquidity
demand (D4), the identity of the movers (D5) — and its effect row (D12) is SUPPORTED.** That is a
coherent but uncomfortable state: **something in x predicts the forward return, and H2's stated reason
for it is not what is happening.** The claim as *worded* cannot stand; what stands is the effect. A
surviving H2 therefore needs a **new stated reason**, and the impostor rows **D7 (price), D8 (vol) and
D9 (funding/OI)** are now the rows that decide it. Note the asymmetry deliberately kept in the ledger:
P scores the *effect* proposition (see "The proposition being scored"), which is why a supported D12
moves P up even though the mechanism is gone.

**Cross-moves stated and deliberately NOT applied** (the precedent set at e11): no D4→H1 or D5→H1
likelihood ratio was pre-committed, and choosing one after seeing the result would be post-hoc. D5 is
prima facie adverse to H1 — had a cross-move been applied it would have been roughly LR 0.6, taking H1
from 0.49 to about 0.37. **H1 stays at 0.49 pending C10**, now flagged as its decisive row. No move to
H3 either: H3 is built on **T_s**, the leg cell_12 did *not* find co-moving with R, so PLAN.md's D5 row
wording "H2 collapses toward H3" is **too loose** — H2 collapses toward the *count*-weighted top-trader
leg, which is not H3's quantity. Earlier history: 0.49 with e1 counted; 0.785 × 1.231 = 0.966, which reproduces the old odds,
so the only change is e1's weight). Main rival explanation, which must be a sub-claim in Step 1b: R rises *because*
price fell (dip-buying), so "R up → price down next" may be plain short-horizon price
momentum or reversal wearing a positioning label (impostor, floor row 3). Coverage: R is present over
99.81% of 2020-09-01 → 2023-03-19, **including 2022**, so there is no C19 blackout bias. EXPLORE holds
about 11,300 hours.

## H3 — follow the top traders' position ratio

> A rise in `sum_toptrader_long_short_ratio` predicts a positive forward return over hours to a day,
> because the largest-margin accounts are better informed than the crowd (cookbook Ch.30, smart money).

Born from: source (cookbook). Step-0 corner: inside.

| # | evidence | tier | raw → applied | odds | P |
|---|---|---|---|---|---|
| prior | — | — | — | 0.724 | 0.42 |
| e1 | cookbook Ch.30, smart money (`part-3g-etfs-futures.md` L52) | 4 | 1.2 | 0.869 | 0.465 |
| e2 | KRT: top traders are speculators too, and speculator short-horizon changes carry the *opposite* sign | 4 | 0.9 | 0.782 | 0.439 |
| e3 | tracker #024: COT extreme positioning showed a gross **reversal**, not continuation (header L11; section L2456) ⚑ *coverage unknown* (sample dates not verified) | 3 | 0.7 → 0.899 | 0.703 | 0.413 |
| e4 | lens Forbidden plus #041 ⚑ | 3 | 0.5 → 0.812 | 0.571 | 0.363 |
| e5 | tracker #045 C1c: top-trader lopsidedness falls as the threshold rises, which refutes it as fuel (L432) ⚑. That result is about magnitude | 3 | 0.9 → 0.969 | 0.553 | 0.356 |
| e6 | cells 04/05: T is blank for most of 2022, so any T test sits on C19's conditioned sample | 1 | 0.9 | 0.498 | **0.33** |

## H4 — taker-flow continuation (partly outside the frozen idea axis: flow, not positioning)

> An excess of taker buying over the trailing hours (perp klines `taker_buy_base` / `volume`) predicts a
> positive forward return at 4–12h, because informed traders split their orders over time (Kyle 1985)
> and the price incorporates that flow gradually.

Born from: source (web). Coverage is the best of any candidate: perp from 2020-01 with no gaps, spot
buy/sell volume from 2017.

| # | evidence | tier | raw → applied | odds | P |
|---|---|---|---|---|---|
| prior | — | — | — | 0.724 | 0.42 |
| e1 | arXiv 2607.09426, *The Quarter-Hour Effect* (Binance USDT perps, 2021-01 → 2024-10): "opening order imbalance predicts returns over four to twelve hours", with reversal below 5 min ⚑ (about 42% of its sample is after TRAIN) | 4 | 1.25 | 0.905 | 0.475 |
| e2 | Wen, Bouri, Xu & Zhao (2022, NAJEF; BTC 2013-2020): intraday momentum and reversal *both* occur. The sign is ambiguous | 4 | 1.0 | 0.905 | 0.475 |
| e3 | tracker #043: genuine 1-min signed flow predicts price "+0.008, then goes negative (−0.003 to −0.005 at 15/60/240 min)" (L604) ⚑ *coverage unknown* (sample dates not verified) | 3 | 0.5 → 0.812 | 0.735 | 0.424 |
| e4 | tracker #043/#044: "Flow impact is ~90% permanent and immediate — no propagator decay" (L663). That cuts against gradual incorporation ⚑ *coverage unknown* (sample dates not verified) | 3 | 0.7 → 0.899 | 0.661 | 0.398 |
| e5 | tracker #044: the Binance-priced version is "negative in 7 of 9 years" (L666) ⚑ | 3 | 0.6 → 0.858 | 0.567 | 0.362 |
| e6 | #041 direction ⚑ | 3 | 0.5 → 0.812 | 0.460 | **0.32** |

## H5 — open interest built against price (squeeze)

> When coin-denominated OI rises while price falls over the trailing day, the forward return over hours
> is positive, because new shorts entering into a falling price are leveraged positions that Binance's
> maintenance-margin rule (a named contract, so the lens's "forced" rule is met) forces out on a rebound.

| # | evidence | tier | raw → applied | odds | P |
|---|---|---|---|---|---|
| prior | — | — | — | 0.724 | 0.42 |
| e1 | tracker #045 C2: the fuel × loss interaction is era-ALTERNATING (L437-445) ⚑. It was measured for magnitude | 3 | 0.6 → 0.858 | 0.621 | 0.383 |
| e2 | tracker #045 surviving lead: funding z < −1.5 with price up ≥ 1σ against the shorts → long, +9.71 bp at 1h (L456-458) ⚑. It is kin in mechanism, but it is a funding signal, which is excluded from this corner. I use only its in-TRAIN mechanism, and none of its post-2024-08 numbers | 3 | 1.5 → 1.129 | 0.702 | 0.412 |
| e3 | #041 direction ⚑ | 3 | 0.5 → 0.812 | 0.570 | **0.36** |

Method note (not an LR): OI in USD is a price signal (corr +0.527 with trailing 30d return, L431), so any
test must use OI counted in coins.

## H6 — BTC time-series momentum over 1–4 weeks (OUTSIDE the corner; ELIGIBLE since the 2026-09-14 rule change; not chosen)

**Status change, 2026-09-14 (second invocation).** The runner definition now makes the Step-0 area a
default that may be left with a written reason, and forbids marking a claim ineligible merely for being
outside it. H6 was marked "not eligible" for exactly that reason, so that label is withdrawn. H6 is
weighed below on the same criterion as every other claim. It loses on test power, not on location
(see "Re-check of the first test").

The Step-0 frozen axis is crowd positioning, and this is price only. Its evidence:
- Liu & Tsyvinski (2021, RFS), plus crypto momentum replicated across papers: tier 2, LR 2.0. The
  "across papers" part names no paper and no sample, so ⚑ *coverage unknown* (Liu & Tsyvinski itself is
  published 2021 and is pre-holdout);
- tracker #015: gross real at k = 4wk, Sh 0.71, but "ENTIRELY 2017-mania-driven" (L2709-2713): raw
  1.2 → 1.056 ⚑ *coverage unknown* (sample end not verified);
- #041 direction: 0.812 ⚑ (as flagged at H1-e4; the flag was missing here).

That gives 0.724 × 2.0 × 1.056 × 0.812 = 1.242, so **P = 0.55**. It is the highest P in the ledger.
~~but it sits outside this hunt's corner. It is recorded for a future hunt.~~ (Withdrawn 2026-09-14:
location is no longer a reason to exclude it.) Tracker #015 has already dug this ground (k = 4wk gross
real, "ENTIRELY 2017-mania-driven"). A test here would add a TRAIN-only, era-split re-check of that
verdict. Its power is very low: the EXPLORE slice holds about 24 non-overlapping 4-week windows, or about
130 one-week windows.

## Excluded without scoring

- **Funding-rate claims:** excluded by the Step-0 corner ("funding excluded").
- **arXiv 2602.00776**, *Explainable Patterns in Cryptocurrency Microstructure*: the fetch returned
  only a vague machine summary. It is **not used as evidence**.
- **Bitfinex margin-long "contrarian" posts** (CoinDesk 2026, tier 5): wholly after TRAIN ⚑ and a
  different venue. Not used.

---

## Observations born from data (candidates, not claims)

Each observation is marked with the slice it came from. **FULL-TRAIN (pre-split, non-return)** means it
was seen before this split existed, on predictor-only data with no forward return. Its return test goes
EXPLORE → CONFIRM as usual.

| observation | from | slice of birth | status |
|---|---|---|---|
| T is the slow leg: it moves far less per hour than R | cell_07 | FULL-TRAIN (pre-split, non-return) | enters H2-e7; bears on H1's C11/C18 |
| Spearman is stronger than Pearson (−0.22 vs −0.14): the largest moves oppose each other less | cell_07 | FULL-TRAIN (pre-split, non-return) | shape question for H1/H2 |
| the leg opposition is near zero in 2020Q3/Q4 and on from 2021Q1 | cell_07 | FULL-TRAIN (pre-split, non-return) | stability note |
| within the same 5 minutes, R rises when the perp rises: pooled ρ **+0.301**, +0.24 → +0.43 across 2021Q1 → 2023Q1 (2020Q3 is the exception) | cell_08 | EXPLORE | has the sign D6's concession side bet needs, but at 5 min, not D6's 1h/24h. **Not D6's verdict** |
| R rises after price FELL 10–30 min earlier (ρ −0.055 to −0.117 at k = −2..−6) | cell_08 | EXPLORE | the "R rises because price fell" reading D7 must defeat, seen at 5-min scale |
| small negative ρ just after the stamp (k=+1 −0.034, k=+2 −0.024) | cell_08 | EXPLORE | partly mechanical: bid-ask bounce × the positive same-window co-movement. Outside the claim's 4–24h. Not chased; a test would run on CONFIRM |
| R's content ends about 1 min before the stamp (window minutes −4..−1 at +0.12 to +0.17; the minute ending at t is +0.027) | cell_08 | EXPLORE | alignment detail. Conservative, since no content lies after t |
| in 2020Q3 (Sept 2020, the archive's first month) the alignment peak is at k=−1: R is one bar LATE there, not early | cell_08 | EXPLORE | set ℓ_q = 1 for that quarter, which drives the 2-bar execution lag |
| negative 1-min spikes at offsets ≡ 1 mod 5 (j = −14, −9, +1, +6: −0.058, −0.057, −0.055, −0.060) | cell_08 | EXPLORE | periodic structure at the snapshot cadence. Unexplained, not chased |
| the archive taker ratio matches the kline bar ending at t exactly on 98–100% of stamps per quarter through 2022Q1, then on only 48–62% from 2022Q2 (no other offset ever matches) | cell_08 | FULL-TRAIN (descriptive, no return) | possibly an archive precision change. Not chased |
| Roll's c grows with the sampling interval (pooled 1m 0.86, 5m 4.43, 1h 8.98 bp; 2021Q1 1h 17.35 bp). Under Roll's model it should not, so the negative covariance at coarse sampling is **price reversal, not bounce** | cell_09 | EXPLORE (unconditional prices) | bears on D7: an unconditional hourly reversal exists in 2020Q3/2021Q1, so "R up → price down" must beat trailing-return content |
| 5-min perp returns are negatively autocorrelated at lag 2 (pooled −0.038; negative in 6/6 quarters). Bounce acts at lag 1 only, so this is 10-minute reversal | cell_09 | EXPLORE (unconditional prices) | the 2-bar execution lag does not escape it. Carried to D7 and D13. Not chased |
| about half of cell_08's k=+1 dip is mechanical (0.301 × ac1 −0.0555 = −0.017 vs −0.034, product-of-correlations approximation) | cell_09 | EXPLORE | the rest is either R's own short reversal content or the approximation. Outside 4–24h. Not chased |
| the perp's 2022-02-16 tick change (0.01 → 0.1) does not widen the measured bounce (2022Q1 c_5m 1.09 bp before it, NaN after) | cell_09 | EXPLORE (unconditional prices) | relevant to the C1b re-run, not to D12 |
| same-window co-movement of Δlog R and the perp return **changes sign with the window**: 5m +0.301 → 1h +0.079 → 4h −0.186 → 24h −0.442 | cell_10 | FULL-TRAIN R-era (descriptive, trailing returns only, no forward return) | R reacts **with** price within minutes and **against** it over hours. For D7: x_24h is about −0.44 rank-correlated with the trailing 24h return, so the impostor risk is large. A "≤1h concession" H2 variant sits outside the claim's 4–24h and is a future-hunt candidate, not chased |
| the 24h anti-co-movement strengthens over time (2021H1 −0.02/−0.16 → −0.47…−0.78 from 2021Q3) | cell_10 | FULL-TRAIN R-era (descriptive) | a regime shift in how the account population responds to daily moves. Relevant to D19 stability. Not chased |
| taker imbalance co-moves with Δlog R **positively within an hour (+0.136, 11/11 quarters) and negatively over a day (−0.465, 0/10)** — the same time-scale sign flip cell_10 found in returns | cell_11 | FULL-TRAIN R-era (descriptive, trailing flow only, no forward return) | the two mechanism rows agree on the shape. A "≤ 1h" variant of H2 is a future-hunt candidate; **not chased** in this run |
| controlling for the same-window return halves the 24h figure but does not flip it (−0.465 raw → −0.273 rank-partial) | cell_11 | FULL-TRAIN R-era (descriptive) | the R-up / aggressive-selling relation is not only the price channel. Bears directly on D7 |
| Spearman(taker imbalance, same-window return) is **+0.65 … +0.70** at every k | cell_11 | FULL-TRAIN R-era (descriptive) | the sanity gate D4's own number needed: the flow column behaves as its name says |
| the venue's aggressive flow is mildly net **sell** on average (mean imb −0.0026 … −0.0035; only 42% of 24h windows > 0) while the volume-weighted taker-buy share is 0.4991 | cell_11 | FULL-TRAIN (descriptive) | structural venue fact, unexplained. Not chased |
| **the two top-trader columns are different series pointing opposite ways**: `count_toptrader_ls` vs `sum_toptrader_ls` are numerically equal on **0.0000%** of 175,194 shared stamps (level Pearson +0.2487), and relate to Δ_1h log R at **+0.812** and **−0.222** respectively | cell_12 | FULL-TRAIN R-era (descriptive, predictor vs predictor, no return) | the single most consequential finding of the cell. Every later row that says "T" must say **which**. Drives D11's widening and H1's C10 flag |
| the smart-money/crowd opposition in this dataset is a **count-vs-notional weighting** effect, not a population split | cell_12 | FULL-TRAIN R-era (descriptive) | bears directly on H1's C10 and on H3's premise. Recorded, not chased in this run |
| R–T_c co-movement **strengthens with window length** (R² 0.6117 at 5m → 0.6590 at 1h → 0.7174 at 4h → 0.8516 at 24h) | cell_12 | FULL-TRAIN R-era (descriptive) | the two account ratios agree more about the day than the minute. Unexplained. Not chased |
| R–T_c co-movement is **weakest in the two most recent populated quarters** (2022Q4 0.457, 2023Q1 0.501 vs 0.64–0.81 earlier) | cell_12 | FULL-TRAIN R-era (descriptive) | possible drift in how the top-trader tier is populated or defined. Stability note. Not chased |
| **census discrepancy:** cell_12 counts 261,580 usable R stamps (exact 5-min grid, R>0, de-duplicated) vs cell_01's 267,339 non-null | cell_12 | FULL-TRAIN (descriptive) | cannot affect D5 (pairs require exact-grid stamps on both legs; 1h count matches cell_07's G hours to within 39). **RESOLVED for filtered counts by cell_13**, which reproduces 261,580 exactly under the same filter — the gap is the filter, not a data defect |
| the forward IC **strengthens monotonically with horizon across the whole grid** (1h −0.016 → 2h −0.028 → 4h −0.045 → 8h −0.078 → 12h −0.094 → 24h −0.114), with **no peak inside the tested band** | cell_13 | EXPLORE | the natural horizon may lie **beyond 24h**, outside the claim's band and outside the grid inherited from pre-restart files. Future-hunt candidate; **not chased** — its confirming test would have to run on CONFIRM |
| the PIT horizon rule is pinned to the **grid edge**: because IC strengthens monotonically in h, argmin lands on 24h in 4 of 5 scored quarters, so "follow the PIT rule" is in practice "take the longest horizon on the grid" | cell_13 | EXPLORE | an honest characterisation of what the followed mechanism is doing. It makes IC^PIT robust (1 switch only) but means the rule is not discriminating between horizons — it is hitting a boundary. Bears on D10 (attribution) and on any grid extension |
| **sign accuracy is barely above chance** (0.4988 at 1h → 0.5346 at 24h) while the 24h top-minus-bottom quintile spread is −128 bp, and the tails are lopsided (Q1 +82.7 bp vs Q5 −45.4 bp at 24h) | cell_13 | EXPLORE | the content is in **magnitude and tails, not hit rate**. D15 (shape) and D16 (symmetry) inherit this directly; the lopsidedness is prima facie against D16's symmetry bet |
| **the trailing 24h return's own forward IC is weak** (−0.020 to −0.036 across the grid) while x's is −0.11, and x is −0.44 rank-correlated with that trailing return | cell_13 | EXPLORE | so the price channel's product-of-correlations contribution to x's forward IC is ≈ **+0.009 — the opposite sign**. The "R rises because price fell" impostor cannot manufacture this effect. Approximation only; **D7 does the residualisation** and should expect a strengthening, not a vanishing |
| **2022Q3 is the one quarter that breaks the pattern** (+0.0118 at 1h, +0.0060 at 2h, +0.0054 at 4h, and only −0.0295 at 24h) | cell_13 | EXPLORE | the single quarter that would fail criterion (c) at a stricter threshold. D19 (stability) must read it directly rather than through the pooled number. Unexplained. Not chased |
| **the effect is barely latency-sensitive**: a full hour of entry delay costs only **7.4%** of the IC at 24h and 16.2% at 4h, and the profile is smooth and monotone in the lag at every horizon | cell_14 | EXPLORE | this is not a speed race, which is unusual for anything microstructural and is further evidence against the artifact reading. A signal-construction input for a later stage; **not acted on here** |
| **the PIT lag rule is pinned to the boundary** of the implementable set: because IC is monotone in ℓ, argmin always lands on the smallest implementable lag, so "follow the rule" is in practice "act as soon as D2 permits" (chosen-ℓ [2,2,2,2,2], 0 switches, at every band horizon) | cell_14 | EXPLORE | an honest characterisation of the followed mechanism — robust, but not discriminating between lags. The same boundary effect cell_13 recorded for its horizon rule |
| **x's content is almost absent from the print next to the stamp**: Spearman(x_24h, the 5-min return over [t,t+5m]) = **−0.0086**, against cell_08's −0.034 for the **5-minute** change in R | cell_14 | EXPLORE | the 24h change and the 5-min change in R are different predictors, and the 24h one carries almost nothing in the segment where bounce lives. Bears on D7 and on any later short-horizon variant |
| 2022Q3's anomaly **strengthens with the lag** at 4h (+0.0038 at ℓ=0 rising to +0.0080 at ℓ=12), i.e. the wrong-signed quarter gets more wrong-signed the later one enters | cell_14 | EXPLORE | a detail D19 should read alongside the quarter itself. Unexplained. Not chased |
| **the overlap costs ~99.4% of the nominal sample**: effective n falls from 126,771 to **768** at 24h (165x), 1,178 at 12h, 1,655 at 8h, 3,324 at 4h — about **one independent observation per 13.8 h** at 24h | cell_15 | EXPLORE | the quantitative form of why cell_13's rule file refused to claim a p-value. Any later stage that counts observations on this predictor — DSR deflation included — must use n_eff, not n. **A signal-construction and evaluation input, recorded, not acted on here** |
| **statistical strength peaks MID-BAND, not where the IC is largest**: worst-case HAC t is −2.35 / −2.97 / **−3.03** / −2.91 at 4/8/12/24h, so 12h is the strongest t even though 24h has the largest \|IC\| (0.1138 vs 0.0941) | cell_15 | EXPLORE | n_eff falls faster with horizon than the IC grows. It means the **natural horizon for a TRADE may be shorter than the natural horizon for the CORRELATION** — and it cuts against cell_13's "the peak may lie beyond 24h" observation, which was read off the IC alone. Future-hunt candidate, born on EXPLORE, **not chased**; its confirming test would run on CONFIRM |
| **only 2 of 6 quarters clear t ≤ −2.0 on their own** at 24h (2021Q3 −2.39, 2023Q1 −2.22); the pooled significance rests on **sign consistency across eras**, not on any single era | cell_15 | EXPLORE | the honest characterisation of a 4-of-4 pass. It is exactly what the decay-first gate is for (0 sign flips, no monotone decay), but it means no single quarter would have established this effect alone. **D19 (stability) inherits this directly** |
| the two parametric corrections agree closely and independently: effective-n Fisher t vs Newey-West HAC t is −2.58/−2.35 (4h), −3.19/−2.97 (8h), −3.23/−3.03 (12h), **−3.16/−2.91** (24h) | cell_15 | EXPLORE | two different models of the same dependence landing within ~0.25 of each other, with the non-parametric bootstrap agreeing as well. Raises confidence in the correction itself rather than in the effect |

## Choice of the first test

**H2, on EXPLORE.** The reason is not that it has the highest P: H1 and H2 are tied at 0.49, and H6
is higher but outside the corner. There are three reasons:

1. **One test moves two claims.** R is a leg of G. H1's attribution row (C12) needs R's forward IC
   anyway. My planning estimates, stated before any test, for what an H2 EXPLORE result would do:

   | H2 on EXPLORE | tier-1 LR | H2 moves to | H1 moves to |
   |---|---|---|---|
   | supported | ≈3 | 0.49 → ≈0.74 | 0.49 → ≈0.56 (the retail leg could carry G) |
   | refuted | ≈0.33 | 0.49 → ≈0.24 | 0.49 → ≈0.41 (G's content would then have to live in T, and H3 sits at 0.33) |

   Testing H1 first moves H2 very little.
2. **Maximum entropy with the most power.** Both H1 and H2 sit at 0.49, so the expected update is
   largest. R has about 11,300 EXPLORE hours, with 2022 included and no blackout. G has 6,976, on a
   state-biased sample.
3. **It puts the programme's own prior selection under an independent protocol.** H2's strongest single
   piece of evidence (e1) is an earlier study's selected feature. That is exactly the kind of tracker
   belief the rules say to hold at about 30%, and it most needs a fresh check. **Caveat:** CONFIRM is not
   fresh relative to that study, because it fitted on all of TRAIN. So a CONFIRM pass for H2 counts for
   less than a CONFIRM pass for a claim nobody has fitted, and the Step-1b rule file must say so.

## Re-check of the first test (2026-09-14, second invocation; no data touched)

The two rules that changed:
- H2-e1 is inadmissible, because its source is off-limits.
- H6 may no longer be excluded for being outside the corner.

Re-scored ledger: **H6 0.55 · H1 0.49 · H2 0.44 · H5 0.36 · H3 0.33 · H4 0.32.**

**Criterion (unchanged): the test that moves beliefs most.** For each claim I compute the expected
absolute update E|ΔP| = P·(P_s − P) + (1 − P)·(P − P_r), with P(supported) ≈ P. P_s and P_r are the
posteriors after a supported and a refuted tier-1 verdict. The LR pairs below are **planning estimates,
stated before any test**. A lower-power test gets a pair nearer 1, with log-LR scaled by usable EXPLORE
sample.

| claim | P | EXPLORE sample | LR pair (s / r) | P_s / P_r | E\|ΔP\| own | cross-move | total |
|---|---|---|---|---|---|---|---|
| H2 | 0.44 | 11,328 h, no blackout | 3 / 0.33 | 0.70 / 0.21 | **0.246** | H1 → 0.56 / 0.41: 0.076 | **0.32** |
| H5 | 0.36 | OI in coins over the same 11,328 h | 3 / 0.33 | 0.63 / 0.16 | 0.225 | ≈ 0 | 0.23 |
| H4 | 0.32 | perp klines from 2020-01 | 3 / 0.33 | 0.58 / 0.13 | 0.21 | ≈ 0 | 0.21 |
| H1 | 0.49 | 6,976 h, state-biased (C19) | 1.97 / 0.51 (ln 3 × 0.616) | 0.65 / 0.33 | 0.163 | H2 small (H1's first effect row is on G; R-alone is its 9th row, C12) | 0.17 |
| H6 | 0.55 | ≈24 non-overlapping 4-week / ≈130 one-week obs | ≈1.3 / 0.77 | 0.62 / 0.49 | 0.065 | none | 0.07 |
| H3 | 0.33 | T: blacked out in 2022 (C19 sample) | < H1's pair | — | < 0.16 | — | — |

**Verdict: H2 stands as the first test, on narrower grounds.** Reason 3 of the original choice ("it
puts the x099 selection under an independent check") is **struck**, because it was the contamination
itself. Reasons 1 (one test moves two claims) and 2 (the most power) survive, and with e1 struck H2 still
has the largest expected update. Its lead over H5, which is uncontaminated and has the same power, is 0.02
on its own update and 0.09 in total. That is a planning estimate, not a measurement.

**What the re-check cannot cure, stated so that nobody reads more into it.**
- I know that an earlier study selected a transform of R at 12h. That knowledge cannot be un-read, so
  this choice is not independent of the withheld study, whatever the arithmetic says.
- The earlier study's search over TRAIN is a set of looks that this run's `ATTEMPTS.md` cannot count. The
  engine downstream should treat H2 as inheriting an **unknown additional look count**.
- An H2 result from this run is **not an independent replication** of the withheld study, in either
  direction.

**Safeguards carried into Step 1b.**
- Every parameter grid is inherited from a file written before the 2026-09-14 restart, and no value is
  added, removed or privileged because of the leak:
  - horizons {1,2,4,8,12,24}h, from H1's C4;
  - lookbacks {6,24,72,168,720}h, from cell_04;
  - execution lags {0,1,3,6,12} five-minute bars, from H1's C13.
- The x099 study's frozen point (12h, a 7-day window, a +1 stamp shift) is reported like any other grid
  value and is never treated as a prior best.
- The stamp alignment is **measured** (D2), not assumed from the leak.
- **Caveat:** the pre-restart invocations cite `SPLITS.md` rule 1 for the TRAIN bound, so I cannot show
  that they never saw its other sections.

## Counters

- CONFIRM looks spent: **0**
- EXPLORE forward-return looks: **4 cells** (cell_08, D2 alignment: 16 forward offsets at 1–30 min, none used to choose a signal; **cell_13, D12 the effect row: 6 horizons × 2 samplings × 6 quarters, all reported, one PIT rule followed**; **cell_14, D13 the artifact row: 6 lags × 4 horizons × 2 samplings × 6 quarters, all reported, one PIT lag rule followed per band horizon**; **cell_15, D14 the overlap/significance row: NO new specification — cell_13's exact ℓ=2 sample re-priced for uncertainty; 3 HAC truncations × 3 bootstrap block lengths × 4 horizons, all reported, both nuisance grids worst-case aggregated with no PIT rule claimed**)
- EXPLORE cells with no predictor-conditional look: **1** (cell_09, D3: unconditional price autocovariances and variances)
- Descriptive cells on all TRAIN, no forward return: **3** (cell_10, D6: predictor vs same-window trailing return; cell_11, D4: predictor vs same-window trailing taker imbalance; cell_12, D5: predictor vs predictor, no price column opened)
- Claims in the ledger: 6 scored (H1–H6) and 2 excluded unscored
