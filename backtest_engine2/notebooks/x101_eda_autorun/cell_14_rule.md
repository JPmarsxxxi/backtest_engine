# cell_14 — pre-committed decision rule (H2 sub-claim D13)

**Written BEFORE cell_14.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**D13 (claim-specific, "not a stamp artifact")** — *D12's negative forward IC is not manufactured by
publication timing or by the trade print adjacent to the snapshot stamp.* Falsifiable by, in PLAN.md's
own words: **"D12's IC at execution lags {0,1,3,6,12} 5-min bars; a cliff between 0 and 1 → artifact."**

## What dies if it fails

**D12 — the only leg of H2 still standing.** D6, D4 and D5 refuted all three of the claim's premises;
cell_13 found the effect anyway (IC^PIT −0.1104). If that effect turns out to live in the minutes
around the stamp, then it is publication timing or bid-ask bounce wearing a positioning label, H2 is
refuted end to end, and the downstream engine must never see it. If it survives, the effect is real
enough to be worth the impostor rows (D7 price, D8 vol, D9 funding/OI) that now decide H2.

A pass here does **not** restore the claim's reason. It removes one route to a false effect, exactly
as D2 and D3 did.

## Test — named, and where it comes from

**Spearman rank information coefficient of the lagged predictor against the forward return, measured
as a profile across execution lags — i.e. a lead-lag cross-correlation in the entry lag.**

- **Skill-14c menu row, quoted:** *"X predicts forward Y → IC (Pearson/Spearman) at horizons
  τ ∈ {1, 5, 20}; **lead-lag cross-correlation**."* D13 is that row's second tool: the same IC
  recomputed as the entry instant is walked forward, which is what distinguishes a forward effect
  (flat in the entry lag) from a stamp/print artifact (a cliff in the entry lag).
- **Spearman, not Pearson**, matching cells 07/09/10/11/12/13 so the numbers are comparable.
- **Secondary, claim-specific:** the **first-bar decomposition** — the IC of x against the single
  5-minute return immediately after the stamp, set beside that bar's share of the h-hour return
  variance. Off-menu, so its claim is stated: it asks *"can the microstructure segment adjacent to
  the stamp arithmetically account for the pooled IC at h?"* — a direct quantitative test of the
  artifact story, not a general diagnostic. **Context only, no verdict weight.**

### Skills read for this cell, and what governs

- **14c** governs (menu row above).
- **19-decay** re-checked: it governs Stage-7 smoothing of a finished signal. Nothing is smoothed
  here; x is the raw 24h log change and the lag is an entry offset, not a decay constant.
- **04-costs** does **not** govern: no cost number is computed or charged in this cell. Entering
  later costs nothing extra in this test — D22 is the cost row.
- **20-evaluate** does not govern: no PnL, no positions, no book (14c: *"if you're computing PnL,
  you've left EDA"*).

### Engine primitives — gap re-declared (unchanged from cell_13)

`C:\Users\User\backtest_engine\backtest\` ships **no IC, no rank-correlation and no general
correlation primitive**; `metrics.information_ratio` is excess-return-over-benchmark on a PnL series,
not an information coefficient, and is not a substitute. `splitters.WalkForward` and
`CombinatorialPurgedCV` index by integer bar over one contiguous series and cannot express the
calendar-quarter-parity split frozen in `x101_SPLITS.md`. Three options (use the closest primitive /
extend the engine separately / drop the sub-claim): **option (1) taken** — `scipy.stats.spearmanr`
and an in-cell quarter mask built exactly as cells 08/09/13 built it. Stated, not taken silently.

## Data and what each column IS

| file | column | what it IS | knowable |
|---|---|---|---|
| `data/btcusdt_metrics_5m.parquet` | `count_long_short_ratio` (**R**) | long/short ratio across **all accounts**, counted in **accounts**. Not a price | at its stamp — D2/cell_08 measured that the snapshot window **closes** at `create_time` |
| `data/binance_btcusdtperp_5m.parquet` | `close` | Binance USD-M **PERP** 5-min kline close = a **TRADE PRINT**. Not a bid, not an ask, not a mid, not indicative | at `close_time`; P(u) = close of the bar whose `close_time` is u − 1 ms — the convention of cells 08/09/10/11/13 |

**The metrics file's own `o,h,l,c,v,n,tbv` are NOT read** (cell_08 trap: its `c` = P(t+5m), a 5-minute
look-ahead). Prices come only from the perp kline file.

**Mid vs trade print — the standing hygiene exception, restated.** Returns should come from the mid.
There is **no BTC bid/ask on disk intersecting TRAIN** (cell_03 audited it; the only quote files are
wholly post-TRAIN and fetching post-TRAIN quotes is forbidden). So every return here is
**trade-print-to-trade-print**. D3/cell_09 was INCONCLUSIVE on what that costs (worst-case Roll bounce
0.67% of a 4h return's variance pooled, but >1% in 2 of 6 quarters on the 1h sampling). **This cell is
the tighter test D3 deferred to**: bounce acts at lag 1 and cell_09 measured 5-min reversal at lag 2,
so if either drives D12's IC, walking the entry lag forward must destroy it.

TRAIN only, sliced at read to ≤ 2023-03-19 23:59:59 and asserted in-cell. **No label may reach past
the TRAIN bound** — enforced by the purge and asserted. **CONFIRM is not opened by this cell.**

## Definitions fixed here

- **x(t) = log R(t) − log R(t − 24h)** on the exact 5-min stamp grid, both endpoints present and
  positive, a missing endpoint **dropped, never bridged** — identical to cell_13.
- **Execution lag ℓ, in 5-minute bars. Entry instant t_e(ℓ) = t + 5ℓ minutes.**
- **fwd(ℓ,h)(t) = log P(t_e(ℓ) + h) − log P(t_e(ℓ))**, so the *whole* labelled window moves with the
  lag. The horizon length is held fixed at h; only the entry moves.
- **Lag grid Λ = {0, 1, 2, 3, 6, 12} bars** (0, 5, 10, 15, 30, 60 minutes), split into:
  - **Λ_d = {0, 1} — DIAGNOSTIC ONLY, not implementable.** D2/cell_08 handed down an execution lag of
    2 bars (ℓ_final 1 from 2020Q3's one-bar-late stamp, plus 1 bar publication allowance). Acting at
    ℓ = 0 or 1 assumes a publication speed D2 did not license. These two lags exist in this cell for
    exactly one purpose: **to locate the cliff PLAN.md names**. No headline number is ever taken from
    them and they are excluded from the PIT rule below.
  - **Λ_i = {2, 3, 6, 12} — IMPLEMENTABLE.** ℓ = 2 is D12's operating point.
  - **Provenance of the grid:** {0,1,3,6,12} is inherited **verbatim** from H1's C13 row, written
    before the 2026-09-14 restart. **ℓ = 2 is added** for one stated reason — it is D12's own
    operating point, so without it this cell cannot be compared to cell_13 at all. No value is added,
    removed or privileged for any other reason, and nothing here is inherited from the off-limits
    x099 material (whose frozen point was a **+1** stamp shift; that is not privileged here and ℓ = 1
    is in fact classed as non-implementable).
- **Horizon band D = {4, 8, 12, 24}h** — the claim's own band, exactly as cell_13. **h is NOT swept
  in this cell**: all four band horizons are reported at every lag and the criteria count horizons,
  so no horizon is selected. 1h and 2h are not computed here (cell_13 reported them as census; they
  are outside the claim and would only add lag×horizon cells with no decision attached).
- **Slice: EXPLORE only** (`x101_SPLITS.md`: Q1 and Q3 of every year). **Embargo** t ≥ quarter start
  + 24h. **Purge** t_e(ℓ) + h ≤ min(quarter end, TRAIN_HI) — recomputed per (ℓ,h), so a later entry
  purges slightly harder. A feature lookback may cross a quarter boundary; a label may not.
- **Populated** = ≥ 2,000 usable pairs at that (ℓ,h) on the primary sampling — cell_13's threshold.
- **Primary sampling = every usable 5-min stamp (overlapping).** The Spearman point estimate is
  unbiased under overlap; overlap damages the standard error, not the estimate. **No p-value or CI is
  claimed**, and inference stays deferred to D14. A non-overlapping census (step-h grid anchored
  00:00 UTC) is printed beside it at every (ℓ,h).
- **Self-consistency assert:** at ℓ = 2 this cell reconstructs cell_13's sample by the identical code
  path, so its pooled IC at each band horizon must reproduce cell_13's printed values
  (4h −0.0447, 8h −0.0784, 12h −0.0941, 24h −0.1138) to within **0.0005**. A mismatch means one of the
  two cells is wrong and is reported as a defect, not absorbed.

### Retention — the statistic the cliff is read from

For each band horizon h, with pooled primary IC written IC(ℓ,h):

**retention₁(h) = IC(1,h) / IC(0,h)**

A genuine forward effect at 4–24h barely notices a 5-minute shift of the entry (5 min is 2.1% of a 4h
window and 0.35% of a 24h window), so retention₁ should sit near 1. An artifact living in the print
adjacent to the stamp dies when that print is stepped over, so retention₁ collapses toward 0 or below.
Ratios are only read where |IC(0,h)| ≥ 0.02, so the denominator is never near zero; where it is not,
the horizon is reported as **undefined** and counted against neither side.

## Decision rule (decay-first: the quarter table is printed BEFORE any pooled number)

- **SUPPORTED** — the effect is not a stamp artifact — if **all** of:
  - **(a) [THE HEADLINE]** following the PIT lag rule (below) gives **IC^PIT(h) ≤ −0.02 at ≥ 3 of the
    4 band horizons**;
  - **(b) NO CLIFF:** retention₁(h) ≥ **0.80** at ≥ 3 of the 4 band horizons;
  - **(c) OPERATING POINT SURVIVES:** IC(2,h) ≤ −0.02 at ≥ 3 of the 4 band horizons;
  - **(d)** the decay-first gate passes at (ℓ = 2, h = 24h): the per-quarter IC series neither
    **alternates** (≥ 4 sign flips over the 5 transitions) nor **decays monotonically**
    (Spearman of quarter order vs IC ≥ +0.80 **and** both of the two most recent populated quarters
    > −0.02).
- **REFUTED — it IS an artifact** — if **either**:
  - **(e) CLIFF:** retention₁(h) < **0.60** at ≥ 2 of the 4 band horizons;
  - **(f) ONLY UNIMPLEMENTABLE:** IC(ℓ,h) > −0.02 for **every** ℓ ∈ Λ_i at ≥ 3 of 4 band horizons,
    **while** IC(0,h) ≤ −0.02 at ≥ 3 of 4 — i.e. the effect exists only where it cannot be traded.
- **REFUTED by the decay-first gate**, regardless of (a)–(c), if (d) fails.
- **INCONCLUSIVE** otherwise — including retention₁ landing in the 0.60–0.80 band at most horizons,
  and any split where (b) and (e) disagree across the band.

**Why 0.80 and 0.60.** They are geometry, not tuning. A 5-minute entry shift moves 2.1% of a 4h
window and 0.35% of a 24h window, so a real effect should retain essentially all of its IC and 0.80
is already generous. A print-adjacent artifact has no reason to survive stepping over the print at
all, so 0.60 is a conservative floor for calling a cliff — well below anything ordinary sampling
noise on ~127,000 overlapping pairs would produce. The ±0.02 size floor is cell_13's, unchanged and
not re-tuned.

## Parameters — the four required items

The swept parameter is **ℓ**. (h is not swept: every band horizon is reported and the criteria count
horizons rather than selecting one.)

1. **Full sweep.** IC at **every** ℓ ∈ {0,1,2,3,6,12} × **every** h ∈ {4,8,12,24} × **every** EXPLORE
   quarter × **both** samplings, plus pooled rows, n, and retention₁ at every band horizon. Every
   number printed, none hidden.
2. **PIT selection mechanism, stated before running.** Entering EXPLORE quarter q, choose
   **ℓ\*(q,h) = argmin over Λ_i = {2,3,6,12} of the pooled IC at horizon h computed on the EXPLORE
   quarters strictly EARLIER than q** (most negative wins; the claim predicts a negative IC). Only
   data strictly before q enters the choice. **Λ_d = {0,1} is excluded from the choice** because D2
   did not license acting there — a PIT rule may not select an unimplementable lag. **The first
   EXPLORE quarter makes no choice and is EXCLUDED**; no default lag is invented to fill it.
3. **The chosen-ℓ series** ℓ\*(q,h) is printed as a series across quarters 2…6 at each band horizon,
   not as one number. If it flips around, that is itself the finding and is reported as such.
4. **The result of FOLLOWING the mechanism** — **IC^PIT(h)**, the n-weighted mean over quarters 2…6
   of each quarter's IC at its **own** ℓ\*(q,h) — **is the headline** and enters criterion (a). The
   best cell's number (the most negative IC(ℓ,h) anywhere in the sweep) is printed and **labelled
   CONTEXT, not a result**.

## Context (printed, explicitly NO verdict weight)

- **First-bar decomposition:** Spearman(x, r₅) where r₅ is the single 5-minute return over
  [t, t+5m] — the print segment adjacent to the stamp, which cell_08 measured at −0.034 — together
  with that bar's share of the h-hour return variance (≈ 5min/h under i.i.d. increments, and the
  realised share printed). The question: *can that segment arithmetically account for IC(2,h)?*
- **Absolute drop** |IC(0,h) − IC(1,h)| at each band horizon, beside the ratio, so a large ratio
  change on a small absolute base cannot mislead.
- **The whole lag profile** ℓ = 0 → 12 bars (one hour of entry delay), which says how quickly the
  edge is given away by being late — a signal-construction input for a later stage, not a verdict.
- **Non-overlapping census** at every (ℓ,h).
- **The D3 straddle caveat** restated next to the verdict.

## What the verdict does to the ledger (pre-committed planning LRs, tier 1)

H2 currently stands at **P 0.42, odds 0.726**.

- **SUPPORTED → LR 1.0 → P stays 0.42.** This is a **method gate**, exactly as D2 (e8) and D3 (e9)
  were: it removes a route to a false effect, and says nothing new about the sign or size of the
  forward effect that D12 has not already said. Recording it as fresh confirmatory evidence would be
  double-counting cell_13. **Stated now so that a pass cannot be inflated after the fact.**
- **REFUTED → LR 0.20 → odds 0.145 → P ≈ 0.13.** Severe and asymmetric on purpose: an artifact
  verdict would retract the only leg H2 has left, and with all three premises already refuted there
  would be nothing supporting the claim at all. It is not 0.0 because a cliff at 4–24h would be a
  strange enough result to warrant re-checking the price alignment before writing H2 off.
- **INCONCLUSIVE → LR 1.0**, with D12 carrying an explicit artifact caveat into D7/D8/D9.

## Look count

**+1 EXPLORE forward-return cell.** 6 lags × 4 horizons × 2 samplings × 6 quarters, all reported; one
PIT rule followed per band horizon; **0 CONFIRM looks**.

## What I expect

**Leaning towards SUPPORTED, more strongly than at any previous row.** The arithmetic is against the
artifact story before the cell runs: one 5-minute bar is 0.35% of a 24h window, and cell_08's
after-stamp IC at that bar was only −0.034, so the segment cannot arithmetically produce −0.114 at
24h — cell_13's effect also *grows* with horizon, which is the opposite of what a fixed-size
microstructure artifact does (it would dilute as the window lengthens). Against that: cell_09 found
genuine unconditional 10-minute reversal (r₅ ACF lag 2 −0.038 in 6/6 quarters), and D12's operating
point ℓ = 2 sits exactly there, so some of the short-horizon end may be reversal rather than
positioning. I also expect a visible, legitimate decay at **4h** as ℓ goes to 12 bars, because an
hour is 25% of that window — that is geometry, not an artifact, and the rule counts horizons rather
than pooling them for exactly this reason.

**Rough odds, stated before running: SUPPORTED 70%, INCONCLUSIVE 20%, REFUTED 10%.**
