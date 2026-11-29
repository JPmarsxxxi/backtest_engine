# cell_15 — pre-committed decision rule (H2 sub-claim D14)

**Written BEFORE cell_15.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**D14 (claim-specific, "significance is not manufactured by overlap")** — *D12's negative forward IC
is distinguishable from zero under inference that accounts for the dependence created by a 24h
lookback and an up-to-24h forward window.* Falsifiable by, in PLAN.md's own words: **"effective n;
Newey-West with lag ≥ L + h; IC on non-overlapping subsamples; block bootstrap."**

## What dies if it fails

**D12 — the only leg of H2 still standing.** D6, D4 and D5 refuted all three premises; cell_13 found
the effect anyway and cell_14 showed it is not a stamp or print artifact. But every number so far has
come from an **overlapping** sample of ~127,000 five-minute stamps in which consecutive observations
share 23h55m of their 24h lookback and almost all of their forward window. cell_13's rule file
explicitly **declined to claim a p-value or CI** and deferred inference to this row. If the effect is
inside noise once that dependence is priced, the −0.1138 is an artifact of counting the same
information 127,000 times, H2 has nothing left, and the engine downstream must never see it.

A pass here does **not** restore the claim's reason, and does not make the effect larger. It removes
one route to a false effect, exactly as D2, D3 and D13 did.

## Test — named, and where it comes from

The claim type is **"X predicts forward Y"**, whose skill-14c menu row is *"IC (Pearson/Spearman) at
horizons τ ∈ {1, 5, 20}; lead-lag cross-correlation."* D12 ran that row and D13 ran its second tool.
**D14 does not measure a new quantity — it re-prices the uncertainty of the one already measured.**
14c's menu has no inference row, so all four tools below are **off-menu and each states which claim
it tests**, as the runner definition requires.

| # | test | which claim it tests | off-menu justification |
|---|---|---|---|
| **T1** | **Effective sample size** n_eff = n / (1 + 2·Σ_k ρ_x(k)·ρ_f(k)), the Bartlett / Bayley-Hammersley variance of a correlation between two autocorrelated series, computed **on ranks** (Spearman = Pearson on ranks) | *"how many independent observations does this IC actually rest on?"* — the direct quantitative form of the overlap objection | closed-form, ~5 lines; 14c explicitly licenses hand-rolled small estimators ("Hurst / variance-ratio / OU-half-life, ~10 lines each") |
| **T2** | **Newey-West (HAC) t-statistic** on the slope of OLS of z-scored rank(fwd) on z-scored rank(x) — that slope **is** the Spearman ρ, so its HAC t is the IC's t | *"is the IC different from zero when the standard error is allowed to absorb serial dependence out to the full overlap length?"* | the standard econometric answer to overlapping labels; statsmodels is on 14c's licensed-library list |
| **T3** | **Non-overlapping subsample IC** with Fisher-z CIs, step-h grid anchored 00:00 UTC | *"does the effect survive when the overlap is removed outright rather than corrected for?"* — the assumption-free cross-check on T1/T2 | already the census sampling of cells 13/14; here it carries a CI |
| **T4** | **Stationary block bootstrap** of the pooled IC, resampling paired rows in blocks long enough to span the overlap | *"what is the sampling distribution of this IC under a null that keeps the serial dependence?"* — non-parametric, assumes no functional form for the dependence | PLAN.md's own D14 row names it |

**All four must point the same way for a verdict.** T1 and T2 are parametric corrections, T3 removes
the problem by construction, T4 is non-parametric. Agreement across three different treatments of the
same dependence is the evidence; a split is INCONCLUSIVE by the rule below.

### Skills read for this cell, and what governs

- **14c** governs (claim type above, plus its licensed-library list).
- **20-evaluate** re-checked and does **not** govern: no PnL, no positions, no book (14c: *"if you're
  computing PnL, you've left EDA"*). The t-stat here is on an IC, not on a return series.
- **04-costs** does not govern: no cost number is computed or charged. D22 is the cost row.
- **19-decay** does not govern: nothing is smoothed.

### Engine primitives — the gap, re-declared and PARTLY CLOSED

Re-audited `C:\Users\User\backtest_engine\backtest\` for this cell specifically:

- **Block bootstrap — the engine HAS it, so it is USED.**
  `backtest.simulation.generators.BlockBootstrapGenerator` is a stationary bootstrap (Politis &
  Romano 1994) with geometric block lengths and a `fit()` block-length heuristic (2 × mean
  first-insignificant ACF lag). Verified before writing this file: its `sample()` indexes
  `self.real[idx]`, i.e. it resamples **whole rows**, so passing a `T×2` matrix of
  `[rank(x), rank(fwd)]` preserves each pair's alignment and the serial dependence of both columns —
  which is exactly a stationary bootstrap of paired observations. **This is the engine's primitive
  used for its own purpose, not a re-implementation.** One adaptation is stated, not hidden: the
  class is written for *return* matrices and its `config()` says `kind: block_bootstrap`; nothing in
  it is return-specific, as it only ever indexes rows.
- **HAC / Newey-West — the engine ships NONE.** Grepped: the only matches for `newey` in `backtest/`
  are absent entirely; `selection/dsr.py` ships `dsr()` and `expected_max_sr()` (Deflated Sharpe,
  a *multiple-testing* deflation on a PnL series, not an overlap correction on an IC) and
  `metrics.core.sharpe_var_term` is the PSR variance term for a Sharpe, not for a correlation.
  Neither is a substitute. **Three options** (use the closest existing primitive / extend the engine
  separately / drop the sub-claim): **option (1) is unavailable** because no closest primitive
  exists; **option (2) is out of scope** for an EDA cell and outside my write scope; so the tool is
  `statsmodels.api.OLS(...).fit(cov_type="HAC", cov_kwds={"maxlags": ...})`, which 14c names as a
  freely usable EDA library rather than an engine primitive to be forked. **Stated, not taken
  silently.**
- **Effective n — no engine primitive**; closed-form, as licensed above.
- **Spearman / Fisher CI** — `scipy.stats`, as cells 07/09/10/11/12/13/14.
- **Splitters** — `WalkForward` / `CombinatorialPurgedCV` index by integer bar over one contiguous
  series and cannot express the calendar-quarter-parity split frozen in `x101_SPLITS.md`; the quarter
  mask is built in-cell exactly as cells 08/09/13/14 built it. Unchanged from cell_13.

## Data and what each column IS

| file | column | what it IS | knowable |
|---|---|---|---|
| `data/btcusdt_metrics_5m.parquet` | `count_long_short_ratio` (**R**) | long/short ratio across **all accounts**, counted in **accounts**. Not a price | at its stamp — D2/cell_08 measured that the snapshot window **closes** at `create_time` |
| `data/binance_btcusdtperp_5m.parquet` | `close` | Binance USD-M **PERP** 5-min kline close = a **TRADE PRINT**. Not a bid, not an ask, not a mid, not indicative | at `close_time`; P(u) = close of the bar whose `close_time` is u − 1 ms — the convention of cells 08/09/10/11/13/14 |

**The metrics file's own `o,h,l,c,v,n,tbv` are NOT read** (cell_08 trap: its `c` = P(t+5m), a 5-minute
look-ahead). Prices come only from the perp kline file.

**Mid vs trade print — the standing hygiene exception, restated.** Returns should come from the mid.
There is **no BTC bid/ask on disk intersecting TRAIN** (cell_03 audited it; the only quote files are
wholly post-TRAIN and fetching post-TRAIN quotes is forbidden). So every return here is
**trade-print-to-trade-print**, with D3/cell_09's straddle as the standing caveat. **This does not
bear on D14**, which re-prices the uncertainty of a number, not its level.

TRAIN only, sliced at read to ≤ 2023-03-19 23:59:59 and asserted in-cell. **No label may reach past
the TRAIN bound** — enforced by the purge and asserted. **CONFIRM is not opened by this cell.**

## Definitions fixed here

- **x(t) = log R(t) − log R(t − 24h)** on the exact 5-min stamp grid, both endpoints present and
  positive, a missing endpoint **dropped, never bridged** — identical to cells 13 and 14.
- **Execution lag FIXED at ℓ = 2 bars** (D2's licensed lag, D12's operating point). **ℓ is not swept
  in this cell** — D13 settled it and cell_14 showed the profile is monotone with no cliff.
- **fwd(h)(t) = log P(t + 10min + h) − log P(t + 10min)**.
- **Horizon band D = {4, 8, 12, 24}h** — the claim's own band, exactly as cells 13/14. **h is NOT
  swept**: all four are reported and the criteria **count horizons**, so no horizon is selected. 1h
  and 2h are not computed (outside the claim).
- **L = 24h** (the lookback) and **h** (the horizon) together define the overlap length **L + h**,
  which is what every truncation below is anchored to. In 5-minute bars: 336 / 384 / 432 / **576**
  bars at h = 4 / 8 / 12 / 24h.
- **Slice: EXPLORE only** (`x101_SPLITS.md`: Q1 and Q3 of every year). **Embargo** t ≥ quarter start
  + 24h. **Purge** t + 10min + h ≤ min(quarter end, TRAIN_HI). A feature lookback may cross a quarter
  boundary; a label may not.
- **Populated** = ≥ 2,000 usable pairs at that h on the primary sampling — cells 13/14's threshold.
- **Self-consistency assert:** this cell rebuilds cell_13's ℓ=2 sample by the identical code path, so
  its pooled IC at each band horizon must reproduce **4h −0.0447, 8h −0.0784, 12h −0.0941,
  24h −0.1138** to within **0.0005**. A mismatch means one of the cells is wrong and is reported as a
  defect, not absorbed.

### The four statistics, fixed before running

1. **Naive baseline (the thing being challenged):** SE_naive = 1/√(n−3) on Fisher-z, and the naive
   t = ρ·√(n−2)/√(1−ρ²). **Printed only to be knocked down**, and labelled as such.
2. **T1 — effective n.** ρ_x(k) and ρ_f(k) are the rank autocorrelations of x and of fwd_h at lag k
   bars. n_eff = n / (1 + 2·Σ_{k=1}^{K} ρ_x(k)·ρ_f(k)), truncated at **K = L + h bars** and again at
   **K = 2(L+h) bars**. If the denominator is ≤ 0 the estimate is reported as **undefined**, never
   clipped to something usable. SE_eff = 1/√(n_eff − 3) on Fisher-z; t_eff from it.
3. **T2 — Newey-West.** OLS of z-scored rank(fwd_h) on z-scored rank(x) with an intercept, HAC
   covariance at **maxlags ∈ {L+h, 1.5(L+h), 2(L+h)} bars**. The slope equals the Spearman ρ up to
   the z-scoring, asserted in-cell to within 1e-6. Computed **per EXPLORE quarter first** and then
   pooled on the concatenated series.
   - **Two distortions declared in advance**, both expected to be negligible and both reported:
     (i) the pooled series splices 5 quarter boundaries, so at most ~5 × maxlags cross-products pair
     observations that are years apart, out of n × maxlags — reported as a share; (ii) the series has
     ≤ 0.2% missing stamps (cell_07), so "lag k bars" is occasionally more than k bars of clock time.
     Per-quarter t-stats are printed precisely so the pooled number is never the only reading.
4. **T3 — non-overlapping.** Step-h grid anchored 00:00 UTC, per quarter and pooled, with Fisher-z
   95% CIs. At this sampling consecutive labels do not overlap at all, so the Fisher CI is close to
   honest; its **only** remaining dependence is whatever autocorrelation the h-spaced series itself
   has, which is stated as a caveat, not corrected.
5. **T4 — block bootstrap**, using `BlockBootstrapGenerator`.
   - **Sample: the primary sample thinned to one stamp per hour** (on the hour). Stated reason, not a
     convenience: the generator's `sample()` carries a per-step Python loop, so bootstrapping 127,000
     rows × 1,000 paths is computationally out of reach inside this cell's budget; hourly thinning
     keeps ~10,600 rows, which is ample for a CI and **changes the point estimate only by
     re-sampling, not by re-specifying**. The thinned point estimate is printed beside the full-sample
     one so any divergence is visible.
   - **Resampled per EXPLORE quarter** (never across quarters, so the bootstrap cannot splice eras),
     each quarter resampled to its own length, then the pooled n-weighted IC recomputed per path.
   - **Block length grid, in hourly units: {L+h, 2(L+h)} plus whatever `BlockBootstrapGenerator.fit()`
     chooses** — the last is reported but never preferred.
   - **B = 1,000 paths, seed fixed at 101** (stated here so it cannot be chosen after the fact).
   - CI = the 2.5th and 97.5th percentiles of the pooled-IC distribution across paths.

### Parameters — the four required items

Two parameters are swept in this cell: the **HAC truncation** (T2) and the **bootstrap block length**
(T4).

1. **Full sweep.** Every truncation and every block length is reported at every band horizon, per
   quarter and pooled. Nothing hidden, no winner reported alone.
2. **PIT selection mechanism — NONE IS CONSTRUCTIBLE, and none is claimed.** Both are *inference
   nuisance parameters*: neither enters a signal, a position, a horizon or a return, so there is no
   "moment at which it is used" for a point-in-time rule to precede. This is the same situation
   cell_04 declared for its lookback grid L and cell_09 for its sampling grid, and it is handled the
   same way.
3. **Chosen-value series:** not applicable, for the reason in (2). No value is selected at any point
   in time.
4. **The result that counts:** the **worst case over each grid** — the *smallest* |t| over the three
   HAC truncations, and the *widest* bootstrap CI over the block-length grid. **The headline is the
   worst case, not the best cell.** The most favourable truncation and block length are printed and
   explicitly labelled CONTEXT, not a result.

## Decision rule (decay-first: per-quarter t-stats are printed BEFORE any pooled number)

Let **t_HAC^wc(h)** = the HAC t-stat at the truncation giving the smallest |t| among the three, and
**CI_boot^wc(h)** = the widest bootstrap CI among the block-length grid.

- **SUPPORTED** — the significance is not manufactured by overlap — if **all** of:
  - **(a) [THE HEADLINE]** **t_HAC^wc(h) ≤ −2.0** at **≥ 3 of the 4** band horizons;
  - **(b)** **CI_boot^wc(h) lies entirely below 0** at **≥ 3 of the 4** band horizons;
  - **(c)** **n_eff ≥ 30** at **≥ 3 of the 4** band horizons, at the **more conservative** (larger K)
    truncation — the effect must rest on a non-trivial number of independent observations, not on a
    handful;
  - **(d)** the decay-first gate passes on the **per-quarter HAC t series at h = 24h** (truncation
    L+h): it neither **alternates** (≥ 4 sign flips over the 5 transitions) nor **decays
    monotonically** (Spearman of quarter order vs t ≥ +0.80 **and** both of the two most recent
    populated quarters > −1.0).
- **REFUTED — the effect is inside noise** — if **either**:
  - **(e)** **t_HAC^wc(h) > −2.0** at **≥ 2 of the 4** band horizons;
  - **(f)** **CI_boot^wc(h) contains 0** at **≥ 2 of the 4** band horizons.
- **REFUTED by the decay-first gate**, regardless of (a)–(c), if (d) fails.
- **INCONCLUSIVE** otherwise — including any split where the parametric tests (T1/T2) and the
  non-parametric or overlap-free ones (T3/T4) disagree across the band.

**Why t = 2.0 and n_eff = 30.** The 2.0 threshold is the conventional two-sided 5% normal critical
value and is **not tuned**: it is the same bar Hou-Xue-Zhang's replication study (this run's prior
anchor A1) applies at |t| ≥ 1.96, rounded up to the nearest conventional value so the test is
marginally stricter than the anchor rather than looser. n_eff ≥ 30 is the point at which the normal
approximation behind every CI in this cell becomes tolerable; below it, none of T1–T4 should be
believed regardless of what they print. Neither number is chosen after seeing anything: both are
stated here.

**T3 carries no criterion of its own, deliberately.** At 24h the non-overlapping sample holds only
~439 pairs, so a Fisher CI there is wide by construction and a failure to clear zero would say more
about its power than about the effect. It is printed as corroboration and enters the INCONCLUSIVE
branch only if it contradicts T2/T4 in **sign**.

## Context (printed, explicitly NO verdict weight)

- The **naive** t-stat and CI beside the honest ones, so the size of the overlap correction is
  visible as a ratio.
- **n / n_eff** — the effective number of observations per nominal observation, and the implied
  "one independent observation per X hours", which is the intuitive statement of the overlap.
- The **per-quarter** HAC t-stats at every band horizon.
- The **thinned-vs-full** point estimate at each horizon (the T4 sanity check).
- The **splice share** and the **missing-stamp share** quantifying T2's two declared distortions.
- **2022Q3**, the quarter cells 13 and 14 both flagged as the exception, read through its own t-stat.

## What the verdict does to the ledger (pre-committed planning LRs, tier 1)

H2 currently stands at **P 0.42, odds 0.726**.

- **SUPPORTED → LR 1.0 → P stays 0.42.** This is a **method gate**, exactly as D2 (e8), D3 (e9) and
  D13 (e14) were. cell_13's LR of 3.0 was granted on the assumption that its IC meant something; a
  pass here confirms that assumption rather than adding to it, and crediting it again would
  double-count the same measurement. **Stated now so a pass cannot be inflated after the fact.**
- **REFUTED → LR 0.15 → odds 0.109 → P ≈ 0.098.** Severe and asymmetric on purpose, and slightly
  harsher than D13's 0.20: a noise verdict would retract D12 itself — not merely explain it — and
  with all three premises already refuted there would be nothing supporting H2 at all. It is not 0.0
  because a refutation at 4h alone, with 24h surviving, would narrow the claim rather than end it.
- **INCONCLUSIVE → LR 1.0**, with D12 carrying an explicit inference caveat into D7/D8/D9 and into
  anything the engine is later told about this predictor.

## Look count

**+1 EXPLORE cell, 0 new predictor-conditional looks at a new specification** — this cell re-prices
the uncertainty of cell_13's existing ℓ=2 measurement and introduces no new horizon, lag, lookback or
threshold. The two swept grids are inference nuisance parameters, reported in full, worst-case
aggregated, with no PIT rule claimed. **0 CONFIRM looks.**

## What I expect

**Leaning SUPPORTED at the long horizons and genuinely unsure at 4h.** The arithmetic before running:
with L+h ≈ 48h of overlap at h=24 and a 5-minute grid, I expect n_eff to collapse from ~127,000 to
something of order **10²** — roughly one independent observation per day or two, which over ~6
quarters of EXPLORE is a few hundred. Against ρ = −0.1138 that gives a Fisher t of order
−0.1138·√(n_eff) ≈ −2 to −3 if n_eff lands near 300–700, so **24h should clear the bar but not
comfortably**, and the honest t will be roughly **an order of magnitude smaller** than the absurd
naive ~−40. At 4h, ρ = −0.0447 with a similar n_eff would give |t| well under 2, so **I expect 4h to
fail**, which is why the criteria count horizons rather than pooling them. The non-overlapping 24h
sample (439 pairs, ρ −0.1118) gives a naive t of about −2.4 independently, which is a useful
consistency check on that reasoning.

The real risk to the claim is that n_eff comes back at order 10¹ — one independent observation per
week or worse — in which case nothing in this hunt is significant and D12's number is an artifact of
counting one slow-moving series against another.

**Rough odds, stated before running: SUPPORTED 45%, INCONCLUSIVE 30%, REFUTED 25%.**
