# Session log — `arhmm-oil-spread-ou-optimal-exit`

**Spec:** `C:\Users\User\paper-alphas-auto\merged\a-1701-00875__a-2309-00875\spec.json`
**Notebook:** `notebooks/arhmm_oil_kl_volterra/arhmm_oil_kl_volterra.ipynb` (10 cells, all executed with outputs)
**Session:** 2026-08-17 → 2026-08-18
**Registry:** trial `id=11`, `family=arhmm_oil_kl_volterra`, `strategy_hash=bb267ed7f7e0845c`, `dataset_id=52bd91eeee05b00e`, `exploratory=0`

**Purpose:** an independent re-implementation of the merged spec, written **blind** to the pre-existing
`notebooks/arhmm_oil_faithful/faithful_strategy.py`, so the two could be cross-checked against each other.
The blind period ended only after this run's verdict was fixed.

---

## VERDICT: REJECT

| Metric | Value |
|---|---|
| Total return (OOS, 4.1 yr) | **+20.41%** |
| Annualized return / vol | +4.66% / 7.35% |
| **Sharpe** (ann_factor 234) | **0.655** — 95% CI **[−0.269, 1.579]**, includes zero |
| Sharpe (ann_factor 252, for comparability) | 0.679 |
| PSR vs 0 | 0.9175 (below the 0.95 convention) |
| **DSR at K=8** | **0.4723** |
| MinTRL | 1341 bars (5.7 yr) vs 956 available (4.1 yr) → **INSUFFICIENT** |
| Max drawdown / time underwater | 6.80% / 87.57% |
| Total costs | $530,976 = **72% of gross PnL** |
| **Gross mid-to-mid tripwire** | **+62.88 bp/trade, t = +7.77, n = 108 → PASSES** |

**One sentence:** there is a real, statistically strong gross edge (t = 7.8), but costs consume 72% of it,
and what remains is not distinguishable from luck once the trial count is honest.

---

## The headline finding

> **The a-1701-00875 half of this merge — the Kitapbayev–Leung Volterra optimal-stopping exit, the entire
> reason the two papers were joined — contributed essentially nothing.**

- Its **exit boundary fired 1 time in 108 exits** (0.9%). The other 107 were PredI band re-crosses.
- Its **entry boundary is provably a constant**. The entry payoff is `g = V − x` with driver
  `(∂ₜ+L−r)g = −H(x)`, which is time-independent, so at zero fee the entry region is exactly `{x ≤ x*}`.
  a-1701 §6 admits the interesting (fee > 0) case is unsolved. The claimed novelty "PredI gated by a
  Volterra entry boundary" therefore reduces to "PredI gated by `S ≤ x*`", which rejected **11 of 120** signals.
- In simulation at **daily monitoring**, the boundary **fails to beat a plain constant threshold** in both
  regimes: −5.37 (fast regime), −0.01 (slow regime).

**Why:** a-1701 assumes continuous monitoring. Measured, the three legs trade simultaneously only
**~5 hours a day** (491 overlapping hourly bars over 98 days; UTC hours 7, 14–18), so the spread has no
value ~19 h/day and the continuous hitting time `ζ*` is not well defined. Median holding period is
**1 bar**, while the OU boundary sits a median **2.8 PredI band-widths** away — unreachable by construction.

**So what was actually tested is a-2309-00875's PredI strategy alone.**

Finer data cannot fix this. Measured availability: Brent/WTI hourly ~2.4 yr, Shanghai `SC0` hourly capped
at **1023 bars ≈ 5 months**. And on the same 5-month window the implied half-life is **0.73 days on hourly
sampling vs 1.83 days on daily** — a 2.5× disagreement on identical data, which is the signature of a
sampling artifact rather than a stable physical parameter.

---

## Why REJECT

1. **DSR = 0.4723 at K = 8** — a coin flip against what luck alone produces across that many trials.
   It is already below 0.95 **even at K = 1** (0.9175). DSR crosses 0.50 at exactly K = 8.
2. **Sharpe 95% CI includes zero**: [−0.269, 1.579].
3. **MinTRL insufficient**: needs 5.7 years of track record, we have 4.1.
4. **CPCV**: Sharpe collapses from 0.655 single-path to a **median 0.128** across folds, with mean path
   max-drawdown **0.21 vs 0.068**. The headline sits at the *top* of the fold distribution, not the middle.
5. **Concentration**: top **5 of 956 days** produce ~**90%** of the total return sum. Skew +2.49,
   excess kurtosis +28.13.
6. **Fragility**: 2022 and 2024 out-of-sample returns swing ~5 percentage points on a **single 2020
   training-set observation** (the WTI negative print) — four to six years before the test window.

## What did work

- **Gross tripwire passes decisively** (+62.88 bp/trade, t = +7.77). The edge is not quote mechanics.
- **Johansen rank = 1 gate passes** on weekly train data: trace 33.56 > cv95 29.80.
- **PredI band calibration: 20.02% observed vs 20% nominal.** Strong independent evidence that the
  AR-HMM and the hand-written filter-based EM are correctly specified.
- **Volterra solver validated** on a grid fine enough to resolve each regime: EEP value matches Monte
  Carlo to 1.6% / 1.3%, and the computed boundary beats every constant threshold. The solver is correct;
  it is the daily frequency that makes it useless.
- **Costs are the killer**: gross +73.5% → net +20.4%.

---

## Estimated model (of record, post price-floor)

```
lambda   BZ=F +1.0000   CL=F -0.4978   SHANGHAI -0.5635   l0 +0.8925
         (spec illustration for scale: 1, -0.6982 SC, -0.3402 WTI, l0 +0.4322)

AR-HMM   EM 34 iters, converged, loglik -1412.74
         regime 0:  gamma -0.8383  alpha 0.36966  eta 2.1927  half-life 0.70 d  ergodic 0.163
         regime 1:  gamma +0.0154  alpha 0.84687  eta 0.8044  half-life 4.17 d  ergodic 0.837
         Pi = [[0.925, 0.075], [0.0146, 0.9854]]

OU map   regime 0:  mu 0.99516  theta -1.3299  sigma 3.3293   x* -1.3167
(Rem 2.1) regime 1:  mu 0.16621  theta +0.1003  sigma 0.8721   x* +0.0946

Trades   109 entries / 108 exits / 11 entry signals rejected by the b^E gate
         direction 70 long, 39 short   holding mean 1.61 bars, median 1, max 10
         time in market 18.50%   exits: predi_recross 107, ou_boundary 1
```

Calendar-year net returns: **2022 +4.34% · 2023 +3.66% · 2024 +3.06% · 2025 +1.77% · 2026 +6.14%**
(median calendar year +3.66%).

---

## Cost analysis — the load-bearing assumption

| Leg | share of position | rate | share of cost |
|---|---|---|---|
| BZ=F | 49.0% | 5.80 bps | 12.8% |
| CL=F | 22.9% | 20.24 bps | 20.8% |
| **SHANGHAI** | **27.6%** | **53.71 bps** | **66.4%** |

Round trip = **44.57 bp of capital**; 109 round trips over 3.8 yr ≈ **12.8% of capital per year**.

**Break-even Shanghai cost is 86.9 bps against the spec's assumed 53.71** — about 1.6× headroom on a
parameter inherited from the paper, not measured. Roll(1984) on our Shanghai series estimates 76–92 bps,
i.e. at or past break-even. (Caveat: Roll at daily frequency conflates spread with genuine mean reversion —
it gave Brent ~49 bps against a true 1–2 bps — so 92 is an upper bound, not a measurement.)

**The expensive leg cannot be dropped.** Johansen on the training sample:

| Universe | rank | trace vs cv95 |
|---|---|---|
| 3-leg (spec) | **1** | 33.56 > 29.80 |
| Brent–WTI (drop Shanghai) | **0** | 13.82 < 15.49 |
| Brent–Shanghai | 1 | 15.66 > 15.49 |
| WTI–Shanghai | **0** | 13.04 < 15.49 |

Brent and WTI are **not cointegrated on their own** — independently reproducing a claim in the paper's own
limitations ("perhaps unexpectedly, Brent-WTI"). Shanghai is the leg that *creates* the spread.
Corroborated by `notebooks/arhmm_oil_ou_exit/`, which ran the 2-leg reduction and got Sharpe −0.89, KILL.

---

## Decisions taken (all user-directed)

| # | Decision | Choice |
|---|---|---|
| 1 | Scope | Fresh independent run, blind to the existing faithful implementation |
| 2 | Data source | Reuse `arhmm_oil_faithful/{prices,volume}.parquet` to isolate logic from data differences |
| 3 | Calendar join | Inner join SHFE ∩ ICE ∩ NYMEX, no ffill (already baked into the parquet) |
| 4 | Negative WTI | Initially keep as-is; later **floored at $0.01** (see below) |
| 5 | TZ offset | Surface, decide at the engine cell |
| 6 | `var_lags` ambiguity | Treat both readings as registered trials; `k_ar_diff=1` is the one that trades |
| 7 | `RiskConfig` | **`max_position=None`**, `max_gross=1.0`, `max_net=1.0` |
| 8 | Horizon T | Per-trade clock, T = 1 yr = 252 bars max hold |
| 9 | Invalid OU regime | No OU gate in that regime, fall back to PredI only (never triggered) |
| 10 | Cell split | Stage 2 split into econometrics (Cell 2) and free boundaries (Cell 3) |
| 11 | Regime rule | Run both live and frozen; **live** executed, frozen still outstanding |
| 12 | Entry boundary | Solve eq. (3.47) properly |
| 13 | EM window | Expanding with **exponential forgetting**, ρ = 0.99863 (504-bar / 2 yr half-life) |
| 14 | Volume units | Convert contracts → barrels (×1000) |
| 15 | Cost basis | Spec's `c_*_bps` charged **per side** as `half_bps` |
| 16 | Short cost | Zero — futures use margin, not borrow; recorded as unmodelled |
| 17 | Gross run | Tripwire only, no separate zero-cost engine run |
| 18 | CPCV window | Full 1957-bar panel |
| 19 | CPCV geometry | 6 groups / 2 test groups → 15 splits, 5 paths |
| 20 | Price floor | **Floor at $0.01**; floored run is the one of record |
| 21 | Trial count K | Count every degree of freedom → **K = 8** |
| 22 | Causal graph | Draw it, log as a real (non-exploratory) trial |

---

## Bugs and issues found

### In this implementation (found and fixed during the session)
1. `fit()` hardcoded `prices.index < t_B` — correct for the single path, **wrong under CPCV** where each
   fold has its own train window. Fixed to use the `DataView`'s own extent.
2. **CPCV segment-boundary state desync.** `MultiPathEngine` runs a separate `Engine.run` per contiguous
   test segment, resetting positions and cash, but reuses the same strategy instance. Added a bar-index-jump
   guard that forces internal state flat, logged as `segment_reset`.
3. Volume left in contracts (see decision 14) — would have made `LiquidityCap` throttle nearly every trade.
4. Plot title in Cell 3 claimed the boundary "flattens within a few half-lives"; the computed
   `flat_after_d` values (224 d, 237 d of 252) contradict it. Corrected.

### In the engine / skill docs (reported, not fixed)
1. **The engine cannot mark-to-market a negative price.** Positions are marked with price ratios
   (`engine.py:294–298`); `−37.63 / 18.27 = −2.06` turns a long into a short. Unfloored, CPCV path equity
   reached **−$4.2M** and the next bar's "return" was +73,800%.
2. `skills/01-data.md §6` documents `outlier_report(threshold=...)`; the parameter is **`mad_threshold`**
   (`backtest/data/panel.py:166`).
3. `skills/07-multipath.md §6` says `metrics_per_path` returns a DataFrame and accepts `ann_factor`; it
   **takes no arguments and returns a list of `MetricsReport`** (`multi_path.py:35–43`).

---

## Scope deviations and limitations

- **BZ=F / CL=F** are yfinance front-month continuous. The spec sanctions this mapping but they are not
  Datastream `LLCC.01` / `NCLC.01` nearest-month rolls.
- **Shanghai** is akshare `SC0` (INE dominant-contract continuous, CNY) × `CNY=X`. Right exchange, right
  contract, right currency — **wrong roll convention** (dominant vs the spec's nearest-month `SICC.01`).
  The spec names no substitute ticker, so this proxy is undeclared by the spec.
- **Join rule** (inner join, no ffill) is inferred; the spec states none.
- **Δ = 1 is false on 23% of bars** — 448 of 1956 steps span 2–12 calendar days (Chinese New Year,
  Golden Week). The Remark 2.1 map is applied at Δ=1 regardless, per the spec's literal "daily Δ".
- **Price floor at $0.01** on 1 bar (`CL=F`, 2020-04-20). Required for valid mark-to-market. It caps that
  leg's loss at −100% where the true loss was **−306%**, so it **flatters** the strategy on that bar, and
  it removes the +26 spike from `S_t`, shifting the training fit.
- **ann_factor 234**, not the engine's 252 default: this panel is a three-exchange intersection running
  234.4 bars/year.
- **Timezone**: INE closes ~12 h before ICE/NYMEX settle, so a signal on `S_t` cannot be executed on the
  Shanghai leg until `t+1`. Surfaced, not corrected.
- **Unmodelled costs**: futures margin interest (no engine support), roll cost of the continuous series.
- **Stages skipped**: Stage 5 risk overlay (RiskConfig deliberately permissive so the hedge ratio survives);
  Stage 8 Monte Carlo (DSR already rejects).

---

## Trial ledger (K = 8)

| Fork | Options | n | Status |
|---|---|---|---|
| `var_lags` reading | k_ar_diff=1 (rank 1) / =2 (rank 0, no trades) | 2 | both evaluated |
| price floor | unfloored / floored at 0.01 | 2 | both run end-to-end |
| regime rule | live / frozen-at-entry | 2 | live run, frozen planned |
| forgetting half-life | 1 yr / 2 yr / 4 yr | 3 | 2 yr chosen of 3 |
| entry gate scope | full Volterra / exit-only | 2 | full chosen of 2 |
| cost basis | per-side / round-trip | 2 | per-side chosen of 2 |
| CPCV geometry | 6/2 / 8/2 / 5/2 | 3 | 6/2 chosen of 3 |
| `ann_factor` | 234 / 252 | 2 | both reported |

Additive **K = 8** · executed end-to-end **K = 2** · full combinatorial space **K = 576**

DSR: K=1 → 0.9175 · K=2 → 0.8076 · K=3 → 0.7041 · K=5 → 0.5780 · **K=8 → 0.4723** ·
K=16 → 0.3406 · K=32 → 0.2388 · K=64 → 0.1637 · K=128 → 0.1101 · K=576 → 0.0441

`effective_k` on the 5 CPCV paths = **1** (path-independence diagnostic, not a trial count).

---

## Comparison vs `notebooks/arhmm_oil_faithful/` (the prior implementation)

|  | this run | prior run |
|---|---|---|
| Sharpe | 0.655 (234) / 0.679 (252) | **1.221** (252) |
| DSR | 0.472 at K=8 | 0.994 **at K=1** |
| Total return | +20.4% | +26.5% |
| Total costs | $530,976 | $430,380 |
| Turnover | 214.9x | 144.1x |
| Verdict | REJECT | HOLD_FOR_CORR |

### Engine-configuration issues in the prior run (both inflate its result)
1. **`RiskConfig` never set** → inherits `DEFAULT_RISK_CONFIG` with `max_position=0.20`. Its weights
   normalize to gross 1.0, putting Brent near 0.5, **clipped to 0.20 on essentially every bar**. The
   portfolio actually traded is not the cointegration spread.
2. **Volume never converted to barrels** → `LiquidityCap` sees Brent ADV as $2.5M instead of $2.48B.
   At `cap_pct=0.10` that is a **$250k cap against a ~$500k trade** — roughly half of every order silently
   unfilled. An accidental cost subsidy; consistent with its lower costs and turnover.

### Spec-fidelity differences
3. **Johansen on daily data**, not weekly (`spec.filters[0]` says weekly).
4. **The rank-1 gate is never tested** — `j.evec[:,0]` is taken unconditionally, with
   `k_ar_diff=var_lags=2`, the reading under which this run measured **rank 0 (no cointegration)**.
   Resulting λ = `(1, −0.4215 SC, −0.6163 WTI)` vs this run's `(1, −0.5635 SC, −0.4978 WTI)`.
5. **Regime-independent volatility** — `MarkovAutoregression(..., switching_ar=True)` without
   `switching_variance=True`, so both regimes report `eta = 1.005890443953467`, identical to 16 digits.
   The spec's `η(X_t)` is regime-dependent.
6. **No `m=10` online re-estimation** (their own comment: "IS AR-HMM params frozen; m=10 EM re-fit not
   online here"). Only the regime filter updates.
7. **Short-side boundary is a plain sign flip.** The short problem is the long problem for `Y = −X`, which
   is OU with mean **−θ**; negating `b` without flipping `θ` is wrong unless `θ = 0`. Acknowledged in their
   own `cell6_verdict.json` as a known gap.
8. `alpha` clipped to force a valid OU always, rather than falling back when no OU exists.
9. Extra `max_hold` parameter not in the spec.
10. **The prior notebook was never executed** — all 6 cells have `execution_count: None`, zero outputs,
    and an empty `plots/`. Its numbers come from `run_full.py` run as a script.

### The most telling detail
Their reported regimes:
```
regime 0:  gamma  -0.5198   alpha 0.3709   eta 1.00589
regime 1:  gamma +30.2257   alpha 0.9990   eta 1.00589
```
`alpha = 0.999` is **literally their clip bound** (`np.clip(a, 1e-4, 0.999)`) — the raw estimate hit a unit
root. The Remark 2.1 map then gives that regime `θ = γ/(1−α) = **$30,226/bbl**` as the OU mean, with a
693-day half-life. Any Volterra boundary from that sits at infinity; `n_boundary_solves: 1` confirms it
never varied.

**Both runs independently conclude the OU exit is inert — by different routes.** This one because the
boundary is 2.8 band-widths away and PredI always fires first; theirs because a clipped unit root put the
boundary at an absurd level.

### Honest limits of this comparison
The two engine-config points are verifiable against engine source and I am confident about them. Which
single difference accounts for 1.221 vs 0.655 has **not** been isolated — the untested hypothesis is that
`max_position` clipping plus the liquidity subsidy dominate, since together they change both the traded
portfolio and the cost base. Also note their DSR 0.994 is at K=1, the most generous possible count; this
run at K=1 gives 0.918. Much of the verdict gap is trial accounting, not Sharpe.

---

## Artifacts

```
arhmm_oil_kl_volterra.ipynb     10 cells, all executed with outputs
kl_spread_arhmm.py              JohansenSpread, ARHMM (filter EM + exponential forgetting), ar_to_ou
kl_volterra.py                  Kitapbayev-Leung free boundaries + MC validators
kl_strategy.py                  KLVolterraOilStrategy (engine-facing)
_cell01..10.py                  cell sources (notebook is assembled from these)
cell1_meta … cell10_verdict.json  per-stage metadata and the final verdict
plots/                          11 PNGs — one per cell plus causal_graph.png
cell6_{equity,returns,weights}.parquet, cell8_path_equity.parquet
```

## Outstanding

1. **Frozen-regime arm not run** (decision 11). Planned as a comparison against the live-regime rule.
2. **Isolation experiment not run** — take the prior `faithful_strategy.py` unchanged, fix only
   `max_position` and the volume units, and measure how much of its Sharpe 1.221 survives.
3. **Cell 10's stored output carries two stale figures** ("0 exits fired", "14 of 131 signals") from the
   pre-floor run. `_cell10.py` and `cell10_verdict.json` are corrected to 1-of-108 and 11-of-120; the
   notebook's rendered cell-10 output needs one re-run to match.
4. The `k_ar_diff=2` arm resolves trivially (rank 0 → no trades) and was never run as a separate engine
   pass; it is counted in K but has no equity curve.
