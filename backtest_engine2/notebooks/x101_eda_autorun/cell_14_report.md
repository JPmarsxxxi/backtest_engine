### Step 1b — sub-claim D13 (not a stamp artifact), cell 14

**What this step will do:**
- Write `cell_14_rule.md` — the pre-committed decision rule for **D13** — BEFORE writing or running any code, and write the cell-14 `ACCESS_LOG.md` rows before any data is touched.
- Write and run `cell_14.py`: recompute D12's Spearman IC with the **entry instant walked forward** at execution lags ℓ ∈ {0,1,2,3,6,12} five-minute bars × horizons h ∈ {4,8,12,24}h, **EXPLORE slice only**, 24h embargo, purge recomputed per (ℓ,h), quarter tables read before any pooled number.
- Read the **cliff statistic** PLAN.md names — retention₁(h) = IC(ℓ=1,h)/IC(ℓ=0,h) — and follow a pre-committed **PIT lag rule** restricted to the implementable lags {2,3,6,12}.
- Assert that at ℓ = 2 this cell reproduces cell_13's pooled IC, so the two cells cannot silently disagree.
- Apply the pre-committed rule, append the cell to the notebook, and update `PLAN.md`, `BELIEFS.md` and `ATTEMPTS.md`.

**Inputs it needs:** `PLAN.md`, `BELIEFS.md`, `x101_SPLITS.md`; `cell_13.py`/`cell_13_report.md` (the ℓ = 2 numbers to reproduce); `data/btcusdt_metrics_5m.parquet` (column `count_long_short_ratio` only); `data/binance_btcusdtperp_5m.parquet` (t, t_close, close); D2/cell_08's 2-bar execution lag; D3/cell_09's straddle caveat.

**What it will produce:** a per-quarter IC table at every (lag, horizon), a pooled lag × horizon sweep on both samplings, retention₁ at each band horizon, the PIT chosen-ℓ series and IC^PIT, the decay-first gate reading, the first-bar decomposition as context, a verdict on D13 against the pre-committed rule, and one plot.

---

## Verdict

**D13 — SUPPORTED.** All four SUPPORTED criteria hold; neither refutation branch fires. **D12's effect is not a stamp or print artifact.**

| criterion (pre-committed) | value | passes |
|---|---|---|
| (a) **IC^PIT(h) ≤ −0.02 at ≥ 3 of 4 band horizons** — the headline | 4 of 4: 4h **−0.0468** · 8h **−0.0789** · 12h **−0.0979** · 24h **−0.1155** | yes |
| (b) NO CLIFF — retention₁ ≥ 0.80 at ≥ 3 of 4 | 4 of 4: 0.972 / 0.986 / 0.990 / 0.992 | yes |
| (c) operating point IC(ℓ=2,h) ≤ −0.02 at ≥ 3 of 4 | 4 of 4: −0.0447 / −0.0784 / −0.0941 / −0.1138 | yes |
| (d) decay-first gate at (ℓ=2, h=24h) | signs `------`, 0 sign flips, trend −0.60 (strengthening) | yes |
| (e) REFUTE: retention₁ < 0.60 at ≥ 2 of 4 | 0 horizons | no |
| (f) REFUTE: effect only at unimplementable lags | 0 of 4 band horizons fail every implementable lag | no |

This went as I expected (rule file: SUPPORTED 70%, INCONCLUSIVE 20%, REFUTED 10%) — the first row of this hunt where the pre-stated odds were not overturned.

## The numbers

Sample: 128,511 EXPLORE stamps in the 6 expected quarters after the 24h embargo; 126,711–128,223 usable pairs per (ℓ,h) after the purge. Latest label instant anywhere **2023-03-19 23:55**, inside the TRAIN bound (asserted). CONFIRM not opened.

**Pooled sweep — the full lag × horizon grid, none selected** (primary sampling):

| ℓ (bars) | entry delay | 4h | 8h | 12h | 24h |
|---|---|---|---|---|---|
| 0 ⚠ | 0 min | −0.0470 | −0.0804 | −0.0958 | −0.1155 |
| 1 ⚠ | 5 min | −0.0457 | −0.0792 | −0.0948 | −0.1146 |
| **2** | **10 min** | **−0.0447** | **−0.0784** | **−0.0941** | **−0.1138** |
| 3 | 15 min | −0.0440 | −0.0778 | −0.0935 | −0.1130 |
| 6 | 30 min | −0.0423 | −0.0760 | −0.0921 | −0.1109 |
| 12 | 60 min | −0.0394 | −0.0731 | −0.0901 | −0.1070 |

⚠ = diagnostic only, not implementable (D2 licensed 2 bars). ℓ = 2 is D12's operating point.

**There is no cliff anywhere — the profile is smooth and monotone in ℓ at every horizon.** Stepping over the print adjacent to the stamp costs **0.0009–0.0013 of IC in absolute terms** (retention 97–99%). A full hour of entry delay costs 7.4% of the IC at 24h and 16.2% at 4h — geometry, since an hour is 4% of a 24h window and 25% of a 4h one.

**Self-consistency:** at ℓ = 2 this cell reproduces cell_13's pooled IC at all four band horizons to within **0.00004** (asserted in-cell). The two cells agree exactly.

**PIT lag rule, followed:** chosen-ℓ series **[2,2,2,2,2]** at *every* band horizon, **0 switches**. The non-overlapping census agrees at the operating point (24h −0.1118 on 439 pairs vs −0.1138 primary). *Context, not a result:* the most negative pooled cell anywhere is −0.1155 at ℓ = 0, h = 24h — the unimplementable lag.

**Quarter tables (read before pooling)** hold the same shape inside every era. At 24h all six quarters are negative at all six lags. 2022Q3 remains the odd quarter: positive at 4h across every lag (+0.0038 at ℓ=0 rising to +0.0080 at ℓ=12).

**First-bar decomposition (context, no verdict weight):** Spearman(x, the single 5-min return over [t, t+5m]) = **−0.0086**, and that bar is **0.38%** of the 24h return's variance. The print segment adjacent to the stamp cannot arithmetically account for −0.1138 at 24h. Note this is *weaker* than cell_08's −0.034 at the same offset, and there is no contradiction: cell_08 measured the **5-minute** change in R, this measures the **24-hour** change. The two are different predictors, and x carries almost none of its content in that segment.

## What this does and does not mean

**It closes the artifact route, and that is all.** Like D2 and D3 before it, this is a **method gate**: it removes a way D12's number could have been false, and says nothing new about the sign or size of the effect. The pre-committed LR was **1.0** precisely so that a pass here could not be inflated into fresh confirmation of cell_13 — that would be double-counting the same measurement. **H2 stays at P 0.42.**

**H2 still has no reason.** D6, D4 and D5 refuted all three premises. The effect is real, not a timing artifact, and remains **a predictor in search of a mechanism**. D7 (price), D8 (vol) and D9 (funding/OI) are still the rows that decide H2.

**It also answers part of what D3 left open.** D3 was INCONCLUSIVE on trade-print-versus-mid returns, and deferred to this cell. Bid-ask bounce acts at lag 1 and cell_09 found 5-min reversal at lag 2; if either drove D12's IC, walking the entry forward would have destroyed it. Neither did — the IC at ℓ=12 (a full hour past the stamp, far outside any bounce or 10-minute reversal window) is still −0.1070 at 24h. **What this cell cannot do is recover a mid that does not exist on disk**, so the print-return caveat stands for magnitudes even though the artifact story is now closed.

**The effect is not latency-sensitive.** Losing 7% of the IC for an hour of delay means this is not a speed race — relevant to any later signal construction, and recorded as an observation rather than acted on here.

**Honest characterisation of the PIT rule:** it is pinned to the **boundary** of the implementable set. Because IC is monotone in ℓ, argmin always lands on the smallest implementable lag, so "follow the PIT rule" is in practice "act as soon as D2 permits". That makes IC^PIT robust (0 switches) but means the rule is not discriminating between lags — the same boundary effect cell_13 recorded for its horizon rule.

## Ledger

Pre-committed: **SUPPORTED → LR 1.0** (method gate). H2 odds 0.726 unchanged → **P stays 0.42**. Recorded in `BELIEFS.md` as e14.

**Look count: +1 EXPLORE forward-return cell** (6 lags × 4 horizons × 2 samplings × 6 quarters, all reported; one PIT rule followed per band horizon). **0 CONFIRM looks.** Running total: 3 EXPLORE forward-return cells.

## What I fixed

One defect, mine, label-only. The plot's third-panel title read *"stepping over the print next to the stamp costs 97%-99% of the IC"* — the exact opposite of its own number, since retention₁ = 0.97–0.99 means it *retains* 97–99% and costs 1–3%. Panel 1's "flat across a full hour of delay" also overstated the 4h line, which retains 84% at ℓ=12. Both titles corrected, cell re-run, notebook cell source synced in place (no duplicate). **Every printed number and the verdict are identical across both executions** — logged as `ATTEMPTS` #25b with **zero** new looks. No earlier cell's verdict is affected.

**Next action:** **D14** — significance not manufactured by overlap (effective n; Newey-West at lag ≥ L+h; non-overlapping subsamples; block bootstrap), as `cell_15_rule.md` → cell 15. Running order unchanged.
