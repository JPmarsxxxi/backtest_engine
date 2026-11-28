### Step 1b — sub-claim D12 (the effect row), cell 13

**What this step will do:**
- Resume the interrupted D12 cell under the **pre-committed `cell_13_rule.md`, reused verbatim** — the previous invocation wrote it and was killed before reading any data, so nothing was seen and the commitment stands.
- Log the interruption as its own `ATTEMPTS.md` row with **zero looks**, and write the cell-13 `ACCESS_LOG.md` rows before any data is touched.
- Write and run `cell_13.py`: Spearman rank IC of x(t) = log R(t) − log R(t−24h) against the forward BTCUSDT-perp trade-print return at h ∈ {1,2,4,8,12,24}h, entry at t+10 min (D2's 2-bar execution lag), **EXPLORE slice only**, 24h embargo and per-horizon purge, quarter table read before any pooled number.
- Report the full sweep, the pre-committed PIT horizon rule, the chosen-h series, and **IC^PIT — the result of following the rule — as the headline**.
- Apply the pre-committed decision rule, append the cell to the notebook, and update `PLAN.md`, `BELIEFS.md` and `ATTEMPTS.md`.

**Inputs it needs:** `cell_13_rule.md` (the pre-commitment); `PLAN.md`, `BELIEFS.md`, `x101_SPLITS.md`; `data/btcusdt_metrics_5m.parquet` (column `count_long_short_ratio` only); `data/binance_btcusdtperp_5m.parquet` (t, t_close, close); D2's execution lag of 2 five-minute bars; D3's straddle caveat; cell_03's 8–10 bp round-trip taker fee.

**What it will produce:** a per-quarter × per-horizon IC table on both samplings, a pooled sweep, the PIT chosen-h series and IC^PIT, the decay-first gate reading, cost-sanity context, a verdict on D12 against the pre-committed rule, and one plot.

---

## The rule was reused unchanged

`cell_13_rule.md` was written in an earlier invocation of this assignment that was killed by a usage limit **before it read any data** — verified at the start of this invocation: no `cell_13.py`, no plot, and no `ACCESS_LOG.md` row for cell 13 (newest logged load was still cell 12's). Nothing was measured and nothing was seen, so the file is a valid pre-commitment. **Not one threshold, horizon, PIT rule or branch was rewritten, reworded or retuned.** Logged as `ATTEMPTS` #23 with zero looks.

## Verdict

**D12 — SUPPORTED.** All four SUPPORTED criteria hold; neither refutation branch fires; the decay-first gate passes.

| criterion (pre-committed) | value | passes |
|---|---|---|
| (a) **IC^PIT ≤ −0.02** — the headline | **−0.1104** | yes |
| (b) IC_h ≤ −0.02 at ≥ 3 of 4 horizons in D | 4 of 4 (4h, 8h, 12h, 24h) | yes |
| (c) f_neg ≥ 0.75 at every qualifying horizon | 4h 0.83 · 8h 1.00 · 12h 1.00 · 24h 1.00 | yes |
| (d) decay-first gate | 0 sign flips; trend −0.60 (strengthening, not decaying) | yes |
| (e) REFUTE: max\|IC_h\| over D < 0.02 | 0.1138 | no |
| (f) REFUTE: IC_h ≥ +0.02 at ≥ 2 horizons in D | 0 horizons | no |

**This was decisively against my pre-stated odds** (the rule file predicted SUPPORTED 20%, INCONCLUSIVE 30%, REFUTED 50%).

## The numbers

Sample: 128,511 EXPLORE stamps in the 6 expected quarters (2020Q3, 2021Q1, 2021Q3, 2022Q1, 2022Q3, 2023Q1), after the 24h embargo; 126,771–128,427 usable pairs per horizon after the purge. Latest label instant anywhere **2023-03-19 23:55**, inside the TRAIN bound (asserted). CONFIRM not opened.

**Quarter table, primary sampling — read before any pooled number:**

| quarter | 1h | 2h | 4h | 8h | 12h | 24h |
|---|---|---|---|---|---|---|
| 2020Q3 | −0.0320 | −0.0490 | −0.0713 | −0.1497 | −0.1139 | −0.0241 |
| 2021Q1 | −0.0221 | −0.0365 | −0.0406 | −0.0436 | −0.0379 | −0.0669 |
| 2021Q3 | −0.0048 | −0.0137 | −0.0439 | −0.0844 | −0.1181 | −0.1818 |
| 2022Q1 | −0.0448 | −0.0648 | −0.0903 | −0.1435 | −0.1664 | −0.1041 |
| **2022Q3** | **+0.0118** | **+0.0060** | **+0.0054** | −0.0069 | −0.0069 | −0.0295 |
| 2023Q1 | −0.0389 | −0.0538 | −0.0794 | −0.1388 | −0.1877 | −0.2048 |

**Pooled sweep (full, none selected):**

| h | IC primary | IC non-overlapping (n) | sign acc | f_neg | IC of trailing 24h return |
|---|---|---|---|---|---|
| 1h | −0.0156 | −0.0194 (10,709) | 0.4988 | 0.83 | −0.0229 |
| 2h | −0.0283 | −0.0328 (5,357) | 0.5021 | 0.83 | −0.0254 |
| 4h | −0.0447 | −0.0390 (2,676) | 0.5044 | 0.83 | −0.0357 |
| 8h | −0.0784 | −0.0815 (1,334) | 0.5179 | 1.00 | −0.0252 |
| 12h | −0.0941 | −0.0659 (886) | 0.5260 | 1.00 | −0.0232 |
| 24h | −0.1138 | −0.1118 (439) | 0.5346 | 1.00 | −0.0203 |

The non-overlapping census tracks the primary closely at the decisive horizons (24h: −0.1118 vs −0.1138). **No p-value or CI is claimed from the primary sampling** — inference is deferred to D14 by the rule file.

**PIT horizon rule, followed:** chosen-h series across quarters 2…6 = **[8, 24, 24, 24, 24]**, one switch. 2020Q3 makes no choice and is excluded, as pre-committed. **IC^PIT = −0.1104**, the n-weighted pooled Spearman with each quarter scored at its own h\*. (The rule's phrase "n-weighted pooled Spearman" is implemented as the n-weighted mean of the per-quarter ICs, since quarters are scored at different horizons and raw values are not poolable across them.) *Context, not a result:* best pooled horizon in the sweep h = 24h at −0.1138; most negative single quarter×horizon cell anywhere −0.2048.

**Cost sanity (context; D22 is the real row):** top-minus-bottom x-quintile mean forward move is −34.2 bp at 4h, −59.8 at 8h, −83.4 at 12h, **−128.1 bp at 24h**, against an 8–10 bp round-trip taker fee. The edge is the same order as the round trip and larger — it clears the "stop here" test. Note this is a *long-short quintile spread*, so a single leg is roughly half, and spread and funding are not yet in it.

## What this does and does not mean

**It does not restore the claim's reason.** D6, D4 and D5 each refuted one of H2's three premises on their own pre-committed rules. A supported D12 is therefore **a predictor in search of a mechanism**: it can be credited neither to Kang-Rouwenhorst-Tang nor to "the crowd" as a distinct population, and it needs a **new stated reason**. The impostor rows D7 (price), D8 (vol) and D9 (funding/OI) are now the rows that decide whether this is anything at all.

**The trailing-price impostor does not explain the sign — it points the other way.** cell_10 measured Spearman(x_24h, *trailing* 24h return) ≈ **−0.44**. This cell measures the trailing 24h return's own IC against the same forward returns at **−0.020 to −0.036**. A product-of-correlations approximation gives the price channel's contribution to x's forward IC as roughly (−0.44) × (−0.02) = **+0.009 — the opposite sign to the −0.11 observed.** So the price channel cannot be manufacturing this effect; if anything it is masking it. That is a genuine surprise and it raises, not lowers, what D7 has to explain. It is an approximation, not a residualisation — **D7 does the real test.**

**The weak quarter is 2022Q3**, positive at 1h/2h/4h and only −0.0295 at 24h. It is the single quarter that would break criterion (c) at a stricter threshold, and D19 should read it directly.

**The effect is monotone increasing in horizon across the whole grid** (1h −0.016 → 24h −0.114) with no peak inside the tested band. The natural horizon may lie **beyond 24h**, outside the claim's band and outside the inherited grid. Recorded as a future-hunt candidate born on EXPLORE; **not chased** in this run.

**Sign accuracy is barely above chance** (0.4988 at 1h rising to 0.5346 at 24h) while the quintile spread is large. The content is in the magnitude and the tails, not the hit rate — which is exactly what D15 (shape) and D16 (symmetry) exist to test, and the quintile table already hints the two tails are not symmetric (Q1 +82.7 bp vs Q5 −45.4 bp at 24h).

**Caveat carried from D3 (INCONCLUSIVE):** the forward return is a trade-print return, not a mid return — no BTC quote exists on disk inside TRAIN. D13's execution-lag sweep is the tighter test of whether any of this is a print artifact.

**Census note:** this cell counts **261,580** usable R stamps under the same exact-grid/positive/de-duplicated filter as cell_12, **reproducing cell_12's count exactly** and confirming the gap against cell_01's 267,339 non-null is the filter, not a data defect. The PLAN flag can be read as resolved for filtered counts.

## Ledger

Pre-committed in the rule file: **SUPPORTED → LR 3.0**. H2 odds 0.242 × 3.0 = 0.726 → **P 0.19 → 0.42**. Recorded in `BELIEFS.md` as e13 with the explicit note that a supported D12 is a predictor without a mechanism until D7/D8/D9 clear it.

**Look count: +1 EXPLORE forward-return cell** (6 horizons × 2 samplings × 6 quarters, all reported; one PIT rule followed). **0 CONFIRM looks.**

## Nothing was fixed or unblocked

The cell ran first time, no re-runs, no defects found, no earlier verdict changed.

**Next action:** D13 (`cell_13b_rule.md` → cell 14) — the execution-lag sweep at {0,1,3,6,12} five-minute bars, which asks whether this effect is a stamp/print artifact. Running order unchanged.
