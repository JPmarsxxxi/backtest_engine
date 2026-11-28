### Step 1 — Claim-making restarted under the Bayesian rules

**What this step will do:**
- Re-read the runner definition (Bayesian claim rules, off-limits list, holdout rule), `PLAN.md`, and the prior reports and logs.
- Declare the internal EXPLORE/CONFIRM split inside TRAIN in `x101_SPLITS.md`, set from coverage counts only.
- Gather evidence from the batch tracker (`alpha_log_provided.md`), `SPLITS.md`, the flow lens, the cookbook, and the web.
- Build `BELIEFS.md`: every candidate claim in Step-1 form, an anchored prior with the arithmetic, tier-weighted evidence, and a posterior.
- Choose the first claim to test and say why.
- Log to `ATTEMPTS.md` and update `PLAN.md`. Run no test and open no data.

**Inputs it needs:** `PLAN.md`, `ATTEMPTS.md`, `ACCESS_LOG.md`, `DATA_ADDED.md`, `cell_07_report.md`; `x099_prob_ev_btc/SPLITS.md`; `alpha_log_provided.md`; `skills/14c-eda.md`; `finding-alphas/lenses/flow.md`; `finding-alphas/part-3g-etfs-futures.md`; web search.

**What it will produce:** `x101_SPLITS.md`, `BELIEFS.md` (six scored claims and a stated choice), ATTEMPTS rows #14 and #15, and an updated `PLAN.md`.

---

## 1. Split: `x101_SPLITS.md`

Calendar-quarter parity: **Q1 and Q3 are EXPLORE, Q2 and Q4 are CONFIRM.** Each quarter loses its first 24h to an embargo, and each label is purged by its own horizon at every quarter end.

- **Set from coverage counts only.** Those counts are cell_07's G hours per quarter, cell_05's monthly top-trader coverage, and the perp/retail/spot completeness figures. No forward return had been conditioned on any predictor in this run.
- **Parity rule:** CONFIRM carries the verdict, so it gets the larger share of the scarcest series.

| series | EXPLORE | CONFIRM |
|---|---|---|
| G (both legs) | 6,976 h | 7,644 h |
| retail / perp | 11,328 h | 10,992 h |
| spot | 1,033 d | 1,007 d |

Spot EXPLORE + CONFIRM = 2,040 days, which is TRAIN exactly.

**What the split does not cure:**
- **CONFIRM is not fresh relative to earlier studies of this data.** The x099 study, and tracker items #045 and #046, fitted on all of TRAIN.
- **G's 2022 hours land almost entirely in CONFIRM.**
- **Quarter of year is confounded with the slice.**

## 2. Ledger: `BELIEFS.md`

**Prior anchor, the same for every claim:**
1. Hou, Xue & Zhang (2020) find that about 35% of published anomalies replicate (tier 2). Trusted at 50% and blended with an uninformative 0.50, this gives **0.425**.
2. The tracker's base rate for crypto directional claims is 2/5 (#011, #043, #044 failed; #045, #046 held). At 30% trust: 0.7 × 0.425 + 0.3 × 0.40 = **0.42**.

**Evidence weighting:** tier 3 (tracker and lens items) enters as raw LR^0.3; tier 4 is capped at [0.8, 1.3]; tier 5 at [0.95, 1.05].

| claim | P |
|---|---|
| **H1** — the retail-versus-top-trader gap G predicts the return in the top traders' direction (the previous claim) | **0.49** |
| **H2** — a rise in the retail all-account L/S ratio predicts a negative 4–24h return. Mechanism: retail changes are liquidity demand, and the liquidity suppliers are paid by a partial reversal (KRT 2020) | **0.49** |
| H3 — follow the top traders' position ratio | 0.33 |
| H4 — taker-flow continuation at 4–12h (flow, partly outside the frozen axis) | 0.32 |
| H5 — open interest in coins built against price, then a squeeze | 0.36 |
| H6 — BTC time-series momentum over 1–4 weeks | 0.55 (outside the Step-0 corner; recorded, not eligible) |

Lens `Forbidden` rules were entered as tier-3 evidence (applied LR 0.812), not obeyed as a veto. Funding claims are excluded by the Step-0 corner.

## 3. Chosen first test: **H2, on EXPLORE**

The choice is not the highest P: H1 and H2 are tied, and H6 is out of the corner.

1. **It nests in H1.** R is a leg of G, and H1's attribution row C12 needs R's forward IC anyway.

   | H2 on EXPLORE | H2 moves to | H1 moves to |
   |---|---|---|
   | supported | ≈0.74 | ≈0.56 |
   | refuted | ≈0.24 | ≈0.41 |

   Testing H1 first would barely move H2.
2. **It has the most power.** R covers about 11,300 EXPLORE hours, including 2022, with no C19 blackout bias. G covers 6,976 hours on a state-biased sample.
3. **It checks a tracker-derived belief.** H2's strongest evidence is an earlier study's selected feature. The CONFIRM caveat above applies to it, and the Step-1b rule file must say so.

**Main rival for Step 1b:** R rises *because* price fell, so H2 may be a price-reversal effect wearing a positioning label. This must be an explicit impostor sub-claim.

## Disclosures

- **`SPLITS.md` (read as directed) partly reveals the withheld study.** Its VAL-crossing section names the frozen spec (`retail_ls z7`, stamp +1, 12h) and its TRAIN shrunk edges (8.77 / 11.53 bp). I recorded this as H2-e1 at tier 3 and did not seek it out.
- **The tracker's #041, #045 and #046 blocks contain results from after 2023-03-19.** I read past them. None is used as evidence of post-TRAIN behaviour; every source that overlaps the holdout is flagged ⚑ in `BELIEFS.md`.
- **Web sources that overlap the holdout are flagged ⚑.** They are the quarter-hour paper (2021-01 → 2024-10) and the practitioner posts.
- **Two fetches failed:** one returned 403, and one returned an unusable summary. Neither is used.
- **No off-limits path was opened or listed.**

## What passed or failed against expectation

- **Split:** declared, balanced, and set from counts only, as intended.
- **Ledger:** the tie between H1 and H2 was not expected. The previous claim scored no higher than its own retail leg once its evidence was weighed.
- **Fixed this invocation:** my two new ATTEMPTS rows landed above row #13 and were moved to the end of the table. Only the order changed.
- **Decision I made alone:** H2 before H1. I would have asked: "Test the retail leg first, knowing its CONFIRM slice is contaminated by x099's fit, or the gap first, on half the power?"

## Files
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\x101_SPLITS.md`
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\BELIEFS.md`
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\ATTEMPTS.md` (rows #14 and #15; zero looks)
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\PLAN.md` (RESTART section; H1 paused; next is Step 1b for H2)
- `C:\Users\User\backtest_engine\backtest_engine2\notebooks\x101_eda_autorun\step_1_report.md`

**HALT.** No test was run and no data was opened. Step 1b for H2 has not started.
