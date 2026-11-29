# Step 1 — Belief Ledger & Claim Selection

### Announcement
Build Bayesian belief ledger with candidate claims. Declare explore/confirm split from coverage counts before measuring returns. Choose first claim to test in Step 1b. Inputs: alpha_log_provided.md (tracker), step_0_report.md (corner selection), data coverage check. Output: SPLITS.md, BELIEFS.md, PLAN.md.

---

## Explore/Confirm Split (declared)

**Data coverage:** `ethusdt_metrics_5m.parquet` spans 2021-12-01 to 2023-03-19 (136,505 rows, 130,756 usable for Claim 2) within TRAIN.

| Slice | Date range | File rows | Usable rows (Claim 2) | Usable % |
|---|---|---|---|---|
| EXPLORE | 2021-12-01 to 2022-09-10 | 81,497 | 75,748 | 92.95% |
| CONFIRM | 2022-09-10 to 2023-03-19 | 55,008 | 55,008 | 100.0% |

**Declared in `x102_SPLITS.md` from usable-row coverage counts (not file rows), before forward returns touched. eda_guard enforced.**

---

## Candidate Claims (BELIEFS.md)

Four claims logged with priors (anchored with arithmetic), "because" economic clauses, and evidence sources:

| Claim | Prior | Anchor trust | Data coverage | Why later |
|---|---|---|---|---|
| **1. Top-trader position → direction** | 55% | 30% | 32.51% non-null TRAIN | Sparse; tested after Claim 2 |
| **2. Retail position → direction** | 52% | 25% | 95.79% non-null TRAIN | **CHOSEN: best coverage** |
| **3. Funding rate extreme → direction** | 54% | 35% | NOT BANKED | Requires sourcing; Claim 2 first |
| **4. Position + OI change → direction** | 53% | 20% | 95.79% coverage (OI) | Interaction; test main effect first |

**Tier-1 measurement:** Claim 2 (retail positioning) tested in Step 1b cells.

**Claim selection rationale:** Highest **anchor trust** alone (Claim 3: 35%) is tempered by data sourcing burden and cross-asset uncertainty. **Best expected belief-move** is Claim 2: 95.79% coverage vs competitors (sparse, banked, interaction); weak 25% anchor trust means a pass moves 52% → 65%+, while a fail clarifies positioning-in-general. Claim 1 (sparse) is tested second if Claim 2 survives.

---

## Claim 2 Selected: Retail Positioning → Direction

**Selection moved beliefs from prior 52% (weak, 25% anchor trust) toward testable posterior:**

Claim 2's 95.79% coverage delivers information; sparse Claim 1 (32.51%) would test on diluted signal. Claim 3's 35% anchor trust is strongest, but requires sourcing. Claim 2 rejects or confirms positioning-in-general with minimal data overhead, clearing the path for Claim 1 (smart-money variant) and Claim 3 (consensus mechanism) downstream.

---

## Sub-claim Decomposition (14c floor + specifics)

8 sub-claims per 14c framework, bundled into 6 cells:

| Sub # | Test (14c row) | Gate |
|---|---|---|
| 2.1 | Existence: signal IC on 1h return | IC > 0.02 or t > 1.5 |
| 2.2 | Assumption: position not lagged price (Granger test) | p > 0.05 (no lag) |
| 2.3 | Impostor: not funding-rate or OI proxy (partial corr) | Partial corr > 0.5 net of both |
| 2.4 | Mechanism side-bets: position persists within 1h | Lag-corr > 0.6 at entry (dropped if pos unchanged means signal invalid) |
| 2.5 | Attribution/Economics: cost sanity | Cost < 50% of edge |
| 2.6 | Stability: no alternating era decay (decay-first) | No A02/C4 noise flips |
| 2.7 | Shape/Mechanism: liquidity adequate | OI + vol on extreme bars (qualitative) |
| 2.8 | Replication: compare with Claim 1 | Claim 1 tested post-Claim 2 pass |

**Dropped sub-claims:** None. All 10-question floor is addressed; sub-claim 2.4 tests side-bets explicitly (what else must be true if retail sentiment is the real reason).

---

## PLAN.md

6-cell roadmap in `PLAN.md`: cell_01 (existence IC) → cell_02 (Granger + partial) → cell_03 (side-bets: lag-persist) → cell_04 (cost) → cell_05 (decay-first) → cell_06 (verdict).

**Halt gates:** Claim 2 dies on alternating era decay (Step 0 corner criterion). Cost failure narrows but continues to verdict. Pass through cell_05 → open confirm slice, test Claim 1 if Claim 2 survives.

---

## Caveats & Limits

**Claim 1 data is sparse:** Top-trader position only 32.51% non-null in TRAIN (44,371 rows). After Claim 2 testing, Claim 1 will be re-tested if time permits, but sparse data limits belief-move and era-split power.

**Data coverage narrow for time:** Metrics only from 2021-12-01 within TRAIN window 2017-08-18 to 2023-03-19. Decay-first test on 75,748 rows may be underpowered; alternating noise may not resolve on 16-month sample.

**No funding data yet:** Claim 3 (funding) and sub-claim 2.3 (impostor test) may need funding sourced; decision deferred to Step 1c if needed.

**Tracker verdicts discounted:** All priors anchored on tracker findings at ~30% trust or lower per claim. Claim 2's 52% prior with 25% anchor trust means posterior broad; clear pass needed to move above 60%.

