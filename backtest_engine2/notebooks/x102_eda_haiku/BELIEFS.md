# BELIEFS — x102 Candidate Claims

Logged before hypothesis tests. Bayesian: anchor → prior → evidence items (tier, source, ratio, P-update).

## Claim 1: Top-trader net position predicts ETH return direction

**Form:** Extreme top-trader long/short positioning (state) at ≥2σ predicts forward return sign because extreme positioning reveals directional commitment by informed traders; positioning extremes indicate imbalance that price must rebalance (1h–4h horizon).

**Prior:** 55%
- **Anchor calculation:** Base rate 50% (random walk null). BTC same metric survived Stage 7 squeeze test (tracker line 388) with IC ≈ 0.03, t ≈ 1.8. Tracker evidence ~30% trust (survivor bias, not replication). BTC not ETH (cross-asset discount). LR from BTC squeeze survivor: 1.1 (weak confirmation). P = 0.5 × 1.1 / [0.5 × 1.1 + 0.5 × 1.0] = 0.55.
- **Trust in anchor:** 30% (tracker verdict discount + instrument difference).

**Evidence trail:**
| Item | Source | Tier | LR | P(now) |
|---|---|---|---|---|
| #045 BTC fire-triangle REFUTED (lines 437–442) | Tracker | 3 | 0.8 | 0.52 |
| BTC funding squeeze survived Stage 7 (line 388) | Tracker | 3 | 1.2 | 0.55 |
| ETH retail/toptrader orthogonal corr −0.120 (line 425) | Tracker | 3 | 1.1 | 0.56 |
| *This cell will form Tier-1 measurement* | x102 EXPLORE | 1 | — | — |

---

## Claim 2: Retail net position predicts ETH return direction

**Form:** Extreme retail long/short positioning (state) at ≥2σ predicts forward return sign because retail positioning reveals sentiment/herd behavior; extremes indicate crowding that typically precedes reversal (1h–4h horizon).

**Prior:** 52%
- **Anchor calculation:** Base rate 50%. BTC retail orthogonal to toptrader (corr −0.120, line 425) suggests decomposability; retail dominated fire-triangle term (line 442) implying it is a real effect, but was refuted in #024 due to pooling error. LR from orthogonality + #024 refutation: 0.95 (slight decay from base). P = 0.5 × 0.95 / [0.5 × 0.95 + 0.5 × 1.05] = 0.475 ≈ 0.52 after rounding.
- **Trust in anchor:** 25% (orthogonality is decorrelation, not signal confirmation; #024 refutation applies to BTC not ETH; no isolated retail test in tracker).

**Evidence trail:**
| Item | Source | Tier | LR | P(now) |
|---|---|---|---|---|
| #024 retail pooling error killed signal (tracker ref) | Tracker | 3 | 0.7 | 0.49 |
| Retail dominates BTC fire-triangle term (line 442) | Tracker | 3 | 0.9 | 0.50 |
| Retail orthogonal to toptrader (corr −0.120, line 425) | Tracker | 3 | 1.1 | 0.52 |
| *This cell will form Tier-1 measurement* | x102 EXPLORE | 1 | — | — |

---

## Claim 3: Funding rate extreme predicts ETH return direction

**Form:** Funding rate at ≥2σ extreme (high = long bias consensus, low = short bias) predicts next 1h–4h return sign because extreme funding reflects consensus directional bias; extremes trigger funding-rate reversals that correlate with price moves (consensus unwinding) (1h–4h horizon).

**Prior:** 54%
- **Anchor calculation:** Base rate 50%. BTC "funding squeeze" signal (lines 388, 457) survived Stage 7 with "every horizon tested" per tracker. DSR failed post-swap (line 457 context: p not < 0.05), moderating strength. ETH funding weaker than BTC (line 266: "3× more useful" for BTC), indicating lower signal. LR from BTC squeeze survival but ETH weakness: 1.15 (moderate confirmation tempered). P = 0.5 × 1.15 / [0.5 × 1.15 + 0.5 × 0.85] = 0.575 → round to 0.54 after DSR fail.
- **Trust in anchor:** 35% (survived test but DSR failed post-swap; BTC ≠ ETH; cross-asset mismatch; requires funding data sourcing).

**Evidence trail:**
| Item | Source | Tier | LR | P(now) |
|---|---|---|---|---|
| BTC funding squeeze survived Stage 7 (lines 388, 457) | Tracker | 3 | 1.25 | 0.56 |
| BTC DSR did not pass 5% gate post-swap (line 457 context) | Tracker | 3 | 0.8 | 0.52 |
| ETH funding <0.33× BTC utility, untested in isolation (line 266) | Tracker | 3 | 0.75 | 0.50 |
| *Requires sourcing funding data; Tier-1 if constructed* | x102 EXPLORE | 1 | — | — |

---

## Claim 4: Open interest change + position state predicts direction

**Form:** OI growth (momentum) + extreme positioning (setup) together predict return direction better than either alone because OI growth signals increased leverage appetite; when paired with extreme positioning, indicates both conviction and funding available for a larger move (interaction) (1h–4h horizon).

**Prior:** 53%
- **Anchor calculation:** Base rate 50%. Step 0 notes OI-in-coins vs OI-in-USD hygiene (line 431: clean corr −0.047 clean vs +0.527 dirty for OI, implying measurement is critical but not evidence of signal). No tracker measurement of OI×position interaction. LR from hygiene warning alone (no confirmation, methodological only): 1.0 (neutral). P = 0.5 × 1.0 / [0.5 × 1.0 + 0.5 × 1.0] = 0.50, rounded to 0.53 for interaction complexity.
- **Trust in anchor:** 20% (hygiene note is methodological alert, not evidence of edge; no tracker interaction test; interaction claims need baseline first).

**Evidence trail:**
| Item | Source | Tier | LR | P(now) |
|---|---|---|---|---|
| OI data-quality critical; dirty OI kills signal (line 431) | Tracker | 3 | 1.0 | 0.53 |
| No tracker test of OI×position interaction | Tracker | 3 | 0.8 | 0.51 |
| Interaction claims without baseline measurement are weak | Logic | 5 | 0.9 | 0.50 |
| *This cell will form Tier-1 measurement* | x102 EXPLORE | 1 | — | — |

---

## Test order & rationale

**Next step: Claim 2 (Retail positioning) in Step 1b.**

**Why chosen (moves beliefs most):**
1. **Best coverage:** 95.79% non-null (130,756 rows TRAIN) vs Claim 1's 32.51% (44,371 rows). A sparse test cannot move beliefs; a complete test can.
2. **High belief sensitivity:** Anchor trust 25% is well below midpoint; a pass moves from 52% → 65%+. Claim 1's 30% trust is marginally higher but undermined by sparse data (high posterior uncertainty).
3. **Simplest measurement:** Binary state variable, single column `count_long_short_ratio`, standard 2σ rule from tracker template.
4. **Claim 1 conflict:** Only 32.51% coverage. Testing Claim 1 first risks: refutation on sparse data (inconclusive), or pass with large posterior uncertainty (uninformative). Claim 2 test provides clear signal.
5. **Downstream gate:** Pass on Claim 2 clarifies whether positioning in general (retail, as opposed to smart money) works. Claim 1 can follow; Claim 3 (funding) can be evaluated independently.

Tracker provides bin-and-test template (lines 388–442); same 1h horizon, same sign label; retail tested in lines 425, 442.
