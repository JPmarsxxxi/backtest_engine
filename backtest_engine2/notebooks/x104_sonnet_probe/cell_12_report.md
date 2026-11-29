# Cell 12 report — D5: "R's movers are not the top traders"

Full pre-committed rule: `cell_12_rule.md` (written and locked before any code existed; unedited
since).

## Pre-committed rule, restated

- **Test:** OLS R² of Δlog `count_long_short_ratio` (R) regressed on Δlog
  `count_toptrader_long_short_ratio` (the account-count-weighted top-trader ratio — the natural
  same-units comparator to R, distinct from the position-weighted `sum_toptrader_long_short_ratio`
  used in the earlier cell).
- **Floor row:** assumption. **Slice:** descriptive, predictor-vs-predictor, all of TRAIN, no
  forward return, no explore/confirm split.
- **Decision window:** k = 60 min (1h), fixed in advance. Other k are a census only.
- Δlog built on non-overlapping k-minute bins (last-obs-per-bin), one log-difference per step —
  not a rolling/overlapping window.
- **Thresholds (pooled TRAIN, k=1h only):** supported if R² ≤ 0.05; refuted if R² ≥ 0.20;
  inconclusive in between.
- **My stated expectation before looking:** R² likely low (~0.02–0.08), ~60% supported / 30%
  inconclusive / 10% refuted, reasoning from the earlier Spearman −0.222 finding on the
  position-weighted comparator implying only a modest relationship.

## Data

`data/btcusdt_metrics_5m.parquet`, BTCUSDT perpetual, Binance USD-M futures, loaded through
`eda_guard.load`. Declared/derived: file spans 2020-09-01 → 2026-08-23; sliced to TRAIN gives
2020-09-01 → 2023-03-19 (267,339 rows at 5m — `count_toptrader_long_short_ratio` does not exist
before Sept 2020, so TRAIN-usable history for this cell is ~2.5 years, not the full 2017-08-18
start). Non-null in TRAIN: `count_long_short_ratio` 97.85%, `count_toptrader_long_short_ratio`
65.53%.

## Quarter table, k = 1h (read before pooling, per protocol)

| quarter | n | R² | slope | pearson r |
|---|---|---|---|---|
| 2020Q3 | 719 | 0.8173 | 0.8275 | 0.9041 |
| 2020Q4 | 2208 | 0.7637 | 0.9254 | 0.8739 |
| 2021Q1 | 2153 | 0.6494 | 0.8766 | 0.8058 |
| 2021Q2 | 2173 | 0.6403 | 0.9889 | 0.8002 |
| 2021Q3 | 2208 | 0.7084 | 0.9785 | 0.8417 |
| 2021Q4 | 2175 | 0.6714 | 0.9241 | 0.8194 |
| 2022Q1 | 23 | 0.7893 | 1.0101 | 0.8884 |
| 2022Q2 | 672 | 0.7632 | 1.0795 | 0.8736 |
| 2022Q3 | 1 | NaN | NaN | NaN |
| 2022Q4 | 416 | 0.3945 | 0.5906 | 0.6281 |
| 2023Q1 | 1872 | 0.5004 | 0.8330 | 0.7074 |

(2022Q3 has only 1 usable row — a coverage gap in the top-trader column that quarter — and drops
out of the regression; every other quarter is well populated.) Every populated quarter sits at
R² between 0.39 and 0.82 — **every single one clears the 0.20 "refuted" bar on its own**, several
by 3-4x. There is no quarter where the relationship looks weak; 2022Q4/2023Q1 are the softest
(R²≈0.39–0.50) but still nowhere near "supported." Slope is consistently close to 1 with the
correct (positive) sign in every quarter — this is not a fragile or sign-flipping relationship.

## Pooled TRAIN, k = 1h (the decision row)

n = 14,620, **R² = 0.6649**, slope = 0.9422, pearson r = 0.8154.

## Census sweep across k (no decision weight — reported for completeness only)

| k | n | R² | slope | pearson r |
|---|---|---|---|---|
| 5m | 175,033 | 0.6118 | 0.9912 | 0.7822 |
| 15m | 58,437 | 0.6333 | 0.9860 | 0.7958 |
| 30m | 29,226 | 0.6482 | 0.9638 | 0.8051 |
| **1h** | **14,620** | **0.6649** | **0.9422** | **0.8154** |
| 2h | 7,315 | 0.6833 | 0.9347 | 0.8266 |
| 4h | 3,659 | 0.7244 | 0.9337 | 0.8511 |
| 8h | 1,829 | 0.7879 | 0.9656 | 0.8876 |
| 24h | 608 | 0.8581 | 0.9621 | 0.9264 |

R² rises monotonically with horizon (5m: 0.61 → 24h: 0.86) — the relationship gets *stronger*,
not weaker, at longer horizons. 1h sits at the low end of this range and is still far past the
refuted line.

## Verdict

**REFUTED.** Pooled TRAIN, k=1h: R² = 0.665, against a refuted threshold of ≥0.20 — more than 3x
over. Every populated quarter individually clears the refuted bar as well (0/11 quarters at or
below the supported line of 0.05; 11/11 populated quarters ≥ 0.39). This goes directly against
my stated pre-look expectation (I put 60% on "supported," 10% on "refuted" — the actual result
lands squarely in the 10% tail, and by a wide margin, not a borderline call).

## What I make of the result

The account-count-weighted top-trader ratio and R (`count_long_short_ratio`) move together very
tightly at 1h and every other horizon tested — slope near 1, R² 0.6-0.86. That is a much stronger
relationship than the earlier cell found between Δlog R and the *position-weighted*
`sum_toptrader_long_short_ratio` (Spearman −0.222, negative sign). Two series both called
"top-trader long/short ratio" behave completely differently against R: the count-weighted one is
strongly, positively, almost 1:1 correlated with R's changes; the position-weighted one is
weakly, negatively rank-correlated with R's changes. That contrast is itself informative and
should be surfaced to whoever owns the parent claim, not just the single verdict here.

My reading: `count_toptrader_long_short_ratio` and `count_long_short_ratio` are both **account-count**
ratios, just over different account populations (top traders by margin balance vs. everyone).
Account-count ratios are dominated by whatever the *modal* account is doing, and it is plausible
that the modal "top trader" account (someone in the top bracket by margin, which is a much lower
bar than "large position") is not meaningfully different in behavior from the modal account in
the all-accounts pool — both are swayed by the same price action and both flip in the same
direction at the same time. That would explain why the count-weighted series tracks R almost 1:1
while the position-weighted series (dominated by a handful of genuinely large books) decouples
and even goes the other way. In other words: this result does not obviously mean "top traders
drive R" in the causal sense the parent claim cares about (informed money pushing around
uninformed money) — it may mean the "top trader by count" bucket is not disjoint from the
population that makes up R at all, because both are counting heads, not dollars. I flag this
as an alternative reading, not a rebuttal of the pre-registered result: the regression is what it
is, and it fails the pre-committed threshold decisively, on its own pre-declared terms.

## What this means for the parent claim

D5 was an assumption-tier prop for the story "R's movers are small, uninformed position-takers,
not top traders." Taken at face value, this cell's result cuts against that assumption when
"top traders" is operationalized as the **count**-weighted ratio: a large, mechanically dominant
share of R's short-horizon variance moves in lockstep with the count-weighted top-trader ratio.
Combined with the earlier finding (position-weighted top-trader ratio is only weakly and
*negatively* related to R), the honest summary is: **which "top trader" series you pick changes
the answer to D5 from refuted to something closer to consistent-with-the-assumption.** This is a
genuine tension in the sub-claim's operationalization, not a clean pass/fail on the parent claim,
and should be reported as such rather than resolved by picking whichever series is more
convenient. It does not by itself say anything about the sign or existence of the forward-return
effect the parent claim ultimately rests on — D5 was descriptive scaffolding, not the mechanism
test itself.
