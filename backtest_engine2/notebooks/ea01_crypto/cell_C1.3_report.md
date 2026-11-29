# cell_C1.3 — report

## Sub-claim tested

`SUBCLAIMS.md` row **C1.3** (floor question: "assumption"): *Retail accounts are actually
"structurally slow to reposition" — check the day-over-day autocorrelation of the raw ratio (not its
z-score) is high (i.e. it's a slow-moving stock, consistent with the mechanism).* Falsified if 1-day
autocorrelation of raw `count_long_short_ratio` < 0.5. Belongs to **C1 — Retail-crowd fade**
(`CLAIMS.md`).

## Test

Menu: `skills/14c-eda.md`, floor question #2 ("Assumption" — "what does the claim's story take for
granted? Test that directly"), using the Step-2 tool table's autocorrelation row ("X has long
memory / momentum") borrowed for this purpose — same construction `cell_C2.2` used on the sibling
`sum_toptrader_long_short_ratio` column (for a different reason, a lower bar). Full construction
pre-registered in `cell_C1.3_rule.md` before any code was written:

- `count_long_short_ratio` (BTC), **raw level, no z-scoring**.
- Time-based 1-calendar-day lag Pearson autocorrelation, computed on covered bars only (both `t` and
  `t-1day` non-null), pairwise-complete.
- Window: explore only, 2020-09-01 → 2022-12-31 inclusive (EXPLORE_END = 2023-01-01 exclusive).
- Headline lag fixed at 1 day (the sub-claim's own wording); 3-day and 7-day lags run as
  context/robustness only, per the rule file — neither can move the verdict.
- Min-pair floor: 500 valid lag-pairs, same convention as C2.1/C2.2/C2.5.

## Results

| statistic | value |
|---|---|
| explore rows (BTC panel) | 244,875 |
| raw non-null bars in explore | 239,116 (97.65% of explore bars) |
| **valid 1-day lag-pairs, n** | **238,048** |
| **1-day autocorrelation (headline)** | **0.8397** |
| 3-day autocorrelation (context) | 0.6693 (n=236,877) |
| 7-day autocorrelation (context) | 0.5330 (n=234,571) |

Monthly 1-day-lag autocorrelation across explore (27 months, n≥50 pairs each, full table in
`cell_C1.3_monthly_autocorr.csv`): ranges from **0.422** (2021-09) to **0.910** (2021-10), median
around 0.68-0.70. Two months (2021-09: 0.422, 2022-04: 0.484) fall **below** the 0.5 headline
threshold; one more (2021-02: 0.515) sits barely above it. All other 24 of 27 months clear 0.5
comfortably.

## Verdict against the pre-registered rule

**SUPPORTED**: 1-day autocorrelation = 0.8397 ≥ 0.5 bar, with n = 238,048 ≥ 500. Not a close call —
the pooled statistic clears the threshold by a wide margin (68% relative to the 0.5 line), and even
the 7-day lag (0.533) still clears it on its own, well past the point where the headline number was
decided.

## What worries me about this result — flagged, not dropped

1. **Two months out of 27 dip below the 0.5 line the pooled number cleared so easily**
   (2021-09: 0.422; 2022-04: 0.484), and a third (2021-02: 0.515) sits within a hair of it. Had either
   of the two low months been tested in isolation as "the" number, this row would have refuted. The
   pooled/monthly gap here is smaller than it looks at first glance: the premise being tested is about
   the *typical* behaviour of the ratio, and the sub-claim's falsifier is written on the pooled
   1-day autocorrelation, not a per-month floor — so this does not change the verdict — but a reader
   should know the "slow-moving stock" property is not uniformly strong every month, it is strong on
   average with real month-to-month wobble.
2. **No monotonic decay is required by the rule, and none is claimed** — the 1D→3D→7D sequence
   (0.840 → 0.669 → 0.533) does decay smoothly, which is exactly the signature of a genuinely
   persistent (not spuriously-inflated-at-lag-1) series; a series that dropped sharply between 1D and
   3D and then flattened would have suggested a narrower artifact (e.g., a data-refresh cadence)
   rather than a real slow-moving stock. This decay pattern is consistent with — not proof of — the
   "slow-moving stock" story, and is reported as a supporting observation, not a separate test.
3. **This is a premise check, not an effect check.** A high autocorrelation confirms the ratio is
   slow-moving, which is *necessary* for the mechanism's story (accounts can't quickly reposition) to
   make sense, but it says nothing about whether that slowness actually produces the reversal C1.4
   claims. C1.3 passing does not rescue C1.4/C1.6/C1.10 if those independently show the effect
   decaying or inverting — it only means the premise itself was never the weak link.
4. **Cost sanity:** not applicable. This is a data-quality/premise gate on one column's serial
   structure, not an effect or P&L test — no round-trip cost comparison is required here, consistent
   with how `cell_C2.2_report.md` and `cell_C4.1_report.md` treated their own non-effect rows.

## What this means for C1

The assumption behind C1's mechanism — that the all-account headcount ratio is a slow-moving stock,
not something that re-randomizes bar to bar — holds clearly on this data: 0.84 same-direction
correlation day over day, decaying gracefully at 3d/7d, and clearing the 0.5 bar in 25 of 27 monthly
sub-periods. This does not, by itself, say anything about whether the reversal effect (C1.4) is real
or about why its sign inverted on VAL (`CLAIMS.md`'s central open question for C1) — a slow-moving
ratio is equally consistent with a stable reversal mechanism and with a mechanism that used to work
and stopped. What C1.3 rules out is the much weaker alternative story that the whole premise was
never true to begin with; that alternative is now closed off, and the sign-instability question stays
squarely on C1.6/C1.10's plate.

## Files

- Rule (written first): `cell_C1.3_rule.md`
- Code: `cell_C1.3.py`
- Results tables: `cell_C1.3_results.csv`, `cell_C1.3_monthly_autocorr.csv`
- Plot: `plots/cell_C1.3_count_ratio_raw_level_autocorrelation.png`
