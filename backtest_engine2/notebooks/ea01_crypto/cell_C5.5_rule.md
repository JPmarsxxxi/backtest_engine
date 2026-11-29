# cell_C5.5 — rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C5.5`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C5.5 | C5 | the mechanism's side bets | If "resting liquidity not yet absorbed" is the mechanism, the effect should be weaker when contemporaneous `v` (volume) is unusually high (more liquidity present to absorb the imbalance immediately) | effect size does not shrink in the high-volume tercile relative to the low-volume tercile | `sum_taker_long_short_vol_ratio`, `v`, `o/h/l/c` | - |

Belongs to claim **C5 — Taker-flow momentum** (`CLAIMS.md`): a change in
`sum_taker_long_short_vol_ratio` (perp, 5-min taker buy÷sell volume, a **flow**) predicts continuation
of perp returns over the next 5–60 minutes, because aggressive marketable orders reveal urgent demand
that resting liquidity has not yet fully absorbed, and the imbalance persists while market makers
replenish quotes.

## Context from the two completed sibling reports (read first-hand, per the launch instruction)

- **`cell_C5.1_report.md`** (existence): raw ratio has genuine bar-to-bar variance (207,242 distinct
  non-missing values, 0.005% stuck-repeat share); a naive forward-fill through the ~15% BTC
  missingness does not flip the sign of ratio-vs-forward-return at any of the 4 pre-registered
  horizons. Flags, unregistered: **all four raw-ratio Spearman ρ values (excluded-bars treatment) are
  negative** — reversal-shaped, opposite the claim's stated continuation direction.
- **`cell_C5.2_report.md`** (impostor): same-bar correlation (−0.0501) is 4.03x the next-bar
  correlation (−0.0124) — a real same-bar artifact, structurally neutralized here because
  `G.forward_return` refuses `entry_lag<1`. Also flags, unregistered: both same-bar and next-bar
  correlations are **negative**, opposite the mechanical "aggressive buying lifts price" story and the
  claim's stated continuation direction.
- **What this means for C5.5's design.** The whole-distribution raw relationship in this window looks
  like reversal, not momentum. C5.5 does **not** re-litigate that (C5.3 is the effect/direction row).
  The mechanism named in C5.5 — "resting liquidity not yet absorbed" — is a story about **magnitude**
  of the imbalance's predictive pull being diluted when more liquidity is present, independent of
  whether that pull nets out as momentum or reversal in this sample. So this row tests **|effect
  size|** (magnitude of the ratio→forward-return relationship) conditioned on contemporaneous volume,
  not the sign or "the effect" itself. A shrinking |ρ| in the high-volume tercile is evidence for the
  liquidity-absorption story regardless of which direction the correlation points; a non-shrinking or
  growing |ρ| is evidence against it, again regardless of direction. Both siblings' negative-sign
  finding is carried forward as context, not re-tested here.
- No `cell_C1.7` or `cell_C3.4` report exists yet to copy from directly (both are the same "mechanism's
  side bet, interaction/conditioning" design for their own claims) — this row is built straight from
  the menu and the sub-claim table's own wording, using the same **t/z-threshold-of-1.5** convention
  those two sibling rows specify in `SUBCLAIMS.md` ("interaction term ... t<1.5"), for consistency
  across this claim family's mechanism-side-bet rows.

## Named test and menu row

Off standard menu (no row in `skills/14c-eda.md`'s Step-2 tool table covers "does a conditioning
variable attenuate a correlation"). Built from decomposition-floor question **#6 The mechanism's side
bets** ("what else must be true if the stated *reason* is the real reason? Test at least one thing the
correlation alone would not require"), same floor item C1.7/C3.4 use for their claims, adapted to a
volume-tercile split rather than an OI-level split.

## Construction (point-in-time)

- **Ratio representation:** raw ratio, no smoothing — `sum_taker_long_short_vol_ratio` as-is (matches
  C5.3/C5.4's pre-registered feature construction: "raw bar value, no smoothing to select").
- **Missingness (ratio):** **excluded**, not forward-filled — same convention as C5.2 and C5.4. C5.1
  already showed excluded vs filled do not flip sign at any horizon; excluded is the cleaner
  construction with no fill artifacts entering the tercile-split correlations.
- **Volume representation:** `v` (base volume for that bar), used **contemporaneously** with the bar
  the ratio is stamped at — the sub-claim's own wording says "contemporaneous `v`", not a lagged or
  smoothed volume measure.
- **Tercile assignment (point-in-time, no lookahead):** cut on `v`'s own non-missing sequence using
  **expanding quantile thresholds**, computed causally, inclusive of the current observation
  (`v.dropna().expanding(min_periods=7000).quantile(q)` for q in {1/3, 2/3} — `min_periods=7000` is
  the same ~29-day warm-up `cell_C5.4` used for the ratio's own decile cuts, applied here to `v`
  instead). **Low-volume tercile:** `v <= q_(1/3)` at that bar. **High-volume tercile:** `v > q_(2/3)`
  at that bar. The middle tercile is computed but **not used** in the comparison — the sub-claim's own
  wording names only "the high-volume tercile" and "the low-volume tercile," and dropping the middle
  third gives the cleanest contrast between the two extremes the mechanism is actually about.
- **Forward return:** `G.forward_return(..., entry_lag=1)`. **Horizons:** all **four pre-registered C5
  horizons** — 5/15/30/60 min (1/3/6/12 bars @ 5-min) — per `SUBCLAIMS.md`'s C5 PIT-rule row: no
  single horizon is pre-registered, sweep reported as a full curve, no single headline number. This
  row's verdict is therefore built across the whole curve, not one picked horizon.
- **Window:** explore only, 2020-09-01 → 2022-12-31 (fixed boundary, unchanged). BTC only (this row is
  not a replication check; ETH replication is C5.7).

## Effect-size metric and significance test (at every one of the 4 horizons)

1. **Effect size** = Spearman ρ(ratio, forward return), computed **separately** within the low-volume
   tercile subsample and the high-volume tercile subsample (non-null ratio, non-null forward return,
   tercile-membership mask, all jointly required). Reported both **signed** (for context, since both
   sibling rows found the whole-sample sign is negative/reversal-shaped) and as **|ρ|** (the magnitude
   the mechanism's side bet is actually about).
2. **Significance of the shrink:** Fisher r-to-z transform of the two **signed** correlations,
   `z_low = arctanh(ρ_low)`, `z_high = arctanh(ρ_high)`, difference statistic
   `z_diff = (z_low − z_high) / sqrt(1/(n_low−3) + 1/(n_high−3))`. This tests whether the two
   tercile-specific correlations differ from each other at all (not merely whether each is
   individually significant) — the correct test for "did conditioning on volume change the
   relationship," treating the two tercile subsamples as independent draws for this purpose (an
   approximation given both are drawn from the same time series, noted as a caveat, not hidden).

A horizon is **trustworthy** only if both tercile subsamples have **n ≥ 1,000** 5-minute bars at that
horizon (same sparsity floor `cell_C5.4` used for decile buckets).

## Supported / refuted / inconclusive — each with a number

- **Supported if:** at **any** of the 4 trustworthy horizons, the effect **shrinks** in the
  high-volume tercile (**|ρ_high| < |ρ_low|**) **and** the shrink is not noise
  (**|z_diff| ≥ 1.5**, the same threshold `SUBCLAIMS.md` uses for the sibling interaction-term rows
  C1.7 and C3.4) — OR-across-the-curve, matching `cell_C5.4`'s asymmetric convention (no single
  pre-registered headline horizon exists for C5, per `SUBCLAIMS.md`'s own C5 PIT-rule row).
- **Refuted if:** at **every** trustworthy horizon, the effect does **not** shrink meaningfully — i.e.
  at every trustworthy horizon, either `|ρ_high| ≥ |ρ_low|` (no shrink at all), or `|ρ_high| < |ρ_low|`
  but `|z_diff| < 1.5` (an apparent shrink indistinguishable from noise) — AND-across-the-curve,
  matching the verbatim falsification text ("effect size does not shrink...") applied to the whole
  pre-registered horizon set rather than one cherry-picked horizon.
- **Inconclusive if:** **no** horizon is trustworthy (either tercile subsample has n < 1,000 at every
  one of the 4 horizons) — not expected given ~207k non-missing ratio bars split into thirds (~69k per
  tercile before the forward-return dropna), but stated for rigor.

## Cost

Not applicable — this is a mechanism/conditioning check on effect magnitude, not a P&L or economics
comparison. Per `04-costs.md` §4b, economics belongs to C5.8, downstream and conditional on C5.3. No
spread is measured anywhere in this dataset regardless; noted here for completeness even though this
row makes no cost claim.
