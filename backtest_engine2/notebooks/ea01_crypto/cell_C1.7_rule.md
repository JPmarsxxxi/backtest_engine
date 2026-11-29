# cell_C1.7 — rule (written before any code exists)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row `C1.7`)

| id | claim | floor question | sub-claim | falsified if | columns | depends on |
|---|---|---|---|---|---|---|
| C1.7 | C1 | the mechanism's side bets | If "maximally tilted, no incremental buying power" is the real mechanism, the effect should be stronger when `sum_open_interest` is simultaneously near a local high (leverage genuinely maxed) than when OI is flat/falling at the same crowd-ratio extreme | interaction term (crowd-extreme × high-OI) t<1.5, i.e. no incremental lift from also being levered up | `count_long_short_ratio`, `sum_open_interest` | - |

Belongs to claim **C1 — Retail-crowd fade** (`CLAIMS.md`): an extreme `count_long_short_ratio`
(all-account headcount, BTC) predicts a **reversal** of the perp's return over the next 6-24h,
because the headcount ratio is dominated by many small, structurally slow-to-reposition accounts;
at an extreme they are maximally tilted with no incremental buying/selling power left, so the
marginal price-setting flow must come from the other side.

## Named test and menu row

Menu: `skills/14c-eda.md`. Floor question **#6 "The mechanism's side bets"** ("what else must be
true if the stated reason is the real reason? Test at least one thing the correlation alone would
not require") — this row's own literal title in `SUBCLAIMS.md`. No menu row is named "interaction
term" directly; this is on-menu by combination of two listed rows, same construction precedent as
`cell_C1.4` used: the **"X predicts forward Y"** row (IC/forward-return machinery) supplies the
target, and the **"X is monotone in Y"** row's own named tool — *"least-squares fit on a custom
basis matrix you have a reason to expect (`np.linalg.lstsq`, `rcond=None`), judged by MSE"* — supplies
the mechanism: a custom 4-column design matrix `[1, D, H, D*H]` where `D*H` is exactly the
interaction term the sub-claim asks for. This is the same combination logic `cell_C1.4_rule.md`
used to justify its quintile-spread test, applied here to a regression instead of a two-bucket mean.

## Construction (point-in-time)

- **Load:** `G.panel("btcusdt", RUN, CELL, cols=["count_long_short_ratio", "sum_open_interest",
  "o", "h", "l", "c"], with_funding=False)` — guard-clipped to discovery, tz-normalised, `c` renamed
  `bar_close`.
- **Crowd-extreme leg (D), reusing C1.4's exact construction for comparability:**
  - 7-day trailing causal z-score of raw `count_long_short_ratio` (2016 bars, `min_periods=288`),
    inclusive of bar t — the pre-registered lookback fixed by `SUBCLAIMS.md`'s C1 PIT-rule table,
    not swept here.
  - Quintile boundaries computed **once, from the full explore-window distribution** of that
    z-score (same design choice `cell_C1.4_rule.md` made and disclosed explicitly there).
  - `D_t = +1` if z_t is in Q1 (lowest quintile, crowd net-short extreme — mechanism predicts
    positive forward return / long side of the fade); `D_t = -1` if z_t is in Q5 (highest quintile,
    crowd net-long extreme — mechanism predicts negative forward return / short side of the fade);
    `D_t = 0` otherwise (non-extreme bars, Q2-Q4). This signing exists so a **positive** coefficient
    on `D` in the regression below means "the fade works in its claimed direction," matching
    `cell_C1.4`'s pre-declared fade direction (long Q1, short Q5).
- **High-OI leg (H) — a design decision this row must make; not covered by any PIT table:**
  - "Near a local high (leverage genuinely maxed)" vs "flat/falling" is operationalized as the
    **24-hour causal rate-of-change of `sum_open_interest`**, ending at bar t inclusive
    (`RoC_t = OI_t / OI_{t-288} - 1`, 288 bars = 24h at 5-minute bars) — the same construction
    `cell_C4.1`/`cell_C7.1` already established and vetted for this exact column in this exact
    dataset (24h chosen for comparability with C4's own pre-registered lookback and because C1's
    own PIT table doesn't cover this leg). A positive RoC means OI has been *rising* into bar t —
    the closest causal, already-available proxy for "moving toward a local high" available at t;
    a flat/negative RoC means OI is not currently being built up.
  - **OI-zero artifact, handled before any RoC is computed (`DATA_CARD.md` §1):** raw
    `sum_open_interest` reads exactly `0.0` on 127 explore bars (3 episodes, an upstream Binance
    pull artifact, not a real value — smallest genuine BTC OI is 2,772 contracts). Per the card's
    own instruction ("drop it, or treat OI as missing there — do not let a zero into a ratio or a
    log"), raw OI is masked to NaN wherever `np.isclose(oi, 0.0, atol=1e-9)` before the RoC ratio is
    computed, so any window touching a zero-artifact bar (at t or t-288) produces NaN, not a
    nonsensical ±100%+ spike, and is dropped from the regression rather than silently biasing it.
  - **Tercile cut, computed once from the full explore-window distribution** of the cleaned 24h RoC
    (same "compute boundaries once, from the whole explore distribution" design choice as the
    quintile cut above — a portfolio/regime-sort construction, not a live tradable threshold).
    `H_t = 1` (High-OI / "near a local high") if RoC_t is in the **top tercile**; `H_t = 0`
    (Low-OI / "flat or falling") if RoC_t is in the **bottom tercile**; the **middle tercile is
    excluded** (set to NaN and dropped) so the contrast matches the sub-claim's own binary framing
    ("near a local high... **than when** OI is flat/falling" — not a three-way comparison).
  - **Robustness only, reported but not decisive:** a median-split version of `H` (no middle-tercile
    exclusion, all bars kept) is also computed, to check the headline result is not an artifact of
    discarding the middle third.
- **Forward return:** `G.forward_return(df, "bar_close", "bar_close", 144, RUN, CELL, entry_lag=1)`
  — 144 bars = 12h, the same horizon `cell_C1.4` used for C1's own "the effect" row (this sub-claim
  states no horizon of its own; 12h is chosen for direct comparability with the effect this row is
  testing a side-bet of, not swept).
- **Window:** explore only, `SUBCLAIMS.md`'s fixed boundary, 2020-09-01 → 2022-12-31 (i.e.
  `index < 2023-01-01 UTC`).
- **Overlap control, decided in advance (same reasoning as `cell_C1.4`):** 12h forward returns on
  5-minute bars overlap by construction (143/144 bars shared with the neighbouring window), which
  inflates a naive OLS t-stat. The decision sample is **non-overlapping**, stepped every 144 bars
  starting at the first valid index after warm-up — the **same phase/anchor `cell_C1.4` used**, so
  the two C1 "effect"-family cells are directly comparable. The full overlapping sample is not
  reported at all in this cell (unlike C1.4, which reported it as explicit context) because an
  interaction-term OLS on a heavily overlapping sample would not be a "context" number so much as a
  actively misleading one for a 4-parameter model — omitted rather than published as false context.
- **Regression:** `y = fwd_return`, `X = [1, D, H, D*H]` (constant, crowd-extreme-signed, high-OI
  dummy, interaction), fit by `np.linalg.lstsq(X, y, rcond=None)` (the menu's own named tool),
  standard errors from the standard OLS homoskedastic covariance formula
  `sigma2 * inv(X'X)`, `sigma2 = SSR / (n - k)`, `t = beta / se`. Rows with any NaN among
  `{fwd_return, D, H}` (including the excluded middle tercile of H) are dropped before fitting.
  **The interaction coefficient (`D*H`'s beta) and its t-stat are the decision statistic.**

No swept parameter belongs to this row beyond what is already fixed above (7d z-lookback from the
C1 PIT table; 12h horizon matching C1.4; the OI-RoC lookback and tercile-cut method decided here in
writing, with a median-split robustness check reported as context only) — there is no grid to sweep
for this specific row.

## Supported / refuted / inconclusive

- **Supported if:** the interaction coefficient (`D*H`) is **positive AND t ≥ 1.5** — a positive
  sign is required, not just significance, because a *negative*, statistically-distinguishable
  interaction would mean high-OI **dampens** rather than amplifies the fade, which is not
  "incremental lift" and would not support the mechanism's side bet even though it clears |t|≥1.5.
  This sign requirement is stated here, before running, precisely because the sub-claim's own
  falsified-if clause is written on `t` alone and could otherwise be gamed by a significant
  wrong-signed coefficient being misreported as "supported."
- **Refuted if:** t < 1.5 (in either direction, verbatim from the sub-claim's falsified-if clause),
  **or** the coefficient is negative with t ≥ 1.5 (significant, but in the direction that
  contradicts "incremental lift" — refuted for the reason given above, not merely "not supported").
- **Inconclusive if:** the regression sample (after dropping NaNs, including the excluded middle
  tercile of H) has fewer than 200 non-overlapping observations total, or either `D*H=1` (extreme
  AND high-OI) or `D*H` variants used to identify the interaction have fewer than 30 observations —
  too few for the interaction coefficient's standard error to be trusted, given C1.4's own
  comparable non-overlapping extreme-quintile cell size (~658 across both extremes before any
  further OI split).

## Cost note (pre-declared, not deferred)

This row does not itself produce a new tradable spread number (C1.9 is the economics row for C1's
headline effect) — it tests whether a *second* conditioning variable adds incremental lift to the
already-measured C1.4 spread. If supported, the natural follow-up economics question ("does the
OI-conditioned sub-portfolio's larger spread still clear cost after being conditioned into a smaller
sample") is **not** answered here and will be flagged as an open question in the report if it comes
up, not silently assumed.
