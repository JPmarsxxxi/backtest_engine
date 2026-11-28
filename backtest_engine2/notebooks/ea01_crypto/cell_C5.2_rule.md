# cell_C5.2 — rule (written before any code)

## Sub-claim (copied verbatim from `SUBCLAIMS.md`, row C5.2)

**id:** C5.2 | **claim:** C5 | **floor question:** impostor

> The flow ratio is not simply tracking the contemporaneous bar's own return (a same-bar look-ahead
> risk given taker volume and price move share a bar) — check same-bar correlation vs **next**-bar
> correlation.

**Falsified if (verbatim):** same-bar |correlation| exceeds next-bar |correlation| by >3x, **and**
the claim's headline test does not use strictly-lagged data (would indicate the effect is a same-bar
artifact, not a predictive one).

**Columns:** `sum_taker_long_short_vol_ratio`, `o`/`h`/`l`/`c`. **Depends on:** none.

## Which menu row this is

Off the standard IC/momentum menu, but it maps to `14c-eda.md` Step-1 decomposition-floor item **#3,
Impostor** ("is this secretly something we already have for free: price, trailing return, ... a
twin series?") applied to C5's flow claim specifically. Also matches menu row "X predicts forward Y"
→ lead-lag cross-correlation, computed at lag 0 (same-bar) vs lag +1 bar (next-bar).

## Design, decided before running anything

- **Coin/window:** BTC, **explore only** (2020-09-01 → 2022-12-31, per `SUBCLAIMS.md`'s fixed
  boundary). Confirm has not been opened by C3.5 for this claim family and this row does not need it.
- **Same-bar return:** `ln(c_t / o_t)` for the same row `t` that the ratio is stamped at — the return
  fully contained inside the same 5-minute interval as the ratio, computed directly from the loaded
  `o`/`bar_close` columns (no `forward_return` call needed here — it is not a tradable return, it is
  the artifact being tested for).
- **Next-bar return:** `G.forward_return(df, "bar_close", "bar_close", horizon=1, entry_lag=1, ...)`
  — the guard's minimum legitimate lag. This is `ln(c_{t+2}/c_{t+1})`, i.e. the return of the bar
  immediately after the entry-lag buffer the guard enforces on every claim in this run. This **is**
  "next-bar" in this pipeline's terms: nothing faster than this can ever be a headline test here,
  because `forward_return` refuses `entry_lag<1`.
- **Correlation:** Spearman ρ between the ratio (non-null rows only, no forward-fill — matches C5.1's
  missingness handling) and each of the two returns, explore window, BTC.
- **Context only, not part of the headline comparison:** Spearman ρ at horizon = 3/6/12 bars
  (15/30/60 min) forward, same entry_lag=1, to show whether same-bar's magnitude (if any) decays the
  way a real lead-lag signal should, or whether it's flat/noise beyond 1 bar.
- **Noise floor:** a correlation with |ρ| < 0.01 is treated as indistinguishable from zero for the
  purpose of the ratio test (a ratio of two near-zero numbers is not informative).
- **Minimum n:** each correlation needs ≥500 non-null paired observations (BTC explore has ~230k
  rows at 86% coverage, so this floor should not bind — reported as a check, not expected to fail).

## Supported / refuted / inconclusive — each with a number

- **Supported if:** EITHER (a) |same-bar ρ| ≤ 3 × |next-bar ρ|, OR (b) both |same-bar ρ| and
  |next-bar ρ| are below the 0.01 noise floor (ratio undefined/meaningless, no artifact large enough
  to matter either way). In both cases, separately confirm — as a factual, non-optional check — that
  C5.3's headline test is built on `G.forward_return` with `entry_lag=1`, which the guard enforces
  code-side and cannot be bypassed; record this confirmation explicitly since the sub-claim's
  falsification condition is a **conjunction** (ratio-blowup AND unlagged headline) and the second
  half can structurally never be true in this pipeline.
- **Refuted if:** |same-bar ρ| > 3 × |next-bar ρ|, |same-bar ρ| ≥ 0.01 (non-trivial in absolute
  terms, not just noise), **and** the headline test can be shown to use unlagged data. Given the
  guard's hard `entry_lag>=1` floor, this full conjunction cannot be satisfied inside this pipeline —
  but if the ratio-only half of the condition trips (large same-bar/next-bar gap) it is reported
  prominently as the number that worries me, not silently dropped, even though it does not flip the
  formal verdict.
- **Inconclusive if:** either window has <500 non-null paired observations, or the two correlations
  have overlapping bootstrap/CI-implied noise bands wide enough that "3x" cannot be distinguished
  from "1x" (i.e., the ratio itself is not estimated precisely enough to apply the rule).

## No swept parameter here

C5.2 does not sweep a parameter — the only "parameter" analogous to C5's horizon sweep (5/15/30/60
min) appears only in the context panel (3/6/12-bar forward ρ), which is explicitly non-headline per
this rule and per `SUBCLAIMS.md`'s C5 row (the horizon sweep proper belongs to C5.3, not this row).
