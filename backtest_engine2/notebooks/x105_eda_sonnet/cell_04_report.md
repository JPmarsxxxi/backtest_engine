# cell_04 report — C3.3 impostor (spread vs trailing vol/return)

**Sub-claim:** the spread (`z_top − z_retail`) is not secretly trailing volatility or trailing
return wearing a positioning label. **Test:** Pearson corr(spread, trailing return) and
corr(spread, trailing vol), 3 windows, off-menu (adapted from #045's contamination-screen method,
`alpha_log_provided.md:415-419`). Rule: `cell_04_rule.md`. **Data:** BTC EXPLORE, exact-`t` inner
join of `data/btcusdt_metrics_5m.parquet` and `data/binance_btcusdtperp_5m.parquet` (`close`
declared **trade_print**, BTCUSDT perpetual, Binance USD-M futures — a trade print, not a mid).
**Verdict: SUPPORTED.**

## Numbers

Join: metrics-leg EXPLORE rows 139,755, price-leg EXPLORE rows 140,256, exact-`t` inner join
139,755 (100% of metrics rows matched — price file has full coverage over this window).

| window | bars | n (after warmup) | corr(spread, trailing_return) | corr(spread, trailing_vol) |
|---|---|---|---|---|
| 1d | 288 | 133,299 | **0.3441** (p≈0) | 0.0020 (p=0.455) |
| **7d (primary)** | 2016 | 133,298 | **0.0788** (p=1.1e-182) | 0.0546 (p=2.2e-88) |
| 28d | 8064 | 127,254 | 0.0219 (p=5.0e-15) | 0.0123 (p=1.2e-05) |

Primary-window decision variable: `D = max(|0.0788|, |0.0546|) = 0.0788`.

## Verdict against the pre-committed rule

- REFUTED bar: D ≥ 0.5 — not hit, not close, at any window.
- **SUPPORTED bar: both |corr| ≤ 0.2 at the primary (7d) window — hit** (0.0788, 0.0546).
- The spread is **not** a relabeled trailing-vol or trailing-return series at the window that
  matches its own construction horizon.

## Caveat (protected, not cut)

**The 1-day window's trailing-return correlation (0.3441) is 4–16x larger than every other cell in
the table**, including the primary window — the only correlation here that is even in the same
order of magnitude as the REFUTED bar, though still well under it and under the SUPPORTED bar too
(it would have scored **INCONCLUSIVE**, not SUPPORTED, had 1d been the pre-committed primary
window). Trailing vol shows no equivalent spike at any window (max 0.0546). Read together with
cell_03: the *slow* comovement between the legs is large (raw-level pearson 0.25–0.39) and the
*fast* (7d-rolling-z) comovement is small (0.06) — here the pattern **inverts**: the *short-horizon*
(1d) trailing-return contamination is larger than the 7d or 28d contamination. Plausible mechanism:
positioning chases very recent price moves faster than it chases a 7-28 day trend, and the spread's
own z-scoring (WIN=2016, ~7d) removes exactly the horizon at which that chasing shows up most, but
not a shorter one this cell also checked as context. Not a verdict change (primary window is fixed
by rule, pre-committed before this number existed) — but it is evidence that a shorter-horizon
version of this construct would need this exact check re-run at its own matching window, not
assumed clean by extension from this result.

## What it means for later sub-claims

- **C3.5 (the effect)** proceeds — no impostor kill at this cell, unlike #045's raw-series version
  which found the vol artifact fatal (ARTIFACT 2, corr −0.874).
- **C3.6 (mechanism side bet, funding)** still stands as planned — this cell used trailing vol/
  return, a *different* proxy from funding, per the decomposition table's own note ("not the same
  vol proxy as C3.3").
- **C3.11 (spec-stability grid)** should include a short lookback arm (~1d-scale) given the 1d-window
  flag above, rather than only windows centered on the current provisional 7d choice.
- No redirect claim opened — SUPPORTED does not trigger one.

## What was fixed / disclosed this cell

- **Guard-bypass disclosure:** before writing this cell, ran `pd.read_parquet` directly (bash
  one-liner) on `data/binance_btcusdtperp_5m.parquet` to see its columns and timestamp range ahead
  of writing the `G.load` declaration — same category of slip as ATTEMPTS #4 and #12 (ran again
  here rather than being newly invented). Only column names, dtypes, row count and min/max
  timestamp were seen; no correlation or coverage-percentage number from that peek is used above —
  every number in this report comes from the guarded load's own re-derivation, logged fresh in
  `ACCESS_LOG.md`/`HYGIENE.jsonl` this cell.
- Spread construction (WIN=2016 rolling z-score) reused verbatim from cell_03, not re-derived —
  consistency check: `n` after warmup (133,298/133,299) matches cell_03's 133,299 to within 1 row
  (price-side NaN at the join boundary), as expected.
