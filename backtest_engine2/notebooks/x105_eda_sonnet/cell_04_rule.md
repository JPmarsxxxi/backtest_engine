# cell_04 rule — C3.3 impostor

**Sub-claim (verbatim, decomposition table):** "The spread itself is not secretly trailing
volatility or trailing return wearing a positioning label (distinct from #045's impostor finding,
which was on the *raw* series, not the difference)." Tests floor Q3 (impostor).

**Menu row:** off-menu. 14c's Step-2 table has no "is X secretly Y" tool; this adapts **#045's own
contamination-screen method** (`alpha_log_provided.md:415-419`, ARTIFACT 1: corr(fuel, trailing
30d return)=+0.527 called an artifact; ARTIFACT 2: corr(fuel, trailing vol)=−0.874 called an
artifact) — same shape, applied to the *spread* instead of a raw fuel leg. Same family as cell_03's
off-menu Pearson/Spearman adaptation.

**Construct:** `spread_t = z_top,t − z_retail,t`, 7d rolling z-score, WIN=2016 bars — identical
construction to cell_03 (provisional window; C3.11 sweeps it later, not here).

**Price:** `close` from `data/binance_btcusdtperp_5m.parquet`, declared **trade_print** (last
executed trade in the 5m Binance kline — not a book side, not a mid), instrument **BTCUSDT
perpetual**, venue **Binance USD-M futures**. Loaded fresh through `eda_guard`; any prior direct
peek at this file's column names is disclosed in `ATTEMPTS.md` and carries zero weight here.

**Trailing quantities** (backward-looking only from bar t — no lookahead):
- `trailing_return_W(t) = log(close_t / close_{t-W})`
- `trailing_vol_W(t)` = rolling std of 5-min log returns over the trailing W bars ending at t

**Primary window:** W = 2016 bars (~7d) — matches the spread's own z-score horizon; if the spread
is secretly baked-in price action at its own normalisation scale, this window shows it clearest.
**Secondary windows** W=288 (1d), W=8064 (28d): reported as context only, same thresholds, **no
best-of headline** — this is a robustness look, not a swept parameter being optimised.

**Decision variable (primary window only):**
`D = max( |pearson(spread, trailing_return_2016)| , |pearson(spread, trailing_vol_2016)| )`

**Thresholds, pre-committed:**
- **REFUTED** if D ≥ 0.5 (matches the decomposition table's bar and #045's own artifact-calling
  scale: 0.527, 0.874).
- **SUPPORTED** if both `|corr|` at the primary window are ≤ 0.2.
- **INCONCLUSIVE** otherwise (0.2 < D < 0.5).

Secondary-window correlations are reported alongside but **cannot change the verdict** — if they
cross 0.5 while the primary window doesn't, that is flagged as a caveat, not a re-decision.

**Data:** BTC EXPLORE only (2020-09-01 → 2021-12-31). Inner join of metrics (5m) and price (5m) on
exact `t` match — no fuzzy join, no forward-fill across sources. CONFIRM not opened.

**Timestamps are compared**: metrics file's `t` (already timeliness-checked, cell_02) vs price
file's `t` — both must land on the same 5-minute grid for the inner join to be meaningful; join
size vs each source's own row count is reported as a sanity check, not a separate verdict.

**If refuted:** state the number plainly, then look at which of trailing return / trailing vol
carries it — a new claim, not a rescue of C3.3.
