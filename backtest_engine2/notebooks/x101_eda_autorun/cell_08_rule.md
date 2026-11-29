# cell_08 — pre-committed decision rule (H2 sub-claim D2)

**Written BEFORE cell_08.py was written or run. Never edited after seeing the result.**

## Sub-claim under test

**D2** — *R (`count_long_short_ratio`) stamped at `create_time` t is knowable at t: the stamp CLOSES the
snapshot window, so the content of the change log R(t) − log R(t−5m) lies in (t−5m, t] and none of it
lies after t.*

## What dies if it fails

Not the claim. The alignment of every later forward-return test does. If the stamp is early (R(t) holds
positioning taken after t), then any forward return that starts at t partly overlaps the window R was
measured over. That would make a contemporaneous co-movement look like prediction. PLAN.md: "every
forward test runs at the lag it implies; not a kill." D12, D13 and D17 inherit the lag this cell sets.

**What this test can and cannot show.** It can show *where the content of R ends* relative to the
stamp. It cannot show *when Binance published* R(t) through its live API. The archive has no
publication timestamp. Publication latency is therefore untestable here, and an allowance for it is
fixed in advance below.

## Tests — named, and where they come from

Skill-14c menu row: **"X predicts forward Y → IC (Pearson/Spearman) at horizons τ; lead-lag
cross-correlation."** The primary and secondary tests are that lead-lag cross-correlation.

1. **PRIMARY: 5-minute lead-lag Spearman profile.**
   ρ5_k = Spearman(ΔR(t), r5(t + k·5m)), for k ∈ {−6, …, +6}.
   - ΔR(t) = log R(t) − log R(t−5m). Both stamps must be present and exactly 5 minutes apart; a gap is
     never bridged.
   - P(u) = the `close` of the perp kline whose `close_time` is u − 1 ms, i.e. the last trade before
     instant u.
   - r5(u) = log P(u) − log P(u − 5m), the 5-minute bar that ends at u.

   If the stamp closes the window, ΔR(t) and r5(t) (k = 0) cover the same interval (t−5m, t]. Any
   stamp offset moves that coincidence to k ≠ 0.
2. **SECONDARY: 1-minute lead-lag Spearman profile.** Same test at finer resolution:
   ρ1_j = Spearman(ΔR(t), r1(t + j·1m)), for j ∈ {−15, …, +10}, where r1(u) = log P(u) − log P(u−1m)
   on the perp 1-minute klines. If the stamp closes the window, the window minutes are j ∈ {−4, …, 0}.
   A snapshot taken m minutes after t would raise same-signed ρ1_j at j = 1..m. This is the same
   menu tool at a finer grid, and it tests the same claim (D2) where the 5-minute grid would hide a
   leak shorter than one bar.
3. **CORROBORATION (off-menu; it tests which window the archive stamp closes, i.e. D2 itself):
   taker-ratio identity match.** The archive's `sum_taker_long_short_vol_ratio` at stamp t is, by
   Binance's definition, taker buy volume over taker sell volume for one 5-minute window. For each offset
   m ∈ {−2, −1, 0, +1, +2}, compute the perp kline ratio `taker_buy_base / (volume − taker_buy_base)` of
   the 5-minute bar ending at t + m·5m. Report the share of stamps where the two agree within relative
   tolerance 1e-6, and within 1e-3. The offset that matches locates the window that the stamp closes.
   **Caveat:** this identifies the convention for the archive's FLOW field. R is a snapshot and could in
   principle be built by a different job. So this test corroborates the primary result and never
   overrides it.
4. **HYGIENE CHECK (no verdict weight): the metrics file's own `c` column.** `_pull_binance_metrics.py`
   keys klines by OPEN time (`k['t'] = ot`) and merges on `t = create_time`. So the `c` stored on metrics
   row t should be the close of the bar [t, t+5m), which is P(t+5m), not P(t). Report the share of rows
   where `c` equals P(t) and the share where it equals P(t+5m). If the second is ~100%, the banked file
   carries a **5-minute look-ahead in its price columns** and `DATA_ADDED.md` records it. No earlier
   cell's verdict used those columns for a return; cells 02–04 used spot, and cell 06 M4 only compared
   levels.

## Data and what each column IS

- `data/btcusdt_metrics_5m.parquet`: Binance USD-M futures BTCUSDT **perp** positioning archive. Columns
  read are `t` (= `create_time`, UTC), `count_long_short_ratio` (all-account long/short ratio,
  a snapshot), `sum_taker_long_short_vol_ratio` (flow over one 5-minute window) and `c` (hygiene check
  only).
- `data/binance_btcusdtperp_5m.parquet` and `data/binance_btcusdtperp_1m.parquet`: the same perp's
  klines. `close` is a **TRADE PRINT**, not a quote and not a mid. A bar is knowable at `close_time`.
  No BTC quote exists inside TRAIN (cell_03), so these returns cannot come from a mid. At 1–5 minute
  resolution a trade print carries bid-ask bounce (cell_02 Roll: 5.4 bp at 5m on spot). Bounce adds
  noise that is symmetric in time around each bar. It does not create a same-signed correlation at a
  positive lag, so it cannot fake a leak; it can only dilute the profile.
- TRAIN only, sliced at read. Nothing after 2023-03-19 23:59:59 is materialised.

## Sample (x101_SPLITS.md)

- **Primary and secondary tests (forward returns at positive lags): EXPLORE only.** The EXPLORE
  quarters on hand are 2020Q3 (from 2020-09-01, where the archive starts), 2021Q1, 2021Q3, 2022Q1,
  2022Q3 and 2023Q1.
  - Embargo: t ≥ quarter start + 24h.
  - Purge: t + 30 min ≤ min(quarter end, 2023-03-19 23:59:59). 30 minutes is the largest forward
    offset used (+6 five-minute bars; the 1-minute profile reaches +10 min).
  - Negative lags read past prices only, and may cross a quarter boundary (SPLITS: "a feature's lookback
    may reach across").
- **Taker match and hygiene check: all of TRAIN, by calendar quarter.** Both are descriptive and score
  no return (SPLITS rule 5).

## Decision statistics (fixed here)

- In-window peak: k0 = argmax_{k ≤ 0} |ρ5_k|, and c = ρ5_{k0}. This is the co-movement the stamp
  convention must explain.
- **Same-signed after-stamp ratio**: A5 = max_{k=1..6} (sign(c)·ρ5_k)⁺ / |c|. Only an after-stamp
  correlation with the SAME sign as the in-window co-movement counts as a leak. An opposite-signed one
  is reversal content (which is D6/D12's business), not a mis-stamp.
- **1-minute leak ratio**: A1 = mean_{j=1..3} (s1·ρ1_j)⁺ / mean_{j=−4..0} |ρ1_j|, where s1 is the sign of
  Σ_{j=−4..0} ρ1_j.
- Per EXPLORE quarter q: k*_q = argmax_{k ∈ −6..6} |ρ5_k|, together with its sign relative to that
  quarter's own c_q.
- **Implied content lag** ℓ (in 5-minute bars) is the smallest ℓ ≥ 0 such that
  (sign(c)·ρ5_k)⁺ ≤ 0.20·|c| for every k ∈ {ℓ+1, …, 6}. It is computed pooled and per quarter.
  ℓ = 0 means no content after the stamp.

## Decision rule

- **SUPPORTED** if ALL of:
  - (a) pooled |c| ≥ 0.02, so the alignment peak can be located at all (pooled n ≈ 150k, naive
    SE ≈ 0.003);
  - (b) pooled A5 ≤ 0.20;
  - (c) k*_q ≤ 0, or k*_q > 0 with the opposite sign to c_q, in **≥ 5 of the 6** EXPLORE quarters;
  - (d) A1 ≤ 0.20.
- **REFUTED** (stamp early; content extends past t) if (a) holds AND ANY of:
  - A5 ≥ 0.50, OR
  - A1 ≥ 0.50, OR
  - k*_q ≥ +1 with the same sign as c_q in **≥ 2** EXPLORE quarters.
- **INCONCLUSIVE** otherwise. That covers pooled |c| < 0.02 (R does not co-move with price at 5
  minutes, so no alignment peak can be found), and any ratio strictly between the SUPPORTED and REFUTED
  bands.

The taker match and the hygiene check carry **no verdict weight**. If the taker match points to a
different window from the primary test, that disagreement is reported as a finding and the primary
result still decides.

## What the verdict sets downstream (pre-committed)

- **Execution lag handed to D12/D13/D17 = ℓ_final + 1 five-minute bar.**
  - ℓ_final = max(pooled ℓ, max over quarters of ℓ_q), a worst-case aggregation rather than a
    best-value pick.
  - The +1 bar is an allowance for API publication latency, which this archive cannot measure. It is
    fixed now and is not tuned later.
- SUPPORTED → ℓ_final = 0, so the execution lag is 1 bar (entry at P(t + 5m)).
- REFUTED → ℓ_final as computed, plus 1.
- INCONCLUSIVE → the conservative default: 2 bars (ℓ = 1, plus 1).
- D13 still reports every lag in {0, 1, 3, 6, 12} bars whatever this cell finds.

## Parameters — the four required items

The grids are k ∈ {−6..+6} five-minute bars, j ∈ {−15..+10} minutes and m ∈ {−2..+2}. They are
lead-lag *profiles*, and the lag is a location measurement rather than a tuned signal parameter. The
value this cell hands on is ℓ, so the four items apply to ℓ:

1. **Full sweep**: every ρ5_k (pooled and per quarter), every ρ1_j (pooled), and every taker-match
   share (by quarter) are printed.
2. **PIT selection mechanism for ℓ, fixed now**: walk the EXPLORE quarters in calendar order. The lag
   used in quarter q is L_q = the maximum of ℓ_q' over EXPLORE quarters q' strictly before q (the worst
   seen so far). The first quarter (2020Q3) uses the conservative default L = 1. A quarter whose own
   |c_q| < 0.02 has no ℓ_q and adds nothing to the maximum.
3. **The chosen series**: L_q for each of the six quarters is printed.
4. **The result of following it**: the number of EXPLORE quarters where the quarter's own ℓ_q > L_q,
   i.e. a leak the PIT lag would have let through. That count is the headline for the mechanism.
   The pooled ℓ is context. The value handed downstream is the worst-case ℓ_final above, not a best
   pick.

## Look count

This is **1 EXPLORE forward-return cell**, with 16 forward offsets (+1..+6 five-minute bars and
+1..+10 minutes), all at 1–30 minute horizons. Those horizons are outside the claim's 4–24h, and the
results are used for alignment only, never for choosing a signal. The negative and zero offsets are
past and contemporaneous returns. Everything goes into `ATTEMPTS.md` and the BELIEFS counter.

## What I expect

SUPPORTED, at about 60%. The flow field's documentation says "over the interval ending at the stamp",
and I would expect R's snapshot to share that job. I have no confident prior for the size of the
5-minute co-movement: if retail accounts change positions slowly, |c| may fall below 0.02 and the
verdict would be INCONCLUSIVE.
