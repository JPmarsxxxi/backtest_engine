# cell_C4.4 — pre-registered rule

## Sub-claim (copied exactly from `SUBCLAIMS.md`, row C4.4)

| field | value |
|---|---|
| id | C4.4 |
| claim | C4 |
| floor question | attribution |
| sub-claim | Confirm `sum_open_interest` (contracts) diverges enough from `sum_open_interest_value` (USD) in *this* sample to justify using the coin-denominated column at all — compute their correlation on explore |
| falsified if | correlation between the two RoC series >0.95 (i.e. price moves so little relative to OI moves in this sample that the contamination the claim is designed to avoid barely exists here, making the column choice moot) |
| columns | `sum_open_interest`, `sum_open_interest_value` |
| depends on | - |

## Where this comes from

- **Named test:** none of `skills/14c-eda.md`'s Step-2 tool menu rows fit directly (there is no
  "do two near-duplicate columns actually diverge" row named as such). This is built directly from
  the decomposition-floor question **#4 Attribution** ("which component is doing the work? Drop a leg
  or a term and see what survives") — here, the "term" is the column-denomination choice itself
  (contracts vs USD), and the falsification threshold (correlation >0.95 on the RoC series) is copied
  verbatim from `SUBCLAIMS.md`'s C4.4 row, not invented here.
- Serves claim **C4** (`CLAIMS.md`): C4's own text names `sum_open_interest` (contracts) specifically
  "to avoid re-measuring" the already-logged artifact that `sum_open_interest_value` (USD) is
  contaminated by price appreciation alone (`alpha_log.md:522`, corr +0.527 of `z(OI in USD)` with
  trailing 30-day return, vs corr −0.047 for the contract-denominated series). C4.4 checks whether
  that column choice actually matters **in this sample** — if the two series' rate-of-change move
  almost in lockstep, BTC price barely moved relative to OI over the measurement window and the
  entire reason for preferring the contract column is moot here, which would be worth flagging even
  though it does not change which column C4.1/C4.3/C4.5 already used.

## Mechanism, stated plainly

`sum_open_interest_value` (USD) ≈ `sum_open_interest` (contracts) × price. Over any window long
enough for price to move materially, the USD series' rate-of-change picks up a price term that the
contract series does not: `RoC(value) ≈ RoC(contracts) + RoC(price)` (additive in logs, approximately
additive in simple RoC when both terms are small). If price barely moved over the window relative to
OI's own change, the two RoC series will correlate almost perfectly (the price term is negligible) —
that is exactly the >0.95 falsification condition. If price moved enough to matter, the two series
should visibly diverge, and correlation should sit measurably below 0.95.

## Swept parameter / lookback used

C4's own PIT table (`SUBCLAIMS.md`): *"OI rate-of-change lookback (1h/4h/24h) — Pre-registered at
**24h**... Other lookbacks are explore-only robustness."* C4.4 is a same-claim attribution check on
the identical construction C4.1/C4.3/C4.5 use, so it inherits the same PIT choice rather than
re-deriving a new one:

- **Full grid:** 1h (12 bars @ 5-min), 4h (48 bars), 24h (288 bars) rate-of-change, on both
  `sum_open_interest` and `sum_open_interest_value`.
- **Point-in-time rule:** the **24h** lookback is the headline correlation this rule is decided on.
  1h/4h are computed and reported alongside as **robustness only**, no headline number attached.
- RoC construction: `RoC_t = X_t / X_{t-n} - 1`, causal, no centering, no smoothing — identical to
  `cell_C4.1`'s construction, applied to both OI columns.
- As **context only** (not the decision stat): raw-level Pearson correlation of the two series is
  also reported, since it is a cheap sanity check that the two columns are not literally the same
  numbers under two names, but a level correlation on two co-trending non-stationary series is not a
  meaningful attribution test on its own (`skills/14c-eda.md`'s standing caution: "run on returns, not
  levels" — the level number is reported, never decided on).

## The known defect and how it is handled here

`DATA_CARD.md` §1 and `cell_C4.1_report.md`: `sum_open_interest` reads **exactly 0.0** on 127 BTC
bars across three dated episodes in the explore window (2021-05-22 04:25→05:10, 10 bars;
2022-03-07 15:30→2022-03-08 01:05, 116 bars; 2022-03-08 07:10, 1 bar) — a confirmed upstream
pull artifact, not a real OI reading (OI cannot hit zero and fully recover minutes later). A
rate-of-change computed across one of these zero levels produces a spurious −100%-then-huge-positive
spike that lands in the extreme tail of any RoC measure and would corrupt a correlation estimate.

**Handling, decided before running any code:**
1. Check whether `sum_open_interest_value` carries exact-zero reads on the **same** bars (it comes
   off the same upstream pull, so this is the expected pattern, but it is confirmed in-code, not
   assumed).
2. Treat any bar where **either** column reads exactly 0.0 (`np.isclose(x, 0.0, atol=1e-12)`) as
   **missing** (set to `NaN`) on **both** columns before computing any RoC. This is a stricter version
   of "drop the episodes" — it removes the zero from entering a ratio or a log in either series, and
   it also removes the RoC observations at `t+1h`, `t+4h`, `t+24h` after a zero level re-enters the
   window via the shifted denominator/numerator (pandas `NaN` propagates through the division
   automatically once the level itself is `NaN`).
3. Report how many raw bars were nulled this way and how many finite RoC pairs survive at each
   lookback, so the correlation's `n` is transparent.

## Data / window

- Coin: **BTC** only. `sum_open_interest_value` is on the metrics card for BTC and ETH, but C4's
  headline effect test (C4.3) and C4.1's existence gate are both BTC-only; C4.4 stays on the same coin
  as the claim it attributes, consistent with C4.1's own stated reasoning. ETH is not tested here (no
  ETH row exists for this sub-claim in `SUBCLAIMS.md`; C4.7 is the dedicated ETH replication row for a
  different sub-claim).
- Window: **explore only**, 2020-09-01 → 2022-12-31, per `SUBCLAIMS.md`'s explore/confirm boundary.
  This sub-claim has no dependency and is not the confirm-opening row, so no confirm data is touched.

## Decision rule — pre-committed before any code is run

Let `corr_24h` = Pearson correlation between the 24h RoC of `sum_open_interest` and the 24h RoC of
`sum_open_interest_value`, BTC, explore window, computed on the pairwise-finite sample after the
zero-level nulling above (both nulled bars and any RoC pair touching a nulled level excluded via
`NaN` propagation, not via a separate manual episode-date filter — belt-and-suspenders, but the
nulling step alone is sufficient since it is stricter).

Let `n_finite` = number of paired, finite (24h, BTC) RoC observations the correlation is computed on.

- **Supported if:** `n_finite >= 500` AND `corr_24h <= 0.95` — the two series diverge enough in this
  sample that the column choice is not moot; C4's stated reason for preferring the contract-denominated
  column has real teeth here.
- **Refuted if:** `n_finite >= 500` AND `corr_24h > 0.95` — the two RoC series move in near-lockstep in
  this sample; price moved too little relative to OI over 24h windows for the USD-denomination
  contamination to matter here, and the column choice is moot for this specific test design (it does
  not retroactively undo the already-logged artifact on the USD column's *level* correlation with
  trailing return — that finding stands regardless — it only says the RoC-level distinction barely
  bites in this sample).
- **Inconclusive if:** `n_finite < 500` — too few paired, finite 24h-RoC observations survive the
  zero-level nulling (and ordinary NaN coverage on either column) to trust a correlation estimate.
  (500 is the same floor `SUBCLAIMS.md`'s own C2.5 row uses for "too low to be a real test.")

No other threshold, number, or escape hatch is available after the code runs.
