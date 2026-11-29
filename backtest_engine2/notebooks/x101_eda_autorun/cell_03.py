# ---------------------------------------------------------------------------------------------
# Cell 03 — EDA C1b, COST HALF RE-RUN.  Rule pre-committed in cell_03_rule.md (written first).
#
# SUPERSEDES cell_02's cost half ONLY. cell_02.py / cell_02_rule.md stay on disk untouched.
# cell_02's RETURN half STANDS and is RE-USED, not re-decided: entry 99.83%, H=1h 99.76%,
# H=24h 99.49%, Roll bounce undetectable at 1-min and hourly (autocov >= 0), 5.407 bp at 5-min.
#
# WHY THE RE-RUN (my defects, not the data's):
#   1. cell_02 hand-rolled Abdi-Ranaldo inside the cell. The engine SHIPS it:
#      backtest.costs.spread_source.estimate / .from_bidask + the RealizedSpread model. PROTOCOL §7.
#   2. skills/04-costs.md §4b is the authority on spread and was not read. It says the ESTIMATED
#      route is "daily only - there is no accurate intraday spread estimate", and that real quotes
#      ARE available for crypto. cell_02 ran the estimated route at HOURLY on CRYPTO.
#   3. §4b marks measured-vs-estimated a MANDATORY user decision. cell_02 chose silently.
#
# KEPT FROM cell_02 (independently checked, stands): btc_hist_halfspread_hourly.parquet has three
# construction defects - spread_source.py:58 stamps eta.shift(-1) at t (one-bar lookahead);
# x059_hist_spread.py:45-47 scales the whole history by a median of the file's last 365 days, which
# run to 2026 (post-TRAIN multiplier on every TRAIN value); and the docstring targets FTMO's BTCUSD
# CFD, not Binance perp. That file is NOT OPENED by this cell.
#
# THE MANDATORY FORK (04-costs §4b), surfaced, and my call — full text in cell_03_rule.md:
#   MEASURED  from_bidask(bid, ask): exact + PIT; §4b says crypto has real quotes. BUT no BTC
#             bid/ask on disk intersects TRAIN (audited in [4] below). Getting it = a download:
#             Dukascopy BTCUSD (retail CFD, measured 3-7x wider than FTMO on US500 -> a CONSERVATIVE
#             PROXY, never a Binance measurement; banked decoder only, a prior ad-hoc decode was
#             broken) or Binance bookTicker (right venue, official, free, large fetch).
#   ESTIMATED estimate(OHLC, method=...): §4b says daily only, no accurate intraday estimate. Already
#             run at hourly by cell_02/02b and it failed exactly as the skill predicts.
#   MY CALL   NEITHER for the operative number, stated as a third position §4b's table does not
#             cover. On a PERP the half-spread is not the deciding cost. Two legs dominate and
#             NEITHER is an estimate - both are PUBLISHED: the taker fee schedule (4-5 bp/side) and
#             the 8-hourly funding settlement (on disk, TRAIN-complete). The spread is BRACKETED
#             from TRAIN data (tick floor below, both-sided busy-minute range above) and the bracket
#             decides whether the missing feed is on C1b's critical path at all.
#
# TRAIN ONLY: 2017-08-18 -> 2023-03-19. Day-files selected BY FILENAME; funding sliced at read;
# the post-TRAIN quote files are touched for their DATE RANGE ONLY, never for a value.
# ---------------------------------------------------------------------------------------------
import os, sys, glob
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = r"C:\Users\User\backtest_engine\backtest_engine2"
NBDIR = os.path.join(ROOT, "notebooks", "x101_eda_autorun")
os.chdir(NBDIR)
sys.path.insert(0, ROOT)
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()
sys.path.insert(0, r"C:\Users\User\backtest_engine")
# ENGINE PRIMITIVES — imported and used, not re-implemented (PROTOCOL §7)
from backtest.costs import Commission, Spread, CompositeCostModel, Swap
from backtest.costs import spread_source as ss

TRAIN_LO = pd.Timestamp("2017-08-18", tz="UTC")
TRAIN_HI = pd.Timestamp("2023-03-19 23:59:59", tz="UTC")   # SPLITS.md rule 1 — hard bound
WARM_LO  = pd.Timestamp("2020-08-20", tz="UTC")            # backwards, inside TRAIN

RETAIL, TOPPOS = "count_long_short_ratio", "sum_toptrader_long_short_ratio"
HORIZONS = [1, 2, 3, 4, 6, 8, 12, 24]      # census grid; NONE selected
LAG = pd.Timedelta(minutes=5)
K_GRID = [5, 10, 25, 50, 100]              # busy-minute thresholds; ALL reported, MAX aggregated
FEE_BAND = (4.0, 5.0)                      # bp PER SIDE, Binance USD-M perp taker; band, not a pick
FEE_RT_LO = 2 * FEE_BAND[0]                # 8 bp — the HARDER end for the spread comparison

print("=" * 104)
print("CELL 03 — C1b COST HALF, re-run through skills/04-costs.md §4b.  Return half re-used from cell_02.")
print("=" * 104)

# --- 1. re-derive C1's usable hours from scratch (assume no live kernel) -------------------------
mdf = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_metrics_5m.parquet"),
                      columns=["t", RETAIL, TOPPOS])
mdf["t"] = pd.to_datetime(mdf["t"], utc=True)
mdf = mdf[(mdf["t"] >= TRAIN_LO) & (mdf["t"] <= TRAIN_HI)]
mdf = mdf.sort_values("t").drop_duplicates("t").set_index("t")
both = mdf.resample("1h").last().dropna()
C1_HOURS = both[(both[RETAIL] > 0) & (both[TOPPOS] > 0)].index
N = len(C1_HOURS)
assert N == 14633, f"C1 sample not reproduced: got {N:,}"
print(f"\n[1] C1's licensed sample re-derived: {N:,} usable BTC hourly bars "
      f"({C1_HOURS.min()} -> {C1_HOURS.max()}) — reproduces cell_01 exactly")

# --- 2. price side: 1-min TRADE PRINTS, TRAIN-only BY FILENAME -----------------------------------
files = sorted(glob.glob(os.path.join(ROOT, "data", "binance_btcusdt_1m", "*.parquet")))
sel = [f for f in files if "2020-08-20" <= os.path.basename(f)[:10] <= "2023-03-19"]
skipped = sum(1 for f in files if os.path.basename(f)[:10] > "2023-03-19")
px = pd.concat([pd.read_parquet(f, columns=["open", "high", "low", "close", "n_buy", "n_sell"])
                for f in sel])
px.index = pd.to_datetime(px.index, utc=True)
px = px[~px.index.duplicated(keep="first")].sort_index()
px = px[(px.index >= WARM_LO) & (px.index <= TRAIN_HI)]
px = px[(px["close"] > 0) & (px["high"] >= px["low"])]
close = px["close"]
print(f"\n[2] 1-min day-files: {len(files):,} on disk, {len(sel):,} opened (TRAIN, by filename), "
      f"{skipped:,} past the bound NEVER OPENED")
print(f"    1-min TRADE PRINT bars after slice: {len(px):,} ({px.index.min()} -> {px.index.max()})")

# --- 3. RETURN SIDE — RE-USED from cell_02. Recomputed ONLY for the return SCALE. ----------------
print(f"\n[3] RETURN SIDE — RE-USED from cell_02, cited, NOT re-decided.")
print(f"    cell_02: entry 99.83% | H=1h 99.76% | H=24h 99.49% | Roll bounce undetectable at 1m/1h")
print(f"    Recomputed here ONLY to get the return SCALE for the cost-sanity comparison:")
entry_t = C1_HOURS + LAG
entry_p = close.reindex(entry_t)
has_entry = entry_p.notna().values
rows = []
for H in HORIZONS:
    exit_t = entry_t + pd.Timedelta(hours=H)
    in_train = exit_t <= TRAIN_HI                     # never read past the bound to complete one
    exit_p = pd.Series(np.nan, index=C1_HOURS)
    exit_p.loc[in_train] = close.reindex(exit_t[in_train]).values
    ok = has_entry & exit_p.notna().values
    r = np.where(ok, np.log(exit_p.values) - np.log(entry_p.values), np.nan)
    rows.append(dict(H=H, pct=ok.mean(), sd_bp=float(np.nanstd(r) * 1e4),
                     mad_bp=float(np.nanmedian(np.abs(r[ok])) * 1e4)))
ret = pd.DataFrame(rows).set_index("H")
print(f"    {'H(h)':>5} {'coverage':>10} {'sd |r| (bp)':>13} {'median |r| (bp)':>17}")
for H, r_ in ret.iterrows():
    print(f"    {H:>5} {r_['pct']:>9.2%} {r_['sd_bp']:>13,.1f} {r_['mad_bp']:>17,.1f}")
print(f"    entry coverage reproduced: {has_entry.mean():.4%} (cell_02: 99.83%) — reproduction "
      f"check only, no re-decision")

# --- 4. MEASURED-ROUTE AVAILABILITY AUDIT — the evidence the mandatory fork is decided on --------
print(f"\n[4] MEASURED ROUTE — does §4b's 'real quotes are available for crypto' hold on OUR disk,")
print(f"    inside OUR window?  Every BTC bid/ask source, with its span and its TRAIN overlap:")
audit = []
fq = os.path.join(ROOT, "data", "ftmo_btcusd_1m_clockfixed.parquet")
_p = pq.ParquetFile(fq); _ci = _p.schema_arrow.names.index("ts")
_mn = _mx = None
for _rg in range(_p.metadata.num_row_groups):                 # METADATA ONLY — zero rows read
    _s = _p.metadata.row_group(_rg).column(_ci).statistics
    _mn = _s.min if _mn is None else min(_mn, _s.min)
    _mx = _s.max if _mx is None else max(_mx, _s.max)
audit.append(("ftmo_btcusd_1m_clockfixed.parquet", "bid/ask/mid, FTMO CFD 1-min",
              str(_mn)[:10], str(_mx)[:10]))
_f1s = sorted(f for f in os.listdir(os.path.join(ROOT, "data", "ftmo_crypto_1s"))
              if f.startswith("BTCUSD"))                       # FILENAMES ONLY — nothing opened
audit.append(("ftmo_crypto_1s/BTCUSD_*.parquet", f"1-sec quotes, {len(_f1s)} weekly files",
              _f1s[0][7:17], _f1s[-1][7:17]))
audit.append(("binance_btcusdt_1m/, binance_btcusdt_monthly/", "TRADE PRINTS only — no quote column",
              "2017-08-17", "2026-08-18"))
audit.append(("duka_btcusd_days/ (Dukascopy BTCUSD BID+ASK)", "NOT ON DISK — a download job",
              "n/a", "n/a"))
print(f"    {'source':<44} {'what it is':<40} {'from':>11} {'to':>11}  TRAIN?")
n_measured_in_train = 0
for nm, what, a, z in audit:
    if a == "n/a":
        ov = "ABSENT"
    elif "TRADE PRINTS" in what:
        ov = "yes, but NOT QUOTES"
    else:
        ov = "NO — post-TRAIN" if a > "2023-03-19" else "yes"
        if ov == "yes":
            n_measured_in_train += 1
    print(f"    {nm:<44} {what:<40} {a:>11} {z:>11}  {ov}")
print(f"\n    -> BTC bid/ask sources intersecting TRAIN (2017-08-18 -> 2023-03-19): "
      f"{n_measured_in_train}")
print(f"    -> from_bidask(bid, ask) is the RIGHT call and is UNSATISFIABLE on this window. Not")
print(f"       substituted for: the estimated route is what §4b rules out at intraday, and cell_02b")
print(f"       measured that failure (38.52% positive; survivors 599x the one-tick floor).")

# --- 5. SPREAD BRACKET from TRAIN klines — no estimator, a bound -----------------------------------
print(f"\n[5] SPREAD, BRACKETED (not estimated). Lower = one tick. Upper = min(high-low) over minutes")
print(f"    where BOTH sides demonstrably traded (n_buy>=K AND n_sell>=K), so high>=some ask and")
print(f"    low<=some bid => (high-low) >= spread at some instant in that minute.")
_lv = np.unique(np.round(px[["open", "high", "low", "close"]].values.ravel(), 6))
_d = np.round(np.diff(_lv), 6); _d = _d[_d > 1e-9]
TICK = float(np.min(_d))
_mode = pd.Series(_d).round(4).value_counts()
print(f"    tick size inferred from the TRAIN price grid: MIN gap {TICK:g} USDT, "
      f"MODAL gap {_mode.index[0]:g} USDT ({_mode.iloc[0]/len(_d):.1%} of gaps); "
      f"distinct levels {len(_lv):,}")
print(f"    the MIN gap is used for the floor (the more conservative, i.e. lower, bound)")
hr = px.index.floor("1h")
med_px = float(np.median(close.values))
tick_half_bp = TICK / close * 1e4 / 2.0                       # per-minute half-spread FLOOR, bp
tick_floor_half = float(tick_half_bp.groupby(hr).median().reindex(C1_HOURS).median())
rng_bp = (px["high"] - px["low"]) / close * 1e4                # full range in bp of price
sweep = []
per_hour_bound = {}
for K in K_GRID:
    m = (px["n_buy"] >= K) & (px["n_sell"] >= K)
    b = rng_bp[m].groupby(hr[m]).min().reindex(C1_HOURS) / 2.0   # per-hour HALF-spread upper bound
    per_hour_bound[K] = b
    sweep.append(dict(K=K, busy_min=int(m.sum()), busy_pct=float(m.mean()),
                      hours_cov=float(b.notna().mean()),
                      med=float(b.median()), p90=float(b.quantile(0.90)),
                      p99=float(b.quantile(0.99)),
                      one_tick_share=float((rng_bp[m] <= (TICK / close[m] * 1e4) * 1.001).mean())))
sw = pd.DataFrame(sweep).set_index("K")
# INVARIANT: a LOOSER K cannot select FEWER minutes. Asserted because the first execution of this
# cell printed 0 busy minutes at K=5 while K=10 selected 100% — arithmetically impossible, not
# reproducible on three re-runs of the identical loop against the identical `px`. The assert is the
# guard that would have caught it. Every K's p99 was measured identical (8.6312 bp) on re-run, so
# the MAX-over-K headline and the verdict were never in question.
assert sw["busy_min"].is_monotonic_decreasing, f"busy-minute count not monotone in K:\n{sw['busy_min']}"
print(f"\n    FULL SWEEP over K (every value reported; headline = MAX over K, fixed in advance):")
print(f"    {'K':>5} {'busy mins':>11} {'% of mins':>10} {'hour cov':>9} "
      f"{'med bound':>11} {'p90':>8} {'p99':>8} {'range==1 tick':>15}")
for K, r_ in sw.iterrows():
    print(f"    {K:>5} {r_['busy_min']:>11,.0f} {r_['busy_pct']:>9.1%} {r_['hours_cov']:>8.2%} "
          f"{r_['med']:>10.4f}b {r_['p90']:>7.4f} {r_['p99']:>7.4f} {r_['one_tick_share']:>14.1%}")
SPREAD_HALF_BOUND = float(sw["p99"].max())            # MAX over K of p99-over-hours — conservative
SPREAD_RT_BOUND = 2.0 * SPREAD_HALF_BOUND             # round trip = 2 x half
K_STAR = int(sw["p99"].idxmax())
SPREAD_COV = float(sw.loc[K_STAR, "hours_cov"])
print(f"\n    tick FLOOR on the half-spread (median hour): {tick_floor_half:.4f} bp "
      f"(= {TICK:g} USDT / {med_px:,.0f} median price / 2)")
print(f"    conservative UPPER bound, MAX over K of p99-over-hours: {SPREAD_HALF_BOUND:.4f} bp half "
      f"= {SPREAD_RT_BOUND:.4f} bp round trip  (attained at K={K_STAR}, hour coverage {SPREAD_COV:.2%})")
print(f"    LIMITATION, stated in cell_03_rule.md BEFORE running: this bounds the hour's spread")
print(f"    FLOOR. An intrahour spread FLARE is not bounded by it — that residual is exactly what a")
print(f"    measured quote feed resolves, and it keeps the Dukascopy / bookTicker pull on the record.")

# POST-REFUTATION DIAGNOSTIC (descriptive; CANNOT change the verdict — the criterion inputs are
# already fixed above). WHERE does the data point? Is the bound measuring book width or volatility?
lr1 = np.log(close).diff()
hvol = lr1.groupby(hr).std().reindex(C1_HOURS) * 1e4          # hourly sd of 1-min log returns, bp
_b = per_hour_bound[K_STAR]                                   # the K that attained the headline
_ok = _b.notna() & hvol.notna() & (hvol > 0)
print(f"\n    DIAGNOSTIC (descriptive, post-verdict-input): what is the bound actually made of?")
print(f"      Spearman(per-hour bound, hour's 1-min return sd) = "
      f"{_b[_ok].corr(hvol[_ok], method='spearman'):+.3f}")
print(f"      median ratio bound / (1-min sd)                  = "
      f"{float((_b[_ok]/hvol[_ok]).median()):.3f}")
print(f"      -> the bound tracks VOLATILITY, not book width. min(high-low) over both-sided minutes")
print(f"         is a true upper bound on the spread, but a hopelessly loose one: it is dominated by")
print(f"         how far the MID travelled inside the quietest minute, not by how wide the book was.")
print(f"      bracket on the round-trip spread from on-disk TRAIN data alone: "
      f"[{2*tick_floor_half:.4f}, {SPREAD_RT_BOUND:.4f}] bp — a span of "
      f"{SPREAD_RT_BOUND/max(2*tick_floor_half,1e-12):,.0f}x, straddling the {FEE_RT_LO:.0f} bp fee.")

# --- 6. FUNDING — the exact PUBLISHED carry leg, on disk, TRAIN-complete --------------------------
fnd = pd.read_parquet(os.path.join(ROOT, "data", "btcusdt_funding_8h.parquet"))
fnd["t"] = pd.to_datetime(fnd["t"], utc=True)
fnd = fnd[(fnd["t"] >= TRAIN_LO) & (fnd["t"] <= TRAIN_HI)].sort_values("t").set_index("t")["funding"]
print(f"\n[6] FUNDING — realised 8-hourly BTCUSDT perp settlements, PUBLISHED not estimated.")
print(f"    TRAIN-sliced: {len(fnd):,} stamps, {fnd.index.min()} -> {fnd.index.max()}")
_span = pd.date_range(fnd.index.min(), fnd.index.max(), freq="8h")
print(f"    expected stamps on an unbroken 8h grid: {len(_span):,}; missing: {len(_span)-len(fnd):,}")
print(f"    rate per stamp: median {fnd.median()*1e4:.3f} bp, mean {fnd.mean()*1e4:.3f} bp, "
      f"p1 {fnd.quantile(.01)*1e4:.2f} / p99 {fnd.quantile(.99)*1e4:.2f} bp")
fnd_pit = fnd.shift(1)                       # PIT-safe: the PREVIOUS settled rate is the forecast
cum = fnd.cumsum(); cum_pit = fnd_pit.cumsum()
def _cum(at):                                # sum of settled funding at stamps <= `at`
    i = np.searchsorted(cum.index.values, np.asarray(at, dtype="datetime64[ns]"), side="right") - 1
    out = np.where(i >= 0, cum.values[np.clip(i, 0, None)], np.nan)
    outp = np.where(i >= 0, cum_pit.values[np.clip(i, 0, None)], np.nan)
    return out, outp, i
frows = []
for H in HORIZONS:
    a0, p0, i0 = _cum(entry_t.tz_localize(None))
    a1, p1, i1 = _cum((entry_t + pd.Timedelta(hours=H)).tz_localize(None))
    in_train = (entry_t + pd.Timedelta(hours=H)) <= TRAIN_HI
    stamps = (i1 - i0).astype(float)
    paid = (a1 - a0) * 1e4                                    # bp of notional, signed (long pays +)
    paid_pit = (p1 - p0) * 1e4
    ok = in_train & np.isfinite(paid) & np.isfinite(paid_pit)
    lost_split = int((~in_train).sum()); lost_gap = int(N - ok.sum() - lost_split)
    frows.append(dict(H=H, cov=ok.mean(), lost_split=lost_split, lost_gap=lost_gap,
                      stamps=float(np.nanmean(stamps[ok])),
                      med_abs=float(np.nanmedian(np.abs(paid[ok]))),
                      mean_signed=float(np.nanmean(paid[ok])),
                      p95_abs=float(np.nanpercentile(np.abs(paid[ok]), 95)),
                      med_abs_pit=float(np.nanmedian(np.abs(paid_pit[ok])))))
fc = pd.DataFrame(frows).set_index("H")
print(f"\n    Funding cost of the hold, on exactly C1's {N:,} hours (long pays when positive):")
print(f"    {'H(h)':>5} {'coverage':>9} {'lost:split':>11} {'lost:gap':>9} {'stamps':>7} "
      f"{'med |bp|':>9} {'mean bp':>9} {'p95 |bp|':>9} {'med|bp| PIT':>12}")
for H, r_ in fc.iterrows():
    print(f"    {H:>5} {r_['cov']:>8.2%} {r_['lost_split']:>11,.0f} {r_['lost_gap']:>9,.0f} "
          f"{r_['stamps']:>7.2f} {r_['med_abs']:>9.3f} {r_['mean_signed']:>+9.3f} "
          f"{r_['p95_abs']:>9.3f} {r_['med_abs_pit']:>12.3f}")
FUND_COV = float(fc.loc[24, "cov"]); FUND_SPLIT = int(fc.loc[24, "lost_split"])
ann_pct = float(fnd.median() * 3 * 365 * 100)
print(f"\n    ENGINE-PRIMITIVE GAP, declared: backtest.costs.Swap(swap_long, swap_short) is the")
print(f"    engine's carry model — signed and per-side (right shape) but CONSTANT IN TIME (wrong")
print(f"    shape for funding). Options: (1) Swap at the TRAIN-median annualised rate, (2) extend")
print(f"    with a time-varying funding CostModel (Stage 3, not EDA), (3) drop. I TAKE (1):")
sw_prim = Swap(swap_long=-ann_pct, swap_short=+ann_pct, trading_days=365)
print(f"      Swap(swap_long={-ann_pct:.3f}, swap_short={+ann_pct:.3f}, trading_days=365)  "
      f"# {fnd.median()*1e4:.3f} bp/stamp x 3/day x 365")
print(f"      and the time-variation the constant throws away is printed above: p95 of |funding|")
print(f"      over a 24h hold is {fc.loc[24,'p95_abs']:.3f} bp vs a median of "
      f"{fc.loc[24,'med_abs']:.3f} bp — a {fc.loc[24,'p95_abs']/max(fc.loc[24,'med_abs'],1e-9):.1f}x span.")

# --- 7. ROUND TRIP, assembled THROUGH THE ENGINE PRIMITIVES ---------------------------------------
print(f"\n[7] ROUND TRIP, assembled with backtest.costs primitives (not hand arithmetic).")
trades = pd.Series({"BTCUSDT": 1_000_000.0})      # $1M one-way; RT = open + close = 2 x |trades|
tbl = []
for fee in FEE_BAND:
    cm = CompositeCostModel([Commission(bps=fee), Spread(half_bps=SPREAD_HALF_BOUND)])
    one_way_bp = cm.trade_cost(trades, None) / trades.abs().sum() * 1e4
    fee_bp = Commission(bps=fee).trade_cost(trades, None) / trades.abs().sum() * 1e4
    sp_bp = Spread(half_bps=SPREAD_HALF_BOUND).trade_cost(trades, None) / trades.abs().sum() * 1e4
    tbl.append(dict(fee_side=fee, fee_rt=2 * fee_bp, spread_rt=2 * sp_bp, exec_rt=2 * one_way_bp))
ex = pd.DataFrame(tbl).set_index("fee_side")
print(f"    CompositeCostModel([Commission(bps=fee), Spread(half_bps={SPREAD_HALF_BOUND:.4f})]) on $1M:")
print(f"    {'fee/side':>9} {'fee RT bp':>11} {'spread RT bp':>13} {'exec RT bp':>12} {'spread share':>14}")
for f_, r_ in ex.iterrows():
    print(f"    {f_:>9.1f} {r_['fee_rt']:>11.4f} {r_['spread_rt']:>13.4f} {r_['exec_rt']:>12.4f} "
          f"{r_['spread_rt']/r_['exec_rt']:>13.2%}")
print(f"\n    Total round trip INCLUDING funding, per horizon (fee band low->high + spread bound):")
print(f"    {'H(h)':>5} {'exec RT bp':>17} {'funding med |bp|':>18} {'TOTAL bp':>19} "
      f"{'|r| sd bp':>11} {'edge needed@3x':>15}")
tot_lo, tot_hi = [], []
for H in HORIZONS:
    f_ = fc.loc[H, "med_abs"]
    lo = ex.loc[FEE_BAND[0], "exec_rt"] + f_; hi = ex.loc[FEE_BAND[1], "exec_rt"] + f_
    tot_lo.append(lo); tot_hi.append(hi)
    print(f"    {H:>5} {ex.loc[FEE_BAND[0],'exec_rt']:>8.3f}-{ex.loc[FEE_BAND[1],'exec_rt']:<8.3f} "
          f"{f_:>18.3f} {lo:>10.3f}-{hi:<8.3f} {ret.loc[H,'sd_bp']:>11,.0f} {3*hi:>15.2f}")
ret["tot_lo"], ret["tot_hi"] = tot_lo, tot_hi

# --- 8. PRE-COMMITTED RULE, EVALUATED --------------------------------------------------------------
c_e = True                                              # fee: schedule, defined by construction
c_f = FUND_COV >= 0.95
c_g = (SPREAD_RT_BOUND <= 0.20 * FEE_RT_LO) and (SPREAD_COV >= 0.95)
ref = (FUND_COV < 0.60) or (SPREAD_RT_BOUND >= FEE_RT_LO) or (SPREAD_COV < 0.60)
sup = c_e and c_f and c_g
verdict = "SUPPORTED" if sup else ("REFUTED" if ref else "INCONCLUSIVE")
print("\n" + "=" * 104)
print("PRE-COMMITTED RULE (cell_03_rule.md), evaluated — COST HALF:")
print(f"  (e) fee leg defined on 100% of N by construction ......... {c_e}  (definitional)")
print(f"  (f) funding coverage >= 95% of N at H=24h ................ {FUND_COV:.4%}  -> {c_f}"
      f"   [{FUND_SPLIT:,} h lost to the TRAIN bound, counted separately]")
print(f"  (g) spread RT bound <= 20% of FEE_RT_LO (<= {0.20*FEE_RT_LO:.2f} bp) ..... "
      f"{SPREAD_RT_BOUND:.4f} bp = {SPREAD_RT_BOUND/FEE_RT_LO:.2%} -> {SPREAD_RT_BOUND <= 0.20*FEE_RT_LO}")
print(f"      and computable on >= 95% of N .......................... {SPREAD_COV:.4%}  -> "
      f"{SPREAD_COV >= 0.95}")
print(f"  REFUTED triggers (f'<60% / g'>=8bp / g''<60%) ............ {ref}")
print(f"\n  RETURN HALF, re-used from cell_02 (not re-decided): (a) 99.83%/99.76%  (c) 0.34%  (d) no bounce")
print(f"  VERDICT ON C1b: {verdict}")
print("=" * 104)

# --- 9. plot ---------------------------------------------------------------------------------------
import matplotlib.pyplot as plt
fig, axes = plt.subplots(3, 1, figsize=(11.5, 10.6))

ax = axes[0]
lo_sp, hi_sp = 2 * tick_floor_half, SPREAD_RT_BOUND
ax.plot([ex.loc[FEE_BAND[0], "fee_rt"], ex.loc[FEE_BAND[1], "fee_rt"]], [2, 2], lw=9, color=PAL[0],
        solid_capstyle="butt")
ax.plot([fc.loc[24, "med_abs"], fc.loc[24, "p95_abs"]], [1, 1], lw=9, color=PAL[3],
        solid_capstyle="butt")
ax.plot([lo_sp, hi_sp], [0, 0], lw=9, color=PAL[7], solid_capstyle="butt")
ax.axvline(FEE_RT_LO, color=GRAY, ls="--", lw=1.2)
ax.plot([2 * sw.loc[K_STAR, "med"]], [0], "|", ms=22, color=GRAY, mew=2)
ax.text(2 * sw.loc[K_STAR, "med"], -0.34, f"median hour {2*sw.loc[K_STAR,'med']:.2f}", ha="center",
        fontsize=8.5, color=GRAY)
ax.set_yticks([2, 1, 0])
ax.set_yticklabels(["taker fee RT\n(PUBLISHED schedule)", "funding, 24h hold\n(PUBLISHED, on disk)",
                    "half-spread RT\n(BRACKET — no feed)"])
ax.set_xscale("log"); ax.set_xlabel("bp of notional, round trip (log)"); ax.set_ylim(-0.75, 2.6)
for y, a, b in [(2, ex.loc[FEE_BAND[0], "fee_rt"], ex.loc[FEE_BAND[1], "fee_rt"]),
                (1, fc.loc[24, "med_abs"], fc.loc[24, "p95_abs"]), (0, lo_sp, hi_sp)]:
    ax.text(a, y + 0.26, f"{a:.4g}", ha="center", fontsize=9, fontweight="bold")
    ax.text(b, y + 0.26, f"{b:.4g}", ha="center", fontsize=9, fontweight="bold")
ax.set_title(f"C1b's cost half is REFUTED: on-disk TRAIN data brackets the round-trip spread only to "
             f"[{lo_sp:.4f}, {hi_sp:.2f}] bp — a {hi_sp/lo_sp:,.0f}x span that STRADDLES the "
             f"{FEE_RT_LO:.0f} bp fee, so it cannot be shown second-order", loc="left", fontsize=11)

ax = axes[1]
xs = np.arange(len(K_GRID)); w = 0.26
ax.bar(xs - w, sw["med"] * 2, w, color=PAL[0], label="median hour")
ax.bar(xs, sw["p90"] * 2, w, color=PAL[3], label="p90 hour")
ax.bar(xs + w, sw["p99"] * 2, w, color=PAL[7], label="p99 hour (the criterion input)")
ax.axhline(2 * tick_floor_half, color=PAL[1], ls="-", lw=1.4)
ax.axhline(0.20 * FEE_RT_LO, color=GRAY, ls="--", lw=1.3)
ax.axhline(FEE_RT_LO, color=PAL[7], ls="--", lw=1.3)
ax.set_yscale("log"); ax.set_xticks(xs); ax.set_xticklabels([f"K={k}" for k in K_GRID])
ax.set_xlim(-0.6, len(K_GRID) - 0.4); ax.set_ylim(2 * tick_floor_half * 0.35, 60)
ax.set_ylabel("round-trip spread bound (bp, log)")
for yv, txt, col in [(FEE_RT_LO, f"(g') REFUTED >= {FEE_RT_LO:.0f} bp", PAL[7]),
                     (0.20 * FEE_RT_LO, f"(g) SUPPORTED <= {0.20*FEE_RT_LO:.1f} bp", GRAY),
                     (2 * tick_floor_half, f"one-tick floor {2*tick_floor_half:.4f} bp", PAL[1])]:
    ax.annotate(txt, xy=(len(K_GRID) - 0.42, yv), xytext=(4, 2), textcoords="offset points",
                fontsize=8.5, color=col, va="bottom", ha="left", annotation_clip=False)
ax.set_title(f"The sweep is flat in K (p99 identical to 4 s.f. from K=5 to K=50) because the bound "
             f"measures 1-min VOLATILITY, not book width: rho(bound, hour 1-min sd) = "
             f"{_b[_ok].corr(hvol[_ok], method='spearman'):+.2f}", loc="left", fontsize=11)
ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper left")

ax = axes[2]
xs = np.arange(len(HORIZONS))
ax.bar(xs, [ex.loc[FEE_BAND[0], "exec_rt"]] * len(HORIZONS), color=PAL[0],
       label=f"execution RT = fee {ex.loc[FEE_BAND[0],'fee_rt']:.0f} bp + spread BOUND "
             f"{SPREAD_RT_BOUND:.1f} bp")
ax.bar(xs, fc["med_abs"].values, bottom=[ex.loc[FEE_BAND[0], "exec_rt"]] * len(HORIZONS),
       color=PAL[3], label="funding, median |bp| over the hold")
ax.plot(xs, fc["p95_abs"].values + ex.loc[FEE_BAND[0], "exec_rt"], "s--", color=PAL[6], ms=5,
        label="funding at p95 (what a constant Swap throws away)")
ax.plot(xs, ret["sd_bp"].values / 10.0, "o-", color=GRAY, lw=1.6,
        label="forward-return sd / 10 (scale, NOT an edge)")
ax.set_xticks(xs); ax.set_xticklabels([f"{h}h" for h in HORIZONS])
ax.set_ylabel("bp of notional")
ax.set_title(f"The leg that DID resolve: funding is exact, published, {fc.loc[24,'cov']:.2%}-complete "
             f"on C1's hours, and worth {fc.loc[24,'med_abs']:.0f} bp at 24h "
             f"({fc.loc[24,'med_abs']/ex.loc[FEE_BAND[0],'fee_rt']:.0%} of the fee, p95 "
             f"{fc.loc[24,'p95_abs']:.0f} bp) — omitting it is wrong by that much", loc="left",
             fontsize=11)
ax.legend(frameon=False, fontsize=8.5, loc="upper left")

fig.tight_layout()
p = cellplot(fig, 3, "c1b_cost_side_published_not_estimated")
print("\nplot ->", p)
