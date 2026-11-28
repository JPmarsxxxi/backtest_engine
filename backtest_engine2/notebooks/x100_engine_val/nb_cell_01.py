# =================================================================================================
# x100 CELL 1 — SETUP + DATA LOAD.   Engine re-validation of the x099 spec, TRAIN -> VAL.
#
# Runs the FROZEN specification in notebooks/x099_prob_ev_btc/SPEC.md through backtest/ rather than
# the hand-rolled loops. VAL crossing pre-registered in x099_prob_ev_btc/SPLITS.md on 2026-09-06
# with the pass condition written BEFORE this run.
#
# WHAT THE PRICE COLUMN IS  (PROTOCOL.md §6 data-hygiene rule — required in the data cell):
#   Binance BTCUSDT hourly CLOSE = the last TRADE PRINT of each hour on Binance spot. Not a quote,
#   not a mid, not indicative. Knowable at the close of that hour.
#   We use it as a PROXY for the FTMO CFD mid and charge FTMO's spread separately as a cost. Arc
#   #044/#064 measured the two venues tracking within ~2 bp ON A CORRECTED CLOCK (gap sd 16.08 ->
#   1.99 bp) — that is a measurement on other data, not a guarantee here. Flagged, not resolved.
#
# DECISIONS TAKEN (user, 2026-09-06):
#   1(a) ONE price source for the whole span — binance_hourly.parquet (2019-01 -> 2026-05) covers
#        TRAIN and VAL. The 1-minute archive has an 883-day hole from 2023-03-20 and could not span
#        the boundary; a source seam at the split being tested is the worst place for one.
#        Consequence, stated: TRAIN numbers will differ slightly from the x099 notebook, which used
#        btc_30m / 1-minute closes.
#   2(a) THE STAMP FIX AND THE DECISION LAG ARE SEPARATE THINGS.
#        stamp  +1 five-minute bar, applied here in data prep — the archive dates each reading
#               5 min BEFORE Binance publishes it (verified against the live API 2026-09-06:
#               pq[00:00] = api[00:05]; publish lag ~2.7 min). This is a data CORRECTION.
#        lag    FieldSpec(lag=1) on the feature — one HOURLY bar, the PIT decision lag, enforced by
#               the engine where a reviewer can see it rather than buried in the feature.
#   3(a) NO VOLUME. The strategy does not use it; LiquidityCap and MarketImpact both require it
#        (skills/01-data.md §1.1). A single CFD with a fixed dollar spread has no meaningful ADV
#        constraint. Consequence: stage 3 runs CompositeCostModel with NO LiquidityCap — flagged
#        again there for an explicit overrule.
#
# EMBARGO: SPLITS.md declares 2023-03-20 -> 2023-03-24 unused. Dropped from the panel so no bar
# straddles the boundary and no rolling window spans it uninterrupted.
#
# Engine API: DataPanel(prices, volume, features, universe, specs, check_outliers,
#   outlier_mad_threshold)  source: backtest/data/panel.py:73-82
#   FieldSpec(lag, missing, max_staleness, fill_value)  source: backtest/data/panel.py:13-25
#   validation: DatetimeIndex, monotonic, no duplicates; features must match prices' index AND
#   columns exactly  source: backtest/data/panel.py:103-122
# =================================================================================================
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r"C:\Users\User\backtest_engine")
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
from backtest.data import DataPanel, FieldSpec
from cellplot import cellplot, PAL, GRAY, setup

setup()
import matplotlib.pyplot as plt

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
ASSET = "BTCUSD"
T0, T1 = pd.Timestamp("2020-09-01", tz="UTC"), pd.Timestamp("2023-11-30 23:00", tz="UTC")
TRAIN_END = pd.Timestamp("2023-03-19 23:00", tz="UTC")
EMB0, EMB1 = pd.Timestamp("2023-03-20", tz="UTC"), pd.Timestamp("2023-03-24 23:59", tz="UTC")
VAL0 = pd.Timestamp("2023-03-25", tz="UTC")

# --- prices: ONE source across the whole span ------------------------------------------------------
h = pd.read_parquet(os.path.join(DATA, "binance_hourly.parquet"))
h = h[h.symbol == "BTCUSDT"].set_index("open_time").sort_index()
h = h[~h.index.duplicated(keep="last")]
close = h["close"].loc[T0:T1].astype(float)
close = close.asfreq("1h") if close.index.freq is None else close
close = close.dropna()

# --- feature: stamp-corrected ratio -> 7-day z-score ------------------------------------------------
mt = pd.read_parquet(os.path.join(DATA, "btcusdt_metrics_5m.parquet"),
                     columns=["create_time", "count_long_short_ratio"])
mt = mt.set_index(pd.to_datetime(mt["create_time"], utc=True)).sort_index()
ratio5 = mt["count_long_short_ratio"].shift(1)              # <-- STAMP FIX (+5 min), not a lag
ratio_h = ratio5.resample("1h").last().reindex(close.index)
W7 = 7 * 24
z7 = (ratio_h - ratio_h.rolling(W7, min_periods=W7 // 2).mean()) / \
     ratio_h.rolling(W7, min_periods=W7 // 2).std()

# --- spread as a PANEL FEATURE — ONE source of truth ------------------------------------------------
# Restructured (user, 2026-09-06). Previously cell 2 assumed plain $1.00/price while cell 3 charged
# $1.00/price x widening; the reconciliation showed up to 0.83 bp of disagreement in the widening
# tail. Now both the STRATEGY (its entry threshold) and the ENGINE (RealizedSpread(field="half_bp"))
# read this one frame, so the bill the strategy decides against IS the bill it pays.
#   FTMO LEVEL   fixed $1.00 -> 0.5*1.00/price*1e4 bp per leg
#   x SHAPE      measured Binance half-spread / its median (real quotes, used only for its SHAPE)
SPREAD_USD = 1.00
_hs = pd.read_parquet(os.path.join(DATA, "btc_hist_halfspread_hourly.parquet"))["half_bp"]
_hs = _hs.reindex(_hs.index.union(close.index)).ffill().reindex(close.index)
SHAPE = (_hs / float(_hs.median())).clip(0.2, 12.0).ffill().fillna(1.0)
half_bp = (0.5 * SPREAD_USD / close * 1e4) * SHAPE

# --- drop the declared embargo ----------------------------------------------------------------------
keep = ~((close.index >= EMB0) & (close.index <= EMB1))
close, z7, ratio_h, half_bp, SHAPE = (close[keep], z7[keep], ratio_h[keep],
                                      half_bp[keep], SHAPE[keep])

prices = close.to_frame(ASSET)
feat_z = z7.to_frame(ASSET)
feat_sp = half_bp.to_frame(ASSET)

assert isinstance(prices.index, pd.DatetimeIndex)
assert prices.index.is_monotonic_increasing and not prices.index.has_duplicates
assert prices.index.equals(feat_z.index) and list(prices.columns) == list(feat_z.columns)
assert prices.index.equals(feat_sp.index) and list(prices.columns) == list(feat_sp.columns)

panel = DataPanel(
    prices=prices,
    features={"retail_z": feat_z, "half_bp": feat_sp},
    specs={"prices": FieldSpec(lag=0),                       # adjusted close, knowable at the bar
           "retail_z": FieldSpec(lag=1),                     # ONE HOURLY BAR of PIT decision lag
           "half_bp": FieldSpec(lag=0)},                     # the quote at t IS knowable at t
    check_outliers=True,
)

# =================================================================================================
is_tr = prices.index <= TRAIN_END
is_va = prices.index >= VAL0
print("=" * 104)
print("PANEL")
print("=" * 104)
print(f"  asset ................ {ASSET}  (Binance BTCUSDT hourly close = last TRADE PRINT)")
print(f"  span ................. {prices.index.min()}  ->  {prices.index.max()}")
print(f"  bars ................. {len(prices):,}")
print(f"  TRAIN bars ........... {is_tr.sum():,}   ({prices.index[is_tr].min().date()}"
      f" -> {prices.index[is_tr].max().date()})")
print(f"  embargo dropped ...... {int((~keep).sum()):,} bars  (2023-03-20 -> 2023-03-24)")
print(f"  VAL bars ............. {is_va.sum():,}   ({prices.index[is_va].min().date()}"
      f" -> {prices.index[is_va].max().date()})")
print(f"  unaccounted bars ..... {len(prices) - is_tr.sum() - is_va.sum()}   (must be 0)")

print(f"\n  price   NaN {int(prices[ASSET].isna().sum()):>6}   "
      f"min {prices[ASSET].min():>10,.1f}   max {prices[ASSET].max():>10,.1f}")
print(f"  ratio   NaN {int(ratio_h.isna().sum()):>6}   "
      f"coverage {100*ratio_h.notna().mean():.2f}% of bars")
print(f"  z7      NaN {int(feat_z[ASSET].isna().sum()):>6}   "
      f"({100*feat_z[ASSET].isna().mean():.2f}% — the 3.5-day rolling warmup)")
print(f"  half_bp NaN {int(feat_sp[ASSET].isna().sum()):>6}   "
      f"median {feat_sp[ASSET].median():.4f} bp/leg -> round trip {2*feat_sp[ASSET].median():.4f} bp")
print(f"  z7      mean {np.nanmean(feat_z[ASSET]):+.4f}  sd {np.nanstd(feat_z[ASSET]):.4f}"
      f"  min {np.nanmin(feat_z[ASSET]):+.2f}  max {np.nanmax(feat_z[ASSET]):+.2f}")

print(f"\n  panel.available_fields() -> {panel.available_fields()}")
print(f"  panel.has_field('retail_z') -> {panel.has_field('retail_z')}")
print(f"  panel.has_field('volume')   -> {panel.has_field('volume')}   (by decision 3(a))")

# --- PIT audit: does FieldSpec(lag=1) actually shift the feature? -----------------------------------
# NOTE: comparing last_valid_index() is NOT a lag test — shift(1) keeps the row at t, it just moves
# the VALUE into it. The only valid check compares the exposed value against the raw series.
_t = prices.index[5000]
_v = panel.as_of(_t)
_fz = _v.feature("retail_z")[ASSET]
_raw = feat_z[ASSET]
_unshifted = np.isclose(_fz.values, _raw.reindex(_fz.index).values, equal_nan=True).sum()
_shifted = np.isclose(_fz.values, _raw.shift(1).reindex(_fz.index).values, equal_nan=True).sum()
print(f"\nPIT AUDIT at t = {_t}")
print(f"    view.prices last bar ......... {_v.prices.index[-1]}   (inclusive of t)")
print(f"    raw z7 at t .................. {_raw.loc[_t]:+.6f}")
print(f"    raw z7 at t-1h ............... {_raw.iloc[4999]:+.6f}")
print(f"    view.feature at t ............ {_fz.loc[_t]:+.6f}")
print(f"    rows matching raw UNSHIFTED .. {_unshifted:>6,} of {len(_fz):,}")
print(f"    rows matching raw.shift(1) ... {_shifted:>6,} of {len(_fz):,}")
assert _shifted == len(_fz), "FieldSpec(lag=1) did not shift the feature on every row"
print(f"    -> lag=1 CONFIRMED on every row. No feature value is visible before its own bar closes.")

# =================================================================================================
fig, ax = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True,
                       gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(prices.index, prices[ASSET], color=PAL[0], lw=1.1)
ax[0].axvspan(prices.index.min(), TRAIN_END, color=PAL[0], alpha=.07)
ax[0].axvspan(VAL0, prices.index.max(), color=PAL[3], alpha=.13)
ax[0].axvline(TRAIN_END, color=GRAY, ls="--", lw=1.4)
ax[0].set_yscale("log")
ax[0].set_ylabel("BTCUSD (log)")
ax[0].set_title("The panel — TRAIN (blue) is spent, VAL (amber) is being opened once\n"
                f"{len(prices):,} hourly bars, one price source, {int((~keep).sum())} embargo bars removed")
ax[0].annotate("TRAIN", xy=(prices.index[len(prices) // 4], prices[ASSET].max() * .75),
               color=GRAY, fontsize=11, weight="bold")
ax[0].annotate("VAL", xy=(VAL0 + pd.Timedelta(days=60), prices[ASSET].max() * .75),
               color=PAL[3], fontsize=11, weight="bold")

ax[1].plot(feat_z.index, feat_z[ASSET], color=PAL[5], lw=0.7)
ax[1].axhline(0, color="#0b0b0b", lw=1.0)
ax[1].axvspan(VAL0, prices.index.max(), color=PAL[3], alpha=.13)
ax[1].axvline(TRAIN_END, color=GRAY, ls="--", lw=1.4)
ax[1].set_ylabel("retail_z  (7d z-score)")
ax[1].set_xlabel("")
ax[1].set_title("The signal: crowd positioning, stamp-corrected +5 min, engine-lagged 1 bar")

fig.tight_layout()
cellplot(fig, 1, "panel")
