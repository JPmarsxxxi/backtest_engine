# =================================================================================================
# x048 CELL 9 — ENGINE STAGE 1: SETUP + DATA LOAD
#
# Builds the DataPanel for the causal, PIT-safe BTC VWAP-reversal strategy validated in EDA cells
# 1-8: long-only, 4h formation/hold, rolling-90d 1st-percentile threshold.
#
# WHAT THE PRICE COLUMN IS (PROTOCOL.md section 6 data-hygiene rule):
#   Binance BTCUSDT PERPETUAL futures, 5-minute close = last TRADE PRINT of the bar (not a quote,
#   not FTMO's mid). Used as a PROXY for the FTMO CFD mid; FTMO's real cost (commission + measured
#   spread + swap) is charged separately in Stage 3 -- same convention as x100_engine_val cell 1.
#
# FEATURES:
#   dist       (close - rolling_4h_VWAP) / close                          FieldSpec(lag=1)
#   thresh_lo  rolling 90-day (25,920 bar) 1st-percentile of dist         FieldSpec(lag=1)
#   Both lagged 1 bar as the PIT decision lag (x100 precedent: retail_z got lag=1) -- the strategy
#   acts on the previous bar's fully-realized signal, not the bar that just closed.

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
FB = 48          # 4h formation/hold, 5m bars
THRESH_W = 90 * 288  # 90 days

raw = pd.read_parquet(os.path.join(DATA, "binance_btcusdtperp_5m.parquet"))
raw["dt"] = pd.to_datetime(raw["open_time"], unit="ms", utc=True)
raw = raw.set_index("dt").sort_index()
close = raw["close"].astype(float)
vol = raw["volume"].astype(float)

pv = close * vol
vwap = pv.rolling(FB).sum() / vol.rolling(FB).sum()
dist = (close - vwap) / close
thresh_lo = dist.rolling(THRESH_W, min_periods=THRESH_W // 2).quantile(0.01)

prices = close.to_frame(ASSET)
feat_dist = dist.to_frame(ASSET)
feat_thresh = thresh_lo.to_frame(ASSET)

assert isinstance(prices.index, pd.DatetimeIndex)
assert prices.index.is_monotonic_increasing and not prices.index.has_duplicates
assert prices.index.equals(feat_dist.index) and list(prices.columns) == list(feat_dist.columns)
assert prices.index.equals(feat_thresh.index) and list(prices.columns) == list(feat_thresh.columns)

panel = DataPanel(
    prices=prices,
    features={"dist": feat_dist, "thresh_lo": feat_thresh},
    specs={"prices": FieldSpec(lag=0),
           "dist": FieldSpec(lag=1),
           "thresh_lo": FieldSpec(lag=1)},
    check_outliers=True,
)

print("=" * 100)
print("PANEL")
print("=" * 100)
print(f"  asset ................ {ASSET}  (Binance BTCUSDT-perp 5m close = last TRADE PRINT)")
print(f"  span ................. {prices.index.min()}  ->  {prices.index.max()}")
print(f"  bars ................. {len(prices):,}")
print(f"  dist warmup NaN ...... {int(feat_dist[ASSET].isna().sum())}  (expected {FB - 1})")
print(f"  thresh_lo warmup NaN . {int(feat_thresh[ASSET].isna().sum())}  (expected ~{THRESH_W // 2})")
print(f"\n  dist   mean {np.nanmean(feat_dist[ASSET]):+.5f}  sd {np.nanstd(feat_dist[ASSET]):.5f}")
print(f"  thresh_lo mean {np.nanmean(feat_thresh[ASSET]):+.5f}  (this is the 1st-pctile cutoff, should sit well below dist's mean)")
print(f"\n  panel.available_fields() -> {panel.available_fields()}")

# --- PIT audit: does FieldSpec(lag=1) actually shift the feature? ---------------------------------
_t = prices.index[50000]
_v = panel.as_of(_t)
_fd = _v.feature("dist")[ASSET]
_raw = feat_dist[ASSET]
_unshifted = np.isclose(_fd.values, _raw.reindex(_fd.index).values, equal_nan=True).sum()
_shifted = np.isclose(_fd.values, _raw.shift(1).reindex(_fd.index).values, equal_nan=True).sum()
print(f"\nPIT AUDIT at t = {_t}")
print(f"    view.prices last bar ......... {_v.prices.index[-1]}   (inclusive of t)")
print(f"    raw dist at t ................ {_raw.loc[_t]:+.6f}")
print(f"    raw dist at t-1bar ........... {_raw.iloc[49999]:+.6f}")
print(f"    view.feature('dist') at t .... {_fd.loc[_t]:+.6f}")
print(f"    rows matching raw UNSHIFTED .. {_unshifted:>6,} of {len(_fd):,}")
print(f"    rows matching raw.shift(1) ... {_shifted:>6,} of {len(_fd):,}")
assert _shifted == len(_fd), "FieldSpec(lag=1) did not shift the feature on every row"
print("    -> lag=1 CONFIRMED on every row.")

# =================================================================================================
fig, ax = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(prices.index, prices[ASSET], color=PAL[0], lw=1.0)
ax[0].set_yscale("log")
ax[0].set_ylabel("BTCUSD (log)")
ax[0].set_title(f"x048 engine panel — {len(prices):,} bars, {prices.index.min().date()} to {prices.index.max().date()}")

ax[1].plot(feat_dist.index, feat_dist[ASSET], color=PAL[5], lw=0.5, label="dist (raw, unlagged)")
ax[1].plot(feat_thresh.index, feat_thresh[ASSET], color=PAL[7], lw=1.2, label="thresh_lo (rolling 90d 1%ile)")
ax[1].axhline(0, color="#0b0b0b", lw=0.8)
ax[1].set_ylabel("distance from 4h VWAP")
ax[1].legend(loc="lower left", fontsize=8)
ax[1].set_title("Signal vs its causal entry threshold (long fires when dist crosses below thresh_lo)")

fig.tight_layout()
cellplot(fig, 9, "engine_panel")
