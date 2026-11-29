# =================================================================================================
# x049 CELL 10 — ENGINE STAGE 1: SETUP + DATA LOAD
#
# 3-asset book (DOGE, ADA, XRP), triggered by BTC's dislocation signal, rebuilt DIRECTLY on hourly
# bars (cleaner than snapping a 5m-defined signal onto an hourly panel -- the EDA's approximation
# was fine for exploration, not for the actual build).
#
# WHAT THE PRICE COLUMN IS: Binance spot/perp hourly close = last TRADE PRINT of the bar. Proxy for
# FTMO's CFD mid; FTMO's real cost (commission + measured spread + swap) charged separately, Stage 3.

import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine")
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")

import numpy as np
import pandas as pd
from backtest.data import DataPanel, FieldSpec
from cellplot import cellplot, PAL, GRAY, setup
setup()
import matplotlib.pyplot as plt

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
ASSETS = ["DOGEUSD", "ADAUSD", "XRPUSD"]
SRC_SYM = {"DOGEUSD": "DOGEUSDT", "ADAUSD": "ADAUSDT", "XRPUSD": "XRPUSDT", "BTC": "BTCUSDT"}

pool = pd.read_parquet(f"{DATA}/binance_hourly_top50_pool.parquet")
pool = pool[pool["symbol"].isin(list(SRC_SYM.values()))]
wide_close = pool.pivot(index="open_time", columns="symbol", values="close").sort_index()
wide_qvol = pool.pivot(index="open_time", columns="symbol", values="quote_volume").sort_index()
wide_close = wide_close.loc["2023-10-21 22:00":"2024-07-31 23:00"]
wide_qvol = wide_qvol.loc["2023-10-21 22:00":"2024-07-31 23:00"]

prices = wide_close[[SRC_SYM[a] for a in ASSETS]].copy()
prices.columns = ASSETS

# --- BTC trigger, rebuilt on HOURLY bars (own construction, not resampled from the 5m one) ----------
btc_close = wide_close["BTCUSDT"]
btc_qvol = wide_qvol["BTCUSDT"]  # quote-volume ~ base_volume x price; fine for a VWAP-distance ratio
FB_H = 4       # 4h formation, hourly bars
THRESH_H = 90 * 24  # 90 days in hours

pv = btc_close * btc_qvol
vwap = pv.rolling(FB_H).sum() / btc_qvol.rolling(FB_H).sum()
dist = (btc_close - vwap) / btc_close
thresh_lo = dist.rolling(THRESH_H, min_periods=THRESH_H // 2).quantile(0.01)

feat_dist = pd.concat({a: dist for a in ASSETS}, axis=1)
feat_thresh = pd.concat({a: thresh_lo for a in ASSETS}, axis=1)

assert prices.index.equals(feat_dist.index) and list(prices.columns) == list(feat_dist.columns)
assert prices.index.equals(feat_thresh.index) and list(prices.columns) == list(feat_thresh.columns)

panel = DataPanel(
    prices=prices,
    features={"dist": feat_dist, "thresh_lo": feat_thresh},
    specs={"prices": FieldSpec(lag=0), "dist": FieldSpec(lag=1), "thresh_lo": FieldSpec(lag=1)},
    check_outliers=True,
)

print("=" * 100)
print("PANEL")
print("=" * 100)
print(f"  assets ............... {ASSETS}")
print(f"  span ................. {prices.index.min()}  ->  {prices.index.max()}")
print(f"  bars ................. {len(prices):,}")
for a in ASSETS:
    print(f"  {a} NaN prices ........ {int(prices[a].isna().sum())}")
print(f"  dist warmup NaN ...... {int(feat_dist[ASSETS[0]].isna().sum())}  (expected {FB_H - 1})")
print(f"  thresh_lo warmup NaN . {int(feat_thresh[ASSETS[0]].isna().sum())}  (expected ~{THRESH_H // 2})")

n_events_est = ((dist <= thresh_lo) & dist.notna() & thresh_lo.notna()).sum()
print(f"\n  raw bars where dist<=thresh_lo (BEFORE the hold-timer state machine): {n_events_est:,}")

# --- PIT audit -------------------------------------------------------------------------------------
_t = prices.index[3000]
_v = panel.as_of(_t)
_fd = _v.feature("dist")[ASSETS[0]]
_raw = feat_dist[ASSETS[0]]
_shifted = np.isclose(_fd.values, _raw.shift(1).reindex(_fd.index).values, equal_nan=True).sum()
assert _shifted == len(_fd), "FieldSpec(lag=1) did not shift on every row"
print(f"\nPIT AUDIT: lag=1 CONFIRMED on every row at t={_t}.")

fig, ax = plt.subplots(2, 1, figsize=(13, 6.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
for a, c in zip(ASSETS, PAL):
    ax[0].plot(prices.index, prices[a] / prices[a].iloc[0], color=c, lw=1.0, label=a)
ax[0].set_yscale("log")
ax[0].legend(loc="upper left", fontsize=8)
ax[0].set_title(f"x049 engine panel — {len(prices):,} hourly bars, normalized to 1.0 at start")
ax[1].plot(dist.index, dist, color=PAL[5], lw=0.4, label="BTC dist (raw, unlagged)")
ax[1].plot(thresh_lo.index, thresh_lo, color=PAL[7], lw=1.2, label="thresh_lo (rolling 90d 1%ile)")
ax[1].axhline(0, color="#0b0b0b", lw=0.8)
ax[1].legend(loc="lower left", fontsize=8)
fig.tight_layout()
cellplot(fig, 10, "engine_panel")
