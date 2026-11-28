# =================================================================================================
# x049 CELL 1 — DOES BTC'S EXTREME DISLOCATION PROPAGATE TO THE REST OF THE MARKET? (open EDA)
#
# No pre-committed hypothesis about the SHAPE of the reaction -- this is observation, not a test.
# Anchor on BTC's #048 extreme-dislocation moments (same construction: rolling-4h-VWAP distance <=
# its own rolling-90d 1st-percentile), then look at what 18 other liquid coins actually do in a
# window around each moment, averaged across all events.
#
# WHAT THE PRICE COLUMNS ARE: Binance spot/perp hourly CLOSE (top50_pool) and 5m CLOSE (BTC-perp) --
# last trade prints, not quotes. Used here purely for an observational event study, no strategy yet.

import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine")
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")

import numpy as np
import pandas as pd
from cellplot import cellplot, PAL, GRAY, DIV, setup
setup()

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"

# --- recompute the #048 BTC event list (5m, same construction, already validated) ------------------
btc = pd.read_parquet(f"{DATA}/binance_btcusdtperp_5m.parquet")
btc["dt"] = pd.to_datetime(btc["open_time"], unit="ms", utc=True)
btc = btc.set_index("dt").sort_index()
close, vol = btc["close"], btc["volume"]
pv = close * vol
FB = 48
vwap = pv.rolling(FB).sum() / vol.rolling(FB).sum()
dist = (close - vwap) / close
thresh_lo = dist.rolling(90 * 288, min_periods=90 * 288 // 2).quantile(0.01)

entry_times = []
in_pos, bars_since = False, 0
dist_arr, thresh_arr, idx = dist.values, thresh_lo.values, dist.index
for i in range(len(dist_arr)):
    if in_pos:
        bars_since += 1
        if bars_since >= FB:
            in_pos = False
    else:
        d, th = dist_arr[i], thresh_arr[i]
        if np.isfinite(d) and np.isfinite(th) and d <= th:
            in_pos, bars_since = True, 0
            entry_times.append(idx[i])

event_times = pd.DatetimeIndex(entry_times)
print(f"BTC extreme-dislocation events recovered: {len(event_times):,} (expect 427, matches #048)")

# --- load the 19-coin hourly pool, coverage-filtered to full 2020+ history --------------------------
pool = pd.read_parquet(f"{DATA}/binance_hourly_top50_pool.parquet")
COINS = ["ADAUSDT", "XLMUSDT", "VETUSDT", "TRXUSDT", "LTCUSDT", "XRPUSDT", "ETCUSDT", "ETHUSDT",
         "BTCUSDT", "BNBUSDT", "LINKUSDT", "ZECUSDT", "DASHUSDT", "MATICUSDT", "ATOMUSDT",
         "ALGOUSDT", "DOGEUSDT", "HBARUSDT", "BCHUSDT"]
pool = pool[pool["symbol"].isin(COINS)]
wide = pool.pivot(index="open_time", columns="symbol", values="close").sort_index()
wide = wide.loc["2020-01-01":"2023-03-19"]
print(f"\nHourly panel: {wide.shape[0]:,} hours x {wide.shape[1]} coins, "
      f"{wide.index.min()} -> {wide.index.max()}")
print(f"NaN coverage per coin (should be ~0 after coverage filter):\n{wide.isna().mean().round(4).to_string()}")

import plotly.graph_objects as go
fig = go.Figure()
fig.add_trace(go.Histogram(x=event_times.to_pydatetime(), nbinsx=52, marker_color=PAL[0]))
fig.update_layout(title_text=f"x049 Cell 1 — BTC extreme-dislocation events over time (n={len(event_times):,})",
                   xaxis_title="date", yaxis_title="events per bin", height=380)
cellplot(fig, 1, "event_timeline")
