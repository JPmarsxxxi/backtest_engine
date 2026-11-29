# === Cell 1 — Setup + data load (Stage 1, skills/01-data.md) ===
import sys, os
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
import numpy as np
import pandas as pd
from backtest.data import DataPanel, FieldSpec
from cellplot import cellplot, PAL, GRAY, setup
import matplotlib.pyplot as plt
setup()

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"
START, END = pd.Timestamp("2020-09-01"), pd.Timestamp("2024-08-01")   # holdout: nothing >= END

# ---- WHAT EACH COLUMN IS (PROTOCOL section 6 data-hygiene requirement) -------------------------
# Binance USD-M perpetual BTCUSDT 5-min klines. `c` is the LAST TRADED PRICE (a print, not a quote:
# not bid-only, not ask-only, so the #016 one-sided-quote trap does not apply). It is not a mid
# either - it leans to whichever side was aggressive - so the FULL FTMO round trip is charged in
# Cell 3 rather than a half-spread. `v` is base-asset traded volume, used only for LiquidityCap ADV.
src = pd.read_parquet(os.path.join(D, "btcusdt_metrics_5m.parquet"))[["t", "c", "v"]]
src["t"] = pd.to_datetime(src["t"])
src = src[(src.t >= START) & (src.t < END)].sort_values("t").drop_duplicates("t").reset_index(drop=True)
assert src.t.max() < END, "SEAL BREACH: data at or beyond the holdout boundary"

prices = src.set_index("t")[["c"]].rename(columns={"c": "BTCUSD"})
volume = src.set_index("t")[["v"]].rename(columns={"v": "BTCUSD"})

# FieldSpec(lag=0): the signal is delayed upstream (Cell 2), so PIT must not be applied twice
# (skills/23-engine-onramp.md, skills/14-frequency.md:36).
panel = DataPanel(prices, volume=volume,
                  specs={"prices": FieldSpec(lag=0), "volume": FieldSpec(lag=0)},
                  check_outliers=True)

print(f"bars              : {len(panel.dates):,}")
print(f"assets            : {len(panel.assets_all)}  -> {list(panel.assets_all)}")
print(f"range             : {panel.dates[0]}  ->  {panel.dates[-1]}")
print(f"bar spacing (mode): {pd.Series(panel.dates).diff().mode()[0]}")
print(f"NaN fraction      : prices {prices.isna().mean().mean():.4%}   volume {volume.isna().mean().mean():.4%}")
print(f"price range       : ${prices.BTCUSD.min():,.0f} - ${prices.BTCUSD.max():,.0f}")
gaps = pd.Series(panel.dates).diff().dt.total_seconds().div(300).dropna()
print(f"bars >1 step apart: {int((gaps > 1).sum())}   largest gap {gaps.max():.0f} bars ({gaps.max()*5:.0f} min)")

# ---- embedded-spread check on the print series (PROTOCOL section 6) ----------------------------
from data_hygiene import roll_effective_spread
roll_bp = roll_effective_spread(prices["BTCUSD"])
print(f"\nRoll effective spread embedded in the Binance print series: {roll_bp:.4f} bp")
print(f"FTMO BTCUSD measured round trip (x090, 2.54M 1-second quotes): $1.00 fixed"
      f"  =  {1.0/prices.BTCUSD.median()*1e4:.4f} bp at this sample's median price")

fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True,
                       gridspec_kw={"height_ratios": [2, 1]})
ax[0].plot(prices.index, prices.BTCUSD, color=PAL[0], lw=1.0)
ax[0].set_ylabel("BTCUSD, $")
ax[0].set_title("Cell 1 — 5-min panel loaded, clean window only; holdout begins 2024-08-01")
ax[0].axvline(END, color=PAL[7], ls="--", lw=1.2)
ax[0].text(END, prices.BTCUSD.max() * 0.95, " holdout ->", color=PAL[7], fontsize=9, va="top")
ax[1].plot(volume.index, volume.BTCUSD.rolling(288).mean(), color=GRAY, lw=1.0)
ax[1].set_ylabel("24h avg volume, BTC")
ax[1].set_xlabel("")
cellplot(fig, 1, "data_load")
prices.tail(3)
