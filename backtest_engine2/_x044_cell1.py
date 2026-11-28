# === Cell 1 — Stage 1: Setup + data load ======================================================
# Two feeds, two clocks, one panel.
#   PRICES  FTMO BTCUSD CFD. QUOTES ONLY - this feed carries no trades: volume, last and the
#           BUY/SELL tick flags are all 0% (verified 2026-08-19). Returns are computed on the MID
#           per data-hygiene rule 1; the spread is charged separately and time-varying at Stage 3.
#           Stamps are Europe/Athens WALL CLOCK, not UTC - converting them as UTC puts the series
#           2-3h out (BTC-vs-Binance 1-min return corr -0.002 at shift 0, +0.858 at +180min).
#           Localised DST-aware, so the offset is +2 in winter and +3 in summer.
#   FEATURE Binance BTCUSDT aggressive-trade flow. EXECUTED TRADES with a real aggressor flag
#           (m = isBuyerMaker), which is why its imbalance has +0.42 contemporaneous correlation
#           with the same-bar return where Dukascopy's vb/va has -0.017.
#           KNOWABLE AT: minute t's aggregate is only complete when t ENDS, so it is actionable
#           from t+1. That is FieldSpec(lag=1) - the engine enforces it rather than my indexing.
import sys
sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
sys.path.insert(0, r"C:\Users\User\backtest_engine")

import glob, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from backtest.data import DataPanel
from backtest.data.panel import FieldSpec
import data_hygiene as dh
from cellplot import cellplot, PAL, GRAY, setup
setup()

D = r"C:\Users\User\backtest_engine\backtest_engine2\data"

# ---- FTMO BTCUSD: 1s quotes -> 1-min last quote ----------------------------------------------
fs = sorted(glob.glob(os.path.join(D, "ftmo_crypto_1s", "BTCUSD_*.parquet")))
f = pd.concat([pd.read_parquet(x) for x in fs]).sort_index()
f = f[~f.index.duplicated(keep="last")]
f.index = f.index.tz_localize(None).tz_localize("Europe/Athens",
                                               ambiguous="NaT", nonexistent="NaT")
f = f[f.index.notna()].tz_convert("UTC")
ftmo = f.resample("1min").last().dropna()
ftmo["mid"] = (ftmo.bid + ftmo.ask) / 2

# ---- Binance BTCUSDT: 1-min signed-flow aggregates --------------------------------------------
# monthly archive holds only COMPLETE months (ends 2026-07-31); the daily files carry the
# current partial month. Merge both or the panel silently loses its three freshest weeks.
bs = (sorted(glob.glob(os.path.join(D, "binance_btcusdt_monthly", "*.parquet")))
      + sorted(glob.glob(os.path.join(D, "binance_btcusdt_1m", "*.parquet"))))
bn = pd.concat([pd.read_parquet(x) for x in bs if os.path.getsize(x) > 2000]).sort_index()
bn = bn[~bn.index.duplicated(keep="first")]
bn = bn[(bn.buy_vol + bn.sell_vol) > 0]

# ---- join on the UTC minute -------------------------------------------------------------------
j = bn[["buy_vol", "sell_vol", "close"]].join(ftmo[["bid", "ask", "mid"]], how="inner").dropna()
sv = j.buy_vol - j.sell_vol
tv = (j.buy_vol + j.sell_vol).replace(0, np.nan)
j["imb"] = sv.rolling(5, min_periods=5).sum() / tv.rolling(5, min_periods=5).sum()

SYM = "BTCUSD"
prices = pd.DataFrame({SYM: j["mid"].values}, index=j.index)
feat   = pd.DataFrame({SYM: j["imb"].values}, index=j.index)
half   = pd.DataFrame({SYM: ((j.ask - j.bid) / j["mid"] * 1e4 / 2).values}, index=j.index)

panel = DataPanel(prices, volume=None,
                  features={"imb": feat},
                  specs={"imb": FieldSpec(lag=1, missing="value", fill_value=0.0)},
                  check_outliers=True)

# ---- validation ------------------------------------------------------------------------------
print(f"FTMO   {len(ftmo):,} min  {ftmo.index.min()} -> {ftmo.index.max()}")
print(f"Binance{len(bn):,} min  {bn.index.min()} -> {bn.index.max()}")
print(f"JOINED {len(j):,} min  {j.index.min()} -> {j.index.max()}")
span = (j.index.max() - j.index.min()).total_seconds() / 60 + 1
print(f"  coverage {len(j)/span:.1%} of the wall-clock span; "
      f"gaps>5min: {(j.index.to_series().diff() > pd.Timedelta('5min')).sum()}")
print(f"  panel bars {len(panel.dates):,}   assets {list(panel.assets_all)}   "
      f"fields {panel.available_fields()}")
print()
print("  DATA HYGIENE")
print(f"    price column is FTMO MID = (bid+ask)/2, from a QUOTE feed (no trades exist on it)")
print(f"    measured half-spread: median {half[SYM].median():.4f} bp "
      f"-> round trip {half[SYM].median()*2:.4f} bp")
roll = dh.roll_effective_spread(prices[SYM].iloc[:200000])
print(f"    Roll effective half-spread embedded in the mid: "
      f"{roll if roll==roll else float('nan'):.4f} bp vs quoted {half[SYM].median():.4f} "
      f"({roll/half[SYM].median():.1f}x)")
print(f"      FLAG: a mid should embed LESS than the quote. Roll assumes bounce is the ONLY source"
      f" of negative serial covariance, so genuine 1-min mean reversion inflates it. Our signal is"
      f" a CONTINUATION bet, so a reversion artifact biases us CONSERVATIVE. Adjudicated by the"
      f" gross mid-to-mid tripwire at Stage 4, not here.")
print(f"    feature lag: 1 bar as constructed  "
      f"(Binance minute t complete at t's close -> actionable t+1)")
# verify the PIT guarantee positionally. NOTE: do NOT dropna either side first - the stored
# feature has missing="value" so it has no NaNs, while the raw one has 4 from the rolling window,
# and dropping makes the positions disagree (this exact mistake reported a false failure once).
_raw = feat[SYM].values
_st  = panel._features["imb"][SYM].values
_k   = np.arange(200_000, 200_050)
_ok  = np.allclose(_st[_k], np.nan_to_num(_raw[_k - 1]), equal_nan=True)
_sees = panel.as_of(panel.dates[200_000]).feature("imb")[SYM].iloc[-1]
print(f"    lag VERIFIED positionally: stored[k] == raw[k-1] -> {bool(_ok)}")
print(f"      at bar 200,000 the strategy sees {_sees:+.5f}; raw at that bar is "
      f"{_raw[200_000]:+.5f}, raw at the bar before is {_raw[199_999]:+.5f}")
print()
bas = (j.mid / j.close - 1) * 1e4
print("  BASIS vs the signal venue")
print(f"    return corr FTMO vs Binance: "
      f"{(j.mid.pct_change()).corr(j.close.pct_change()):+.4f}")
print(f"    level gap: median {bas.median():+.1f} bp, IQR {bas.quantile(.25):+.1f} "
      f"to {bas.quantile(.75):+.1f}; per-min change sd {bas.diff().std():.2f} bp")

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))
d0 = j.loc["2026-03-02 12:00":"2026-03-02 14:00"]
ax[0].plot(d0.index, d0["mid"], color=PAL[0], lw=1.3, label="FTMO mid (traded)")
ax[0].plot(d0.index, d0["close"], color=GRAY, lw=1.0, ls="--", label="Binance close (signal venue)")
ax[0].set_ylabel("price"); ax[0].legend(fontsize=8, frameon=False)
ax[0].set_title("Two venues, one asset: prices track, the gap is a stable level offset",
                fontsize=10.5, loc="left")
ax[0].tick_params(axis="x", rotation=30, labelsize=7)
ax[1].hist(j["imb"].dropna(), bins=120, color=PAL[0], alpha=.85)
for q, c in ((0.90, PAL[7]), (0.60, PAL[3])):
    v = j["imb"].abs().quantile(q)
    ax[1].axvline(v, color=c, ls="--", lw=1.8)
    ax[1].axvline(-v, color=c, ls="--", lw=1.8)
ax[1].set_xlabel("5-min flow imbalance (feature)"); ax[1].set_ylabel("minutes")
ax[1].set_title("Feature distribution; dashed = the 90th (entry) and 60th (exit) bands",
                fontsize=10.5, loc="left")
fig.suptitle(f"Cell 1 — panel built: {len(panel.dates):,} 1-min bars, "
             f"{j.index.min().date()} to {j.index.max().date()}",
             fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 1, "panel_build")
