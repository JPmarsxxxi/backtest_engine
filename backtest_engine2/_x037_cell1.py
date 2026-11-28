# === Cell 1 — Stage 1: Setup + data load ======================================================
# Builds the ALTERNATING-BAR panel: one synthetic asset stamped at 16:00 (price = close_T) and
# 09:30 next session (price = open_{T+1}). Holding weight 1 from an entry stamp to the following
# exit stamp therefore earns EXACTLY the overnight gap, and the round trip registers as real
# turnover for the cost model. Precedent: notebooks/overnight_rf/overnight_rf.ipynb Cell 7.
import sys

sys.path.insert(0, r"C:\Users\User\backtest_engine\backtest_engine2")
sys.path.insert(0, r"C:\Users\User\backtest_engine")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from backtest.data import DataPanel
from backtest.data.panel import FieldSpec
from cellplot import cellplot, PAL, GRAY, setup

setup()

SYM = "SPY"
START = "1994-01-01"          # the FOMC only began announcing decisions in Feb 1994

# ---- prices: SPY daily OHLC (real trade prints), the series Steps 3/5 measured on -------------
# Pinned to parquet by _bank_spy_daily.py — NOT fetched live. A notebook whose sample depends on a
# network call measures a different thing on every run (and Yahoo throttles).
px = pd.read_parquet(r"C:\Users\User\backtest_engine\backtest_engine2\data\spy_daily.parquet")
px = px[px.index >= START]
if px.index[-1].date() >= pd.Timestamp.now().date():
    print(f"dropping in-progress session {px.index[-1].date()} (close not final)")
    px = px.iloc[:-1]

# ---- event calendar: FOMC announcement dates (parser-validated vs published 2015 & 2019) ------
cal = pd.read_parquet(r"C:\Users\User\backtest_engine\backtest_engine2\data\macro_event_calendar.parquet")
cal["date"] = pd.to_datetime(cal["date"]).dt.normalize()
fomc = set(cal.loc[cal.event == "FOMC", "date"])

# ---- alternating bars: entry 16:00 (close_T) -> exit 09:30 next session (open_{T+1}) ----------
d_now, d_nxt = px.index[:-1], px.index[1:]
close_T = px.close.values[:-1]
open_next = px.open.values[1:]

stamps = np.empty(2 * len(d_now), dtype="datetime64[ns]")
vals = np.empty(2 * len(d_now))
stamps[0::2] = (d_now + pd.Timedelta(hours=16)).values
stamps[1::2] = (d_nxt + pd.Timedelta(hours=9, minutes=30)).values
vals[0::2], vals[1::2] = close_T, open_next

prices = pd.DataFrame({"SPX_ON": vals}, index=pd.DatetimeIndex(stamps)).sort_index()
prices = prices[~prices.index.duplicated(keep="first")]

# ---- FOMC-eve flag as a panel FEATURE (lag=0: meeting dates are published months ahead) -------
# True on the ENTRY stamp of a night whose NEXT session is an announcement day; False on its exit.
eve_entry = pd.Series(False, index=pd.DatetimeIndex(stamps[0::2]))
eve_entry[:] = d_nxt.isin(fomc)
flag = pd.Series(0.0, index=prices.index)
flag.loc[flag.index.intersection(eve_entry.index[eve_entry.values])] = 1.0
feat = pd.DataFrame({"SPX_ON": flag.values}, index=prices.index)

panel = DataPanel(prices, volume=None, features={"is_fomc_eve": feat},
                  specs={"is_fomc_eve": FieldSpec(lag=0)}, check_outliers=True)

# ---- validation: does the panel REPRODUCE the Step 3 numbers? ---------------------------------
on_bp = (open_next / close_T - 1) * 1e4
eve = d_nxt.isin(fomc)
# Keep ZERO-gap nights. A 0.00 bp overnight move is a real outcome (SPY quoted in 1/16ths pre-2001;
# 4 of the 7 zero-gap eves are in the 2010s and are genuine coincidences), not a bad tick. Filtering
# them out inflated the quoted gross by +0.37 bp full-sample / +0.54 bp on 2013+ — always upward,
# since dropping zeros can only raise a positive mean. Found 2026-08-15 reconciling Cell 4.
keep = np.isfinite(on_bp)

print(f"sessions            {len(px):,}   {px.index.min().date()} -> {px.index.max().date()}")
print(f"panel bars          {len(panel.dates):,}  ({panel.dates[0]} -> {panel.dates[-1]})")
print(f"assets              {list(panel.assets_all)}")
print(f"FOMC dates in cal   {len(fomc)}   in-sample eves flagged: {int(feat.SPX_ON.sum())}")
print(f"entry stamps 16:00  {(panel.dates.hour == 16).sum():,}   exit stamps 09:30  "
      f"{((panel.dates.hour == 9) & (panel.dates.minute == 30)).sum():,}")
print()
print("  RECONCILIATION vs x037 Step 3 (which measured close->open on the same SPY series):")
print(f"    FOMC-eve nights   n={int((eve & keep).sum()):<4} mean {on_bp[eve & keep].mean():+7.2f} bp "
      f"  (Step 3 quoted +13.52 on n=256 WITH the zero-drop)")
print(f"    non-event nights  n={int((~eve & keep).sum()):<4} mean {on_bp[~eve & keep].mean():+7.2f} bp "
      f"  (Step 3:  +2.68 bp)")

# ---- plot: the alternating structure, and the effect it is built to capture -------------------
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.0))

z = prices.loc["2024-01-29":"2024-02-02"]
ent = z.index.hour == 16
ax[0].plot(range(len(z)), z.SPX_ON.values, color=GRAY, lw=1.2, zorder=1)
ax[0].scatter(np.where(ent)[0], z.SPX_ON.values[ent], s=46, color=PAL[0], zorder=3,
              label="entry stamp 16:00 = close$_T$")
ax[0].scatter(np.where(~ent)[0], z.SPX_ON.values[~ent], s=46, facecolors="none",
              edgecolors=PAL[1], linewidths=1.6, zorder=3, label="exit stamp 09:30 = open$_{T+1}$")
zf = feat.SPX_ON.reindex(z.index).values
for i in np.where(ent)[0][:-1]:
    is_eve = zf[i] == 1.0
    ax[0].axvspan(i, i + 1, color=PAL[3] if is_eve else PAL[0], alpha=0.30 if is_eve else 0.07,
                  zorder=0, label="FOMC eve (traded)" if is_eve else None)
ax[0].set_xticks(range(len(z)))
ax[0].set_xticklabels([t.strftime("%d %H:%M") for t in z.index], rotation=60, fontsize=7)
ax[0].set_ylabel("SPY ($)")
ax[0].set_title("Shaded = one held bar: the overnight gap", fontsize=10.5)
ax[0].legend(fontsize=8, frameon=False)

c_eve = np.cumsum(on_bp[eve & keep])
c_base = np.cumsum(np.full(int((eve & keep).sum()), on_bp[~eve & keep].mean()))
ax[1].plot(range(1, len(c_eve) + 1), c_eve, color=PAL[0], label="FOMC-eve nights")
ax[1].plot(range(1, len(c_base) + 1), c_base, color=GRAY, ls="--", label="same count, average night")
ax[1].set_xlabel("event number")
ax[1].set_ylabel("cumulative bp")
r_eve = on_bp[eve & keep]
top5 = np.sort(r_eve)[-5:].sum() / r_eve.sum()
ax[1].set_title(f"best 5 of {len(r_eve)} nights = {top5:.0%} of the total", fontsize=10.5)
ax[1].legend(fontsize=8, frameon=False)

fig.suptitle(f"Panel reproduces Step 3: FOMC-eve {on_bp[eve & keep].mean():+.2f} bp/night vs "
             f"{on_bp[~eve & keep].mean():+.2f} baseline, {int((eve & keep).sum())} events 1994-2026",
             fontsize=12, fontweight="bold", x=0.02, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.93])
cellplot(fig, 1, "alternating_panel")
