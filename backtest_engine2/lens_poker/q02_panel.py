"""Poker lens: the shared panel everything downstream reads.

8 pairs, every year from 2015 on that exists for each (5-6 each). Per-minute mid, half
spread and volume, aggregated two ways:

  q02_hour.parquet     pair x hour  - the table-level view
  q02_dayhour.parquet  pair x date x hour - kept so later steps can compute
                       distributions and standard errors instead of point estimates

Measures, chosen for what a poker player asks rather than what is conventional:
  act_share   how busy this pair is vs its own average - the crowd size
  half_bp     what the house charges in that hour - the rake
  vol_bp      realised 1-min volatility - how big the pots are
  effic       |net move| / sum|minute moves| over the hour. Low = the price wandered a
              long way to get nowhere = a loose, churny table. This is the measure that
              separates "busy" from "productive" and it is the one a player would use.
  ac1_5m      autocorrelation of 5-min mid returns within the hour
"""
import glob
import os

import numpy as np
import pandas as pd

PAIRS = {"EC": "EURUSD", "BP": "GBPUSD", "AD": "AUDUSD", "NZ": "NZDUSD",
         "CD": "USDCAD", "SF": "USDCHF", "JY": "USDJPY", "ME": "USDMXN"}
MIN_YEAR = 2015

hour_rows, dh_rows = [], []

for sym, name in PAIRS.items():
    files = sorted(glob.glob(f"data/duka_mim/{sym}/*.parquet"))
    files = [f for f in files if int(os.path.basename(f)[:4]) >= MIN_YEAR]
    if not files:
        print(f"{name}: no years >= {MIN_YEAR}")
        continue
    parts = []
    for f in files:
        d = pd.read_parquet(f, columns=["time", "bid", "ask", "vb", "va"])
        d["time"] = pd.to_datetime(d["time"])
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    d = d[(d.bid > 0) & (d.ask >= d.bid)]
    d = d[d["time"].dt.dayofweek < 5].sort_values("time")

    d["mid"] = (d.bid + d.ask) / 2
    d["half_bp"] = (d.ask - d.bid) / d.mid * 1e4 / 2
    d["vol_tot"] = d.vb + d.va
    d["lm"] = np.log(d.mid)
    d["date"] = d["time"].dt.date
    d["hour"] = d["time"].dt.hour

    # minute returns, blanked across day and hour boundaries so nothing spans a gap
    d["r"] = d.lm.diff() * 1e4
    newblock = (d.date != d.date.shift()) | (d.hour != d.hour.shift())
    d.loc[newblock, "r"] = np.nan

    g = d.groupby(["date", "hour"])
    agg = g.agg(n=("r", "size"), vol_bp=("r", "std"),
                half_bp=("half_bp", "median"), act=("vol_tot", "mean"),
                net=("r", "sum"), churn=("r", lambda x: x.abs().sum())).reset_index()
    agg = agg[agg.n >= 45]                       # near-complete hours only
    agg["effic"] = agg.net.abs() / agg.churn.replace(0, np.nan)
    agg["pair"] = name
    dh_rows.append(agg)

    # 5-min autocorrelation, computed per pair-hour on non-overlapping returns
    r5 = d.set_index("time").lm.diff(5).iloc[::5]
    r5 = r5[np.isfinite(r5)]
    ac = {}
    for h in range(24):
        x = r5[r5.index.hour == h].to_numpy()
        ac[h] = np.corrcoef(x[:-1], x[1:])[0, 1] if len(x) > 500 else np.nan

    hh = agg.groupby("hour").agg(vol_bp=("vol_bp", "mean"), half_bp=("half_bp", "median"),
                                 act=("act", "mean"), effic=("effic", "mean"),
                                 ndays=("effic", "size")).reset_index()
    hh["ac1_5m"] = hh.hour.map(ac)
    hh["pair"] = name
    hh["act_share"] = hh.act / hh.act.mean()
    hour_rows.append(hh)
    print(f"{name}: {len(files)} years {[os.path.basename(f)[:4] for f in files]}, "
          f"{len(d):,} minutes, {agg.date.nunique():,} days")

H = pd.concat(hour_rows, ignore_index=True)
DH = pd.concat(dh_rows, ignore_index=True)
H.to_parquet("lens_poker/q02_hour.parquet", index=False)
DH.to_parquet("lens_poker/q02_dayhour.parquet", index=False)
print(f"\npanel: {len(H)} pair-hours, {len(DH):,} pair-day-hours")
print("\nchurn-adjusted efficiency by pair (mean across hours; lower = loosely traded):")
print(H.groupby("pair").effic.mean().sort_values().round(4).to_string())
