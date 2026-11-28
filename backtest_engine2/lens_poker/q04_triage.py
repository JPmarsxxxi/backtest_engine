"""Poker lens Q1b: triage. Are the tails of the efficiency measure real or manufactured?

Two suspects, both of which have already caught us out today:
  bounce / stale quotes -> extra churn, no extra net move -> efficiency pushed DOWN
                           (would manufacture the "loose" hours at 21-22)
  coarse quoting grid   -> zero-return minutes -> denominator shrinks -> efficiency UP
                           (would manufacture USDMXN sitting above the noise line)

Diagnostics: share of zero one-minute returns, share of minutes with bid == ask, and the
same efficiency measure rebuilt on 5-minute returns where both effects are a far smaller
share of the variance. A real departure survives coarser sampling; an artefact does not.
"""
import glob
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIRS = {"EC": "EURUSD", "BP": "GBPUSD", "AD": "AUDUSD", "NZ": "NZDUSD",
         "CD": "USDCAD", "SF": "USDCHF", "JY": "USDJPY", "ME": "USDMXN"}
MIN_YEAR = 2015
rng = np.random.default_rng(11)

# benchmark at 5-min sampling: 12 steps per hour
g = rng.standard_normal((80000, 12))
B5 = (np.abs(g.sum(1)) / np.abs(g).sum(1)).mean()
g = rng.standard_normal((80000, 60))
B1 = (np.abs(g.sum(1)) / np.abs(g).sum(1)).mean()
print(f"benchmarks: 1-min hour {B1:.4f}   5-min hour {B5:.4f}\n")

rows = []
for sym, name in PAIRS.items():
    files = [f for f in sorted(glob.glob(f"data/duka_mim/{sym}/*.parquet"))
             if int(os.path.basename(f)[:4]) >= MIN_YEAR]
    d = pd.concat([pd.read_parquet(f, columns=["time", "bid", "ask"]) for f in files],
                  ignore_index=True)
    d["time"] = pd.to_datetime(d["time"])
    d = d[(d.bid > 0) & (d.ask >= d.bid)]
    d = d[d["time"].dt.dayofweek < 5].sort_values("time")
    d["mid"] = (d.bid + d.ask) / 2
    d["eq"] = (d.ask == d.bid)
    d["date"] = d["time"].dt.date
    d["hour"] = d["time"].dt.hour
    d["lm"] = np.log(d.mid)

    d["r1"] = d.lm.diff()
    nb = (d.date != d.date.shift()) | (d.hour != d.hour.shift())
    d.loc[nb, "r1"] = np.nan

    # 5-min returns inside each hour: take every 5th minute within the hour block
    d["mi"] = d["time"].dt.minute
    f5 = d[d.mi % 5 == 0].copy()
    f5["r5"] = f5.lm.diff()
    nb5 = (f5.date != f5.date.shift()) | (f5.hour != f5.hour.shift())
    f5.loc[nb5, "r5"] = np.nan

    a1 = d.groupby(["date", "hour"]).agg(n=("r1", "size"), net=("r1", "sum"),
                                         churn=("r1", lambda x: x.abs().sum()),
                                         zero=("r1", lambda x: (x == 0).mean()),
                                         eqfrac=("eq", "mean")).reset_index()
    a1 = a1[a1.n >= 45]
    a1["e1"] = a1.net.abs() / a1.churn.replace(0, np.nan)

    a5 = f5.groupby(["date", "hour"]).agg(n5=("r5", "size"), net5=("r5", "sum"),
                                          churn5=("r5", lambda x: x.abs().sum())).reset_index()
    a5 = a5[a5.n5 >= 10]
    a5["e5"] = a5.net5.abs() / a5.churn5.replace(0, np.nan)

    m = a1.merge(a5[["date", "hour", "e5"]], on=["date", "hour"], how="inner")
    h = m.groupby("hour").agg(e1=("e1", "mean"), e5=("e5", "mean"), zero=("zero", "mean"),
                              eqfrac=("eqfrac", "mean"), ndays=("e1", "size")).reset_index()
    h["pair"] = name
    rows.append(h)
    print(f"{name}: zero-return minutes {m.zero.mean()*100:5.1f}%   "
          f"bid==ask minutes {m["eqfrac"].mean()*100:5.1f}%   e1 {m.e1.mean():.4f}  e5 {m.e5.mean():.4f}")

T = pd.concat(rows, ignore_index=True)
T.to_csv("lens_poker/q04_triage.csv", index=False)

print("\n=== do the extremes survive 5-min sampling? ===")
T["d1"] = T.e1 - B1
T["d5"] = T.e5 - B5
look = T[((T.pair != "USDMXN") & (T.hour.isin([21, 22]))) | (T.pair == "USDMXN")]
print(look[["pair", "hour", "e1", "d1", "e5", "d5", "zero", "eqfrac"]]
      .round(4).to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for p in T.pair.unique():
    s = T[T.pair == p]
    axes[0].plot(s.hour, s.zero * 100, lw=1.3, label=p)
    axes[1].plot(s.hour, s.d1, lw=1.3, label=p)
    axes[2].plot(s.hour, s.d5, lw=1.3, label=p)
axes[0].set_title("share of one-minute returns that are exactly zero")
axes[0].set_ylabel("%")
axes[1].set_title("departure from noise, 1-min sampling")
axes[2].set_title("departure from noise, 5-min sampling")
for a in axes:
    a.set_xlabel("hour (UTC)")
    a.grid(alpha=.25)
axes[1].axhline(0, c="k", lw=1, ls="--")
axes[2].axhline(0, c="k", lw=1, ls="--")
axes[0].legend(fontsize=7, ncol=2)
plt.tight_layout()
plt.savefig("lens_poker/q04_triage.png", dpi=115)
