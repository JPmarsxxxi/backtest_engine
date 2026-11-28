"""Poker lens, restart. Step 1: who shows up, and when?

Purely descriptive. Average quote volume by minute of the UTC day, one line per pair,
each normalised to its own daily mean so the SHAPES are comparable and the levels
(which differ by pair for reasons that have nothing to do with participants) are not.

No common year covers all eight pairs, so: 2015 for the six that share it, 2016 for
USDJPY and USDMXN. Adjacent years, labelled.
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIRS = {"EC": ("EURUSD", 2015), "BP": ("GBPUSD", 2015), "AD": ("AUDUSD", 2015),
         "NZ": ("NZDUSD", 2015), "CD": ("USDCAD", 2015), "SF": ("USDCHF", 2015),
         "JY": ("USDJPY", 2016), "ME": ("USDMXN", 2016)}

prof = {}
for sym, (name, yr) in PAIRS.items():
    d = pd.read_parquet(f"data/duka_mim/{sym}/{yr}.parquet", columns=["time", "vb", "va"])
    d["time"] = pd.to_datetime(d["time"])
    d = d[d["time"].dt.dayofweek < 5]
    d["tot"] = d.vb + d.va
    mod = d["time"].dt.hour * 60 + d["time"].dt.minute
    s = d.groupby(mod).tot.mean()
    s = s.reindex(range(1440))
    prof[f"{name} ({yr})"] = s / s.mean()
    print(f"{name} {yr}: {len(d):,} minutes, mean vol {d.tot.mean():.4f}")

P = pd.DataFrame(prof)
P.to_csv("lens_poker/q01_activity.csv")

fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
sm = P.rolling(15, center=True, min_periods=5).mean()
for c in sm.columns:
    axes[0].plot(sm.index / 60, sm[c], lw=1.4, label=c)
axes[0].set_ylabel("activity / own daily mean")
axes[0].set_title("Who shows up, and when — quote volume through the UTC day, 8 pairs")
axes[0].legend(fontsize=8, ncol=4)
axes[0].grid(alpha=.25)

# same thing, each pair as a share of the 8-pair total that minute: where does a pair
# take a LARGER share of the day's overall activity than it does on average?
share = P.div(P.sum(axis=1), axis=0)
share_sm = share.rolling(15, center=True, min_periods=5).mean()
rel = share_sm.div(share_sm.mean(), axis=1)
for c in rel.columns:
    axes[1].plot(rel.index / 60, rel[c], lw=1.4, label=c)
axes[1].axhline(1.0, c="k", lw=1, ls="--")
axes[1].set_ylabel("pair's share of activity / its own average share")
axes[1].set_xlabel("hour of day (UTC)")
axes[1].set_title("Same data, but relative: when is a pair unusually busy COMPARED TO the others?")
axes[1].grid(alpha=.25)
axes[1].set_xticks(range(0, 25, 2))

plt.tight_layout()
plt.savefig("lens_poker/q01_activity.png", dpi=115)
print("\nsaved lens_poker/q01_activity.png")
