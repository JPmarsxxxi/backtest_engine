"""Poker lens, step 1: is there a round-number footprint, and does it differ by table?

Measures how often the quote sits exactly on a multiple of k ticks, versus the 1/k
you would get if the last digits were uninformative. No hypothesis about what it
means yet - just: is there a footprint at all.
"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "data"
SYMS = {"ec": "EURUSD", "jy": "USDJPY", "es": "S&P500", "nq": "Nasdaq100",
        "gc": "Gold", "cl": "WTI"}
KS = [2, 5, 10, 20, 25, 50, 100, 250, 500, 1000]

def load_bid(s):
    d = pd.read_parquet(f"{D}/{s}_bid_1m.parquet", columns=["open_time", "close"])
    d = d.dropna()
    d["open_time"] = pd.to_datetime(d["open_time"])
    return d

def infer_tick(p):
    dif = np.abs(np.diff(np.sort(np.unique(p))))
    dif = dif[dif > 0]
    return float(np.median(dif))

rows = []
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, (s, name) in zip(axes.ravel(), SYMS.items()):
    d = load_bid(s)
    p = d["close"].to_numpy()
    tick = infer_tick(p)
    x = np.rint(p / tick).astype(np.int64)
    day = d["open_time"].dt.date.to_numpy()
    for k in KS:
        hit = (x % k == 0)
        obs = hit.mean()
        # day-clustered s.e. so the row count does not flatter us (statistician F3)
        s_day = pd.Series(hit).groupby(day).mean()
        se = s_day.std(ddof=1) / np.sqrt(len(s_day))
        rows.append(dict(sym=s, name=name, tick=tick, k=k, n=len(x), obs=obs,
                         exp=1.0 / k, ratio=obs * k, se_ratio=se * k, ndays=len(s_day)))
    # digit histogram: last digit in ticks
    last = x % 10
    cnt = np.bincount(last, minlength=10) / len(last)
    ax.bar(range(10), cnt * 10, color="#3b6ea5")
    ax.axhline(1.0, color="k", lw=1, ls="--")
    ax.set_title(f"{name}  (tick={tick:g}, n={len(x)/1e6:.2f}M)")
    ax.set_xlabel("last digit of quote in ticks"); ax.set_ylabel("freq / uniform")
    ax.set_xticks(range(10))
plt.tight_layout(); plt.savefig("lens_poker/p01_lastdigit.png", dpi=110)

r = pd.DataFrame(rows)
r.to_csv("lens_poker/p01_clustering.csv", index=False)
print(r.pivot_table(index="name", columns="k", values="ratio").round(2).to_string())
print()
print("day-clustered s.e. of the same ratios")
print(r.pivot_table(index="name", columns="k", values="se_ratio").round(3).to_string())
