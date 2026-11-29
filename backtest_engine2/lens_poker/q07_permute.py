"""Poker lens Q1d: the right null - shuffle the hour's own returns.

q03-q05 compared the churn ratio to a SIMULATED random walk, and the choice of tail for
that simulation (gaussian 0.129 vs student-t(4) 0.143) moves the benchmark further than
the pairs move from each other. So the measure was reading distribution shape, not
structure, and every "trending"/"loose" reading from it is unsafe.

Permutation null instead: within each hour, shuffle that hour's own minute returns. The
marginal distribution - fat tails, jumps, the lot - is preserved exactly; only the
ORDERING is destroyed. Whatever is left is structure.

  z > 0  price travelled further than its own reshuffled minutes would take it (trend)
  z < 0  price churned more than its own minutes would (reversal / loose table)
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
NPERM = 200
rng = np.random.default_rng(17)

rows = []
for sym, name in PAIRS.items():
    files = [f for f in sorted(glob.glob(f"data/duka_mim/{sym}/*.parquet"))
             if int(os.path.basename(f)[:4]) >= MIN_YEAR]
    d = pd.concat([pd.read_parquet(f, columns=["time", "bid", "ask"]) for f in files],
                  ignore_index=True)
    d["time"] = pd.to_datetime(d["time"])
    d = d[(d.bid > 0) & (d.ask > d.bid)]
    d = d[d["time"].dt.dayofweek < 5].sort_values("time")
    d["date"] = d["time"].dt.date
    d["hour"] = d["time"].dt.hour
    d["r"] = np.log((d.bid + d.ask) / 2).diff() * 1e4
    nb = (d.date != d.date.shift()) | (d.hour != d.hour.shift())
    d.loc[nb, "r"] = np.nan
    d = d.dropna(subset=["r"])

    for h in range(24):
        gh = d[d.hour == h]
        # build a rectangular matrix of complete 59-return hours for this pair-hour
        cnt = gh.groupby("date").r.size()
        good = cnt[cnt >= 59].index
        if len(good) < 200:
            continue
        M = (gh[gh.date.isin(good)].groupby("date").r
             .apply(lambda x: x.to_numpy()[:59]))
        M = np.vstack(M.to_numpy())                      # days x 59

        obs = np.abs(M.sum(1)).sum() / np.abs(M).sum()
        # permutation: shuffle each row independently, NPERM times
        null = np.empty(NPERM)
        for i in range(NPERM):
            P = rng.permuted(M, axis=1)
            null[i] = np.abs(P.sum(1)).sum() / np.abs(P).sum()
        z = (obs - null.mean()) / null.std(ddof=1)
        rows.append(dict(pair=name, hour=h, ndays=M.shape[0], obs=obs,
                         null_mean=null.mean(), null_sd=null.std(ddof=1), z=z))
    print(f"{name} done")

T = pd.DataFrame(rows)
T.to_csv("lens_poker/q07_permute.csv", index=False)

print("\n=== z vs the pair's own shuffled minutes (negative = churns more than its own returns imply) ===")
piv = T.pivot(index="pair", columns="hour", values="z")
print(piv.round(1).to_string())

print("\nby pair, pooled across hours:")
print(T.groupby("pair").z.agg(["mean", "min", "max"]).round(2).to_string())

print("\n=== the 12 most negative cells ===")
print(T.nsmallest(12, "z")[["pair", "hour", "obs", "null_mean", "z", "ndays"]]
      .round(4).to_string(index=False))
print("\n=== the 12 most positive cells ===")
print(T.nlargest(12, "z")[["pair", "hour", "obs", "null_mean", "z", "ndays"]]
      .round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(13, 6))
im = ax.imshow(piv.values, aspect="auto", cmap="RdBu_r", vmin=-8, vmax=8)
ax.set_yticks(range(len(piv.index)))
ax.set_yticklabels(piv.index)
ax.set_xticks(range(24))
ax.set_xticklabels(piv.columns)
ax.set_xlabel("hour (UTC)")
ax.set_title("Structure, with the return distribution held fixed by permutation\n"
             "blue = price churns more than its own reshuffled minutes (reversal); "
             "red = travels further (trend)")
plt.colorbar(im, label="z vs shuffled null")
plt.tight_layout()
plt.savefig("lens_poker/q07_permute.png", dpi=115)
