"""Poker lens Q1e: the corrected test.

q07 used |sum r| / sum|r| with a permutation null. That statistic is INVARIANT to the
ordering of returns within the hour - permuting changes neither numerator nor
denominator - so the test could not detect structure and its z-scores were floating
point noise. It also means q03-q05, which were built on the same ratio, were reading the
return DISTRIBUTION and never the ordering. Discarded.

Variance ratio is ordering-sensitive, so the same permutation null now bites:

    VR = Var(5-min returns) / (5 * Var(1-min returns))

    VR < 1  the hour mean-reverts: five minutes of moves partly cancel
    VR > 1  the hour trends: moves reinforce
    null    shuffle each day's 55 minute-returns; distribution held exactly fixed,
            only the ordering destroyed

A poker player's reading: VR < 1 is a table where people push the price and it comes
back - somebody is paying for that. VR > 1 is a table that runs.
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
NPERM = 150
K = 5
NCOL = 55
rng = np.random.default_rng(23)


def vr(M):
    """variance ratio on a days x 55 matrix of minute returns"""
    r1 = M.ravel()
    r5 = M.reshape(M.shape[0], NCOL // K, K).sum(axis=2).ravel()
    return r5.var() / (K * r1.var())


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
        cnt = gh.groupby("date").r.size()
        good = cnt[cnt >= NCOL].index
        if len(good) < 200:
            continue
        M = np.vstack(gh[gh.date.isin(good)].groupby("date").r
                      .apply(lambda x: x.to_numpy()[:NCOL]).to_numpy())
        obs = vr(M)
        null = np.array([vr(rng.permuted(M, axis=1)) for _ in range(NPERM)])
        z = (obs - null.mean()) / null.std(ddof=1)
        rows.append(dict(pair=name, hour=h, ndays=M.shape[0], vr=obs,
                         null_mean=null.mean(), null_sd=null.std(ddof=1), z=z))
    print(f"{name} done")

T = pd.DataFrame(rows)
T.to_csv("lens_poker/q08_vr_permute.csv", index=False)

print("\nsanity: the null should sit at 1.0 and have real spread")
print(f"  null_mean across cells: {T.null_mean.mean():.4f}  "
      f"(sd of null within a cell, typical: {T.null_sd.median():.4f})")

print("\n=== variance ratio by pair and hour ===")
print(T.pivot(index="pair", columns="hour", values="vr").round(3).to_string())
print("\n=== z vs shuffled null ===")
piv = T.pivot(index="pair", columns="hour", values="z")
print(piv.round(1).to_string())

print("\nby pair, pooled:")
print(T.groupby("pair").agg(vr=("vr", "mean"), z_mean=("z", "mean"),
                            z_min=("z", "min"), z_max=("z", "max")).round(3).to_string())

print("\n=== strongest mean-reversion cells ===")
print(T.nsmallest(10, "z")[["pair", "hour", "vr", "z", "ndays"]].round(3).to_string(index=False))
print("\n=== strongest trending cells ===")
print(T.nlargest(10, "z")[["pair", "hour", "vr", "z", "ndays"]].round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(13, 6))
im = ax.imshow(piv.values, aspect="auto", cmap="RdBu_r", vmin=-10, vmax=10)
ax.set_yticks(range(len(piv.index)))
ax.set_yticklabels(piv.index)
ax.set_xticks(range(24))
ax.set_xticklabels(piv.columns)
ax.set_xlabel("hour (UTC)")
ax.set_title("Ordering structure, distribution held fixed by permutation\n"
             "blue = mean-reverting hour, red = trending hour, white = no structure")
plt.colorbar(im, label="z vs shuffled null")
plt.tight_layout()
plt.savefig("lens_poker/q08_vr_permute.png", dpi=115)
