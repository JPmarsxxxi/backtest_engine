"""Poker lens Q1f: is the mean reversion microstructure noise, or a real effect?

q08 found VR < 1 nearly everywhere, deepest at hour 21-22. Two competing readings:

  NOISE  quote noise induces negative autocorrelation even in mids, and it scales with
         the spread. The audited spread table (q06) says hour 21 is the widest hour of
         every pair, by 2-3.3x. If VR depression tracks the spread, that is what we are
         looking at.
  REAL   genuine reversion should survive a coarser sampling base, where noise is a much
         smaller share of variance.

Test 1: regress (1 - VR) on the measured half-spread across all pair-hour cells.
Test 2: rebuild VR from a 5-min base against 25-min aggregates and see what is left.

Context that decides how much this matters either way: #027-#030 already established FX
intraday reversion as real but uneconomic, with a gross ZERO-SPREAD ceiling of
+0.057bp/signal. If this is that effect, it is a closed arc.
"""
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAIRS = {"EC": "EURUSD", "BP": "GBPUSD", "AD": "AUDUSD", "NZ": "NZDUSD",
         "CD": "USDCAD", "SF": "USDCHF", "JY": "USDJPY", "ME": "USDMXN"}
MIN_YEAR = 2015
NPERM = 120
rng = np.random.default_rng(31)

V = pd.read_csv("lens_poker/q08_vr_permute.csv")
S = pd.read_parquet("lens_poker/q06_spreads.parquet")
m = V.merge(S[["pair", "hour", "half_bp"]], on=["pair", "hour"], how="left")

print("=== test 1: does the reversion track the spread? ===")
m["depress"] = 1.0 - m.vr
r, p = stats.spearmanr(m.half_bp, m.depress)
print(f"  spearman( half-spread , 1-VR ) = {r:+.3f}  (p={p:.3g})   n={len(m)}")
# within pair, so it is not just cross-pair level differences doing the work
within = []
for pair, g in m.groupby("pair"):
    if len(g) > 10:
        rr, pp = stats.spearmanr(g.half_bp, g.depress)
        within.append(dict(pair=pair, rho=rr, p=pp, n=len(g)))
w = pd.DataFrame(within)
print("\n  within each pair (across its own hours):")
print(w.round(3).to_string(index=False))
print(f"\n  mean within-pair rho: {w.rho.mean():+.3f}   "
      f"{(w.rho > 0).sum()} of {len(w)} pairs positive")

# --- test 2: coarser base ------------------------------------------------------
def vr_from(M, k):
    r1 = M.ravel()
    r5 = M.reshape(M.shape[0], M.shape[1] // k, k).sum(axis=2).ravel()
    return r5.var() / (k * r1.var())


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
    d["mi"] = d["time"].dt.minute
    lm = np.log((d.bid + d.ask) / 2)

    # 5-minute base returns inside each hour -> 11 per hour, aggregate to 25 min (k=5 -> 2 blocks)
    f5 = d[d.mi % 5 == 0].copy()
    f5["r5"] = lm[d.mi % 5 == 0].diff() * 1e4
    nb = (f5.date != f5.date.shift()) | (f5.hour != f5.hour.shift())
    f5.loc[nb, "r5"] = np.nan
    f5 = f5.dropna(subset=["r5"])

    for h in range(24):
        gh = f5[f5.hour == h]
        cnt = gh.groupby("date").r5.size()
        good = cnt[cnt >= 10].index
        if len(good) < 200:
            continue
        M = np.vstack(gh[gh.date.isin(good)].groupby("date").r5
                      .apply(lambda x: x.to_numpy()[:10]).to_numpy())
        obs = vr_from(M, 5)
        null = np.array([vr_from(rng.permuted(M, axis=1), 5) for _ in range(NPERM)])
        z = (obs - null.mean()) / null.std(ddof=1)
        rows.append(dict(pair=name, hour=h, vr5=obs, z5=z, ndays=M.shape[0]))
    print(f"  {name} coarse done")

C = pd.DataFrame(rows)
C.to_csv("lens_poker/q09_coarse.csv", index=False)
both = m.merge(C, on=["pair", "hour"], how="inner")

print("\n=== test 2: VR at a 1-min base vs a 5-min base ===")
print(f"  1-min base : mean VR {both.vr.mean():.4f}   mean z {both.z.mean():+.2f}   "
      f"cells with z<-2: {(both.z < -2).sum()} of {len(both)}")
print(f"  5-min base : mean VR {both.vr5.mean():.4f}   mean z {both.z5.mean():+.2f}   "
      f"cells with z5<-2: {(both.z5 < -2).sum()} of {len(both)}")

print("\n  hour 21-22 specifically:")
print(both[both.hour.isin([21, 22])][["pair", "hour", "half_bp", "vr", "z", "vr5", "z5"]]
      .round(3).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
for pair, g in both.groupby("pair"):
    axes[0].scatter(g.half_bp, g.depress, s=28, label=pair, alpha=.8)
axes[0].set_xlabel("measured half-spread (bp)")
axes[0].set_ylabel("1 - VR  (reversion)")
axes[0].set_title(f"does reversion track the spread?  rho={r:+.2f}")
axes[0].legend(fontsize=7, ncol=2)
axes[0].grid(alpha=.25)
axes[1].scatter(both.z, both.z5, s=28, c="#3b6ea5")
lim = [min(both.z.min(), both.z5.min()) - 1, max(both.z.max(), both.z5.max()) + 1]
axes[1].plot(lim, lim, "k--", lw=1)
axes[1].axhline(0, c="k", lw=.8)
axes[1].axvline(0, c="k", lw=.8)
axes[1].set_xlabel("z, 1-min base")
axes[1].set_ylabel("z, 5-min base")
axes[1].set_title("does the reversion survive a coarser base?")
axes[1].grid(alpha=.25)
plt.tight_layout()
plt.savefig("lens_poker/q09_noise.png", dpi=115)
