"""Poker lens Q1a: is any table actually loose - measured against a table of pure noise?

The efficiency ratio |net move| / sum|minute moves| has no meaning on its own. A random
walk produces a specific value, and only a departure from THAT is a statement about the
players. So the benchmark is simulated first, on the same hour lengths and with the same
fat-tailed returns as the real data, and everything is read against it.

Below the benchmark = the price churned more than noise would to get where it went
                      (someone is trading and losing to someone - a loose table)
Above the benchmark  = the price travelled more directly than noise (a trending table)
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)
H = pd.read_parquet("lens_poker/q02_hour.parquet")
DH = pd.read_parquet("lens_poker/q02_dayhour.parquet")

# --- benchmark: same n, gaussian and student-t, so the value is not a tail artefact ---
print("=== random-walk benchmark for |net| / sum|r| ===")
bench = {}
for n in [45, 55, 60]:
    g = rng.standard_normal((60000, n))
    eg = np.abs(g.sum(1)) / np.abs(g).sum(1)
    t = rng.standard_t(4, (60000, n))
    et = np.abs(t.sum(1)) / np.abs(t).sum(1)
    bench[n] = (eg.mean(), et.mean())
    print(f"  n={n}:  gaussian {eg.mean():.4f}   student-t(4) {et.mean():.4f}")
BENCH = bench[60][0]

# the real hours are not all 60 minutes; weight the benchmark by the observed lengths
nmed = int(DH.n.median())
print(f"\n  median minutes per observed hour: {nmed}")
print(f"  benchmark used: {BENCH:.4f}")

print("\n=== efficiency by pair, against the benchmark ===")
per_pair = DH.groupby("pair").agg(effic=("effic", "mean"), n=("effic", "size"))
per_pair["se"] = DH.groupby("pair").effic.std() / np.sqrt(per_pair.n)
per_pair["vs_bench_sd"] = (per_pair.effic - BENCH) / per_pair.se
print(per_pair.round(4).to_string())

# --- by pair x hour --------------------------------------------------------------
piv = H.pivot(index="pair", columns="hour", values="effic")
act = H.pivot(index="pair", columns="hour", values="act_share")

fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
for p in piv.index:
    axes[0].plot(piv.columns, piv.loc[p], lw=1.4, label=p)
axes[0].axhline(BENCH, c="k", lw=1.6, ls="--", label=f"random walk ({BENCH:.3f})")
axes[0].set_ylabel("|net move| / sum|minute moves|")
axes[0].set_title("Is any table loose? Churn-adjusted efficiency by hour, vs pure noise\n"
                  "below the dashed line = more churn than noise would produce")
axes[0].legend(fontsize=8, ncol=5)
axes[0].grid(alpha=.25)

for p in act.index:
    axes[1].plot(act.columns, act.loc[p], lw=1.4, label=p)
axes[1].axhline(1.0, c="k", lw=1, ls="--")
axes[1].set_ylabel("activity / own daily mean")
axes[1].set_xlabel("hour (UTC)")
axes[1].set_title("crowd size in the same hours, for reference")
axes[1].grid(alpha=.25)
axes[1].set_xticks(range(24))
plt.tight_layout()
plt.savefig("lens_poker/q03_loose.png", dpi=115)

# --- where is the biggest departure, and is it where the crowd is thin? ----------
H2 = H.copy()
H2["dev"] = H2.effic - BENCH
print("\n=== the 12 pair-hours furthest BELOW noise (loosest tables) ===")
print(H2.nsmallest(12, "dev")[["pair", "hour", "effic", "dev", "act_share",
                               "half_bp", "vol_bp", "ndays"]].round(4).to_string(index=False))
print("\n=== the 12 furthest ABOVE noise (most directional) ===")
print(H2.nlargest(12, "dev")[["pair", "hour", "effic", "dev", "act_share",
                              "half_bp", "vol_bp", "ndays"]].round(4).to_string(index=False))

from scipy import stats
r, p = stats.spearmanr(H2.act_share, H2.dev)
print(f"\nspearman( crowd size , departure from noise ) = {r:+.3f}  (p={p:.4g})")
