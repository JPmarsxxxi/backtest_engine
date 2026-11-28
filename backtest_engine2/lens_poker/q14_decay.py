"""Poker lens: the decay gate I skipped.

#019 tested US500 daily reversal on this exact data and killed it: strong 2000-2013,
negative across most of 2014-2025 - short-term reversal arbitraged out post-2010. My
q10 permutation test pooled all 26 years, so an effect that died in 2013 would still
report a large z. Every structure result from today has that weakness, FX included.

Same test, split by era. Shuffling stays WITHIN calendar year inside each era, so each
era is judged against its own volatility.

  early  2000-2013   the era #019 says the effect lived in
  late   2014-2026   the era we would actually trade

A result that only exists in 'early' is a rediscovery of a known kill.
"""
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

KS = [2, 3, 5, 10, 20]
NPERM = 300
SPLIT = 2014
rng = np.random.default_rng(53)

d = pd.read_parquet("data/ftmo_daily.parquet").sort_values(["symbol", "date"])
d["r"] = d.groupby("symbol").close.transform(lambda s: np.log(s).diff())
d = d.dropna(subset=["r"])
d["year"] = d.date.dt.year


def vr_z(r, years, k):
    n = len(r) // k * k
    if n < k * 30:
        return np.nan, np.nan
    x = r[:n]
    yr = years[:n]

    def vr(a):
        return a.reshape(-1, k).sum(1).var() / (k * a.var())

    obs = vr(x)
    idx = [np.flatnonzero(yr == y) for y in np.unique(yr)]
    null = np.empty(NPERM)
    for i in range(NPERM):
        a = x.copy()
        for ii in idx:
            a[ii] = rng.permutation(a[ii])
        null[i] = vr(a)
    return obs, (obs - null.mean()) / null.std(ddof=1)


rows = []
for sym, g in d.groupby("symbol"):
    for era, gg in [("early", g[g.year < SPLIT]), ("late", g[g.year >= SPLIT])]:
        if len(gg) < 700:
            continue
        r = gg.r.to_numpy()
        yy = gg.year.to_numpy()
        for k in KS:
            obs, z = vr_z(r, yy, k)
            rows.append(dict(symbol=sym, era=era, k=k, n=len(r), vr=obs, z=z))
T = pd.DataFrame(rows).dropna(subset=["z"])
T.to_csv("lens_poker/q14_decay.csv", index=False)

print(f"split at {SPLIT}.  early n/symbol ~{int(T[T.era=='early'].n.median())} days, "
      f"late ~{int(T[T.era=='late'].n.median())} days\n")

print("=== how much structure in each era? ===")
for era in ["early", "late"]:
    s = T[T.era == era]
    print(f"  {era:5s}: mean VR {s.vr.mean():.4f}   mean z {s.z.mean():+.2f}   "
          f"cells z<-2: {int((s.z < -2).sum()):3d}/{len(s)}   "
          f"cells z>+2: {int((s.z > 2).sum()):2d}")

print("\n=== the symbols that carried today's result ===")
watch = ["US500", "US100", "US30", "GER40", "JP225", "EU50", "UK100", "FRA40",
         "CADJPY", "AUDCAD", "CHFJPY", "EURJPY", "EURNZD", "GBPCHF", "CADCHF"]
p = T[T.symbol.isin(watch)].pivot_table(index="symbol", columns=["era", "k"], values="z")
print(p.round(1).to_string())

print("\n=== per symbol: mean z early vs late ===")
m = T.pivot_table(index="symbol", columns="era", values="z", aggfunc="mean")
m["change"] = m["late"] - m["early"]
m = m.sort_values("late")
print(m.round(2).to_string())

print("\n=== survivors: structure that is still there in the LATE era ===")
late = T[T.era == "late"]
surv = late[late.z < -2].sort_values("z")
print(surv[["symbol", "k", "vr", "z", "n"]].round(3).to_string(index=False)
      if len(surv) else "  NONE - every result today lived in the pre-2014 era")

fig, ax = plt.subplots(figsize=(10, 8))
ax.scatter(m["early"], m["late"], s=45, c="#3b6ea5")
for i, r in m.iterrows():
    ax.annotate(i, (r["early"], r["late"]), fontsize=6.5,
                xytext=(3, 2), textcoords="offset points")
lim = [min(m["early"].min(), m["late"].min()) - .5, max(m["early"].max(), m["late"].max()) + .5]
ax.plot(lim, lim, "k--", lw=1, label="no change")
ax.axhline(-2, c="r", ls=":", lw=1.2, label="still structured (z<-2)")
ax.axvline(0, c="k", lw=.8)
ax.axhline(0, c="k", lw=.8)
ax.set_xlabel("mean z, 2000-2013")
ax.set_ylabel("mean z, 2014-2026")
ax.set_title("Did the structure survive?  Points above the diagonal decayed.")
ax.legend(fontsize=9)
ax.grid(alpha=.25)
plt.tight_layout()
plt.savefig("lens_poker/q14_decay.png", dpi=115)
