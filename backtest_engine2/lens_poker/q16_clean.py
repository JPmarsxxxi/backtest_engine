"""Poker lens: redo the daily work on weekday-clean data.

ftmo_daily carries partial SUNDAY sessions - 39,304 rows file-wide, 6.7% of US500 and
14.9% of EURUSD - with roughly half the volatility of a real session (US500 sd 58.9bp vs
~120bp). A partial bar followed by a full one manufactures negative autocorrelation, and
negative autocorrelation is exactly what q10/q14 reported and q15 tried to trade.

Everything here drops non-weekday rows FIRST and recomputes returns after, so a
Friday->Monday move is one return rather than two.

Reruns, on clean data:
  A  the variance-ratio permutation test by era (was q14)
  B  the naive reversal with measured costs, plus the weekend / concentration / beta
     checks (was q15)
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPLIT = 2014
KS = [2, 3, 5, 10, 20]
NPERM = 300
IDX = ["US500", "US100", "US30", "GER40", "FRA40", "AUS200", "JP225", "EU50", "UK100"]
rng = np.random.default_rng(67)

raw = pd.read_parquet("data/ftmo_daily.parquet")
raw = raw[raw.date.dt.dayofweek < 5]                      # <-- the fix
d = raw.sort_values(["symbol", "date"]).copy()
d["r"] = d.groupby("symbol").close.transform(lambda s: np.log(s).diff()) * 1e4
d = d.dropna(subset=["r"])
d["year"] = d.date.dt.year
print(f"weekday-only: {len(d):,} rows, {d.symbol.nunique()} symbols\n")


def vr_z(r, years, k):
    n = len(r) // k * k
    if n < k * 30:
        return np.nan, np.nan
    x, yr = r[:n], years[:n]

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
        r, yy = gg.r.to_numpy(), gg.year.to_numpy()
        for k in KS:
            obs, z = vr_z(r, yy, k)
            rows.append(dict(symbol=sym, era=era, k=k, vr=obs, z=z, n=len(r)))
T = pd.DataFrame(rows).dropna(subset=["z"])
T.to_csv("lens_poker/q16_decay_clean.csv", index=False)

print("=== A. structure by era, WEEKDAY-CLEAN ===")
for era in ["early", "late"]:
    s = T[T.era == era]
    print(f"  {era:5s}: cells {len(s):3d}  mean VR {s.vr.mean():.4f}  mean z {s.z.mean():+.2f}  "
          f"z<-2 {int((s.z<-2).sum()):3d}  z>+2 {int((s.z>2).sum()):2d}   "
          f"(expected by chance {len(s)*0.0228:.1f})")

print("\n  US500, the #019 instrument:")
print(T[T.symbol == "US500"].pivot(index="k", columns="era", values="vr").round(3).to_string())
print(T[T.symbol == "US500"].pivot(index="k", columns="era", values="z").round(2).to_string())

print("\n  lag-1 autocorrelation, late era, clean vs contaminated:")
dirty = pd.read_parquet("data/ftmo_daily.parquet").sort_values(["symbol", "date"])
dirty["r"] = dirty.groupby("symbol").close.transform(lambda s: np.log(s).diff())
for p in IDX + ["EURUSD", "GBPUSD"]:
    a = d[(d.symbol == p) & (d.year >= SPLIT)].r
    b = dirty[(dirty.symbol == p) & (dirty.date.dt.year >= SPLIT)].r.dropna()
    if len(a) > 500:
        print(f"    {p:7s} clean {a.autocorr(1):+.4f}   with Sunday bars {b.autocorr(1):+.4f}")

# ---------------- B. the strategy, clean ----------------------------------------
specs = pd.read_parquet("data/ftmo_specs.parquet").set_index("symbol")
sp = pd.read_parquet("lens_poker/q12_index_spreads.parquet")
half = sp.groupby("panel").med_half_bp.median()
ftmo_of = sp.drop_duplicates("panel").set_index("panel").symbol.to_dict()


_lastpx = d.sort_values("date").groupby("symbol").close.last()


def swap_sides(panel):
    """per-side swap in bp/night. specs.price is 0 for symbols the snapshot could not
    quote (market shut), which silently zeroed swap for 5 indices - fall back to the
    panel's own last close, and shout if it is still unusable."""
    sym = ftmo_of.get(panel)
    if sym is None or sym not in specs.index:
        print(f"    WARNING {panel}: no spec, swap not charged")
        return 0.0, 0.0
    point = float(specs.loc[sym, "point"])
    price = float(specs.loc[sym, "price"])
    if price <= 0:
        price = float(_lastpx.get(panel, np.nan))
    if not np.isfinite(price) or price <= 0:
        print(f"    WARNING {panel}: no price, swap not charged")
        return 0.0, 0.0
    return (float(specs.loc[sym, "swap_long"]) * point / price * 1e4,
            float(specs.loc[sym, "swap_short"]) * point / price * 1e4)


def sharpe(x):
    return x.mean() / x.std() * np.sqrt(252) if len(x) > 20 and x.std() > 0 else np.nan


print("\n\n=== B. naive reversal on clean data, measured costs, 2014-2026 ===")
out, panels = [], {}
for p in IDX:
    g = d[(d.symbol == p) & (d.year >= SPLIT)].copy()
    if len(g) < 500 or p not in half.index:
        continue
    g["pos"] = -np.sign(g.r)
    g["fwd"] = g.r.shift(-1)
    g["gross"] = g.pos * g.fwd
    hb = float(half[p])
    g["turn"] = g.pos.diff().abs().fillna(2.0)
    sl, ss = swap_sides(p)
    g["net"] = g.gross - g.turn * hb + np.where(g.pos > 0, sl, ss)
    g = g.dropna(subset=["fwd"])
    panels[p] = g
    b, a, rr, pv, se = stats.linregress(g.fwd, g.net)
    ex = g[~g.year.isin([2020, 2022])]
    out.append(dict(panel=p, rho1=g.r.autocorr(1), gross=g.gross.mean(), net=g.net.mean(),
                    net_sh=sharpe(g.net), beta=b, corr=rr,
                    alpha_pct_yr=a * 252 / 100,
                    net_ex2020_22=ex.net.mean(), sh_ex=sharpe(ex.net),
                    yrs_pos=int((g.groupby("year").gross.mean() > 0).sum()),
                    yrs=g.year.nunique()))
B = pd.DataFrame(out).set_index("panel")
print(B.round(3).to_string())

print("\n=== CHECK 1 (clean): by weekday the signal is formed ===")
for p in ["US500", "US100", "EU50"]:
    if p not in panels:
        continue
    g = panels[p]
    t = g.groupby(g.date.dt.dayofweek).agg(n=("gross", "size"), gross=("gross", "mean"),
                                           net=("net", "mean"))
    t.index = [["Mon", "Tue", "Wed", "Thu", "Fri"][i] for i in t.index]
    print(f"\n  {p}:")
    print(t.round(2).to_string())

print("\n=== CHECK 2 (clean): per year, gross bp/day ===")
Y = pd.DataFrame({p: g.groupby("year").gross.mean() for p, g in panels.items()})
print(Y.round(2).to_string())

fig, ax = plt.subplots(figsize=(11, 6))
for p, g in panels.items():
    ax.plot(g.date, g.net.cumsum() / 100, lw=1.2, label=p)
ax.axhline(0, c="k", lw=1)
ax.set_ylabel("cumulative net return (%)")
ax.set_title("Naive daily reversal on WEEKDAY-CLEAN data, measured costs, 2014-2026")
ax.legend(fontsize=8, ncol=3)
ax.grid(alpha=.25)
plt.tight_layout()
plt.savefig("lens_poker/q16_clean.png", dpi=115)
