"""Poker lens: the three checks that could kill the index 1-day reversal.

VR(2) = 1 + rho1, so the surviving structure IS lag-1 daily autocorrelation, and it is
harvested with a ONE-day hold and daily turnover - not a two-day hold.

Signal is deliberately the crudest thing that expresses it, with zero fitted parameters:
    pos_t = -sign(r_t),  held from close t to close t+1
so nothing here can be tuned or overfit. If it needs tuning to work, it does not work.

  CHECK 1  weekend. A Friday signal is held across the weekend. If the edge lives there
           it is a weekend effect, not daily reversal.
  CHECK 2  concentration. Per-year, and with 2020 and 2022 removed. An edge carried by
           two crisis years is not tradeable.
  CHECK 3  beta. #019's long-only rescue died exactly here. Regress on buy-and-hold.

Costs: measured half-spread (q12) charged on position CHANGES only, plus per-side swap
from the account spec charged every night held. Index commission is $0 (verified on
US500 only - the others are floors).
"""
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SPLIT = 2014
IDX = ["US500", "US100", "US30", "GER40", "FRA40", "AUS200", "JP225", "SWI20", "EU50", "UK100"]

specs = pd.read_parquet("data/ftmo_specs.parquet").set_index("symbol")
sp = pd.read_parquet("lens_poker/q12_index_spreads.parquet")
half = sp.groupby("panel").med_half_bp.median()
ftmo_of = sp.drop_duplicates("panel").set_index("panel").symbol.to_dict()

d = pd.read_parquet("data/ftmo_daily.parquet").sort_values(["symbol", "date"])
d["r"] = d.groupby("symbol").close.transform(lambda s: np.log(s).diff()) * 1e4   # bp


def swap_sides(panel):
    sym = ftmo_of.get(panel)
    if sym is None or sym not in specs.index:
        return np.nan, np.nan
    point = float(specs.loc[sym, "point"])
    price = float(specs.loc[sym, "price"])
    if price <= 0:
        return np.nan, np.nan
    return (float(specs.loc[sym, "swap_long"]) * point / price * 1e4,
            float(specs.loc[sym, "swap_short"]) * point / price * 1e4)


def build(panel):
    g = d[(d.symbol == panel)].dropna(subset=["r"]).copy()
    g = g[g.date.dt.year >= SPLIT]
    if len(g) < 500 or panel not in half.index:
        return None
    g["pos"] = -np.sign(g.r)                       # signal from close t
    g["fwd"] = g.r.shift(-1)                       # earned close t -> close t+1
    g["gross"] = g.pos * g.fwd
    hb = float(half[panel])
    g["turn"] = g.pos.diff().abs().fillna(2.0)     # units traded at close t
    sl, ss = swap_sides(panel)
    if not np.isfinite(sl):
        sl = ss = 0.0
    g["swap"] = np.where(g.pos > 0, sl, ss)        # negative = charged
    g["net"] = g.gross - g.turn * hb + g.swap
    g["dow"] = g.date.dt.dayofweek
    g["nextdate"] = g.date.shift(-1)
    g["gap_days"] = (g.nextdate - g.date).dt.days
    return g.dropna(subset=["fwd"])


def sharpe(x):
    return x.mean() / x.std() * np.sqrt(252) if len(x) > 20 and x.std() > 0 else np.nan


print("=== the strategy, 2014-2026, measured costs ===")
rows, panels = [], {}
for p in IDX:
    g = build(p)
    if g is None:
        print(f"  {p}: skipped"); continue
    panels[p] = g
    rows.append(dict(panel=p, n=len(g), rho1=g.r.autocorr(1),
                     gross_bp=g.gross.mean(), net_bp=g.net.mean(),
                     gross_sh=sharpe(g.gross), net_sh=sharpe(g.net),
                     half_bp=float(half[p]), swap_l=swap_sides(p)[0],
                     turn_per_day=g.turn.mean()))
R = pd.DataFrame(rows).set_index("panel")
print(R.round(3).to_string())

print("\n\n=== CHECK 1: is it a weekend effect? (by weekday the signal is formed) ===")
for p in ["US500", "US100", "GER40"]:
    g = panels.get(p)
    if g is None:
        continue
    t = g.groupby("dow").agg(n=("gross", "size"), gross_bp=("gross", "mean"),
                             net_bp=("net", "mean"))
    t.index = ["Mon", "Tue", "Wed", "Thu", "Fri"][:len(t)]
    print(f"\n  {p}:")
    print(t.round(2).to_string())
    w = g[g.gap_days > 1]
    nw = g[g.gap_days <= 1]
    print(f"    holds spanning a weekend : n={len(w):4d}  gross {w.gross.mean():+.2f} bp")
    print(f"    holds within the week    : n={len(nw):4d}  gross {nw.gross.mean():+.2f} bp")

print("\n\n=== CHECK 2: concentration by year ===")
yr = {}
for p, g in panels.items():
    yr[p] = g.groupby(g.date.dt.year).gross.mean()
Y = pd.DataFrame(yr).round(2)
print(Y.to_string())
print("\n  years positive (gross), per panel:")
print((Y > 0).sum().to_string())
print("\n  excluding 2020 and 2022:")
for p, g in panels.items():
    ex = g[~g.date.dt.year.isin([2020, 2022])]
    print(f"    {p:7s} gross {ex.gross.mean():+.2f} bp (all years {g.gross.mean():+.2f})  "
          f"net {ex.net.mean():+.2f}  sh_net {sharpe(ex.net):+.2f}")

print("\n\n=== CHECK 3: alpha / beta vs buy-and-hold ===")
for p, g in panels.items():
    mkt = g.fwd.to_numpy()
    for label, series in [("gross", g.gross.to_numpy()), ("net", g.net.to_numpy())]:
        b, a, r_, pv, se = stats.linregress(mkt, series)
        if label == "net":
            print(f"  {p:7s} beta {b:+.3f}  corr {r_:+.3f}  "
                  f"alpha {a:+.3f} bp/day = {a*252/100:+.2f} %/yr  "
                  f"t_alpha {a/ (series.std()/np.sqrt(len(series))):+.2f}")

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
for p, g in panels.items():
    axes[0].plot(g.date, g.net.cumsum() / 100, lw=1.1, label=p)
axes[0].axhline(0, c="k", lw=1)
axes[0].set_ylabel("cumulative net return (%)")
axes[0].set_title("pos = -sign(yesterday), 1-day hold, measured costs, 2014-2026")
axes[0].legend(fontsize=7, ncol=2)
axes[0].grid(alpha=.25)
Y.T.plot(kind="bar", ax=axes[1], legend=False, width=.85)
axes[1].axhline(0, c="k", lw=1)
axes[1].set_ylabel("gross bp/day")
axes[1].set_title("by year - is it carried by 2020 and 2022?")
axes[1].tick_params(axis="x", labelsize=7)
plt.tight_layout()
plt.savefig("lens_poker/q15_checks.png", dpi=115)
