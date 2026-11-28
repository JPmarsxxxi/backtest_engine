"""Is 2.86x enough? Answer it in money and in significance, not by citing the bar.

The cheapest-5 A02 book: what does it actually earn, and is the edge even established once you
account for the 5 names moving together (statistician F3, effective sample size)?
"""
import os
import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
CUTOFF = pd.Timestamp("2024-12-31")
CHEAP5 = ["AAPL", "MSFT", "NVDA", "TSLA", "AMZN"]

eq = pd.read_parquet(os.path.join(DATA, "ftmo_equities.parquet"))
eq.index = pd.to_datetime(eq.index)

rows = []
for n in CHEAP5:
    o, h, l, c = eq[(n, "open")], eq[(n, "high")], eq[(n, "low")], eq[(n, "close")]
    d = pd.DataFrame({"o": o, "h": h, "l": l, "c": c}).dropna()
    d = d[d.index <= CUTOFF]
    pc = d["c"].shift(1)
    d["stale_next"] = (d["o"] == pc).shift(-1).fillna(True)
    d["ivol"] = (d["h"] - d["l"]) / d["c"] * 1e4
    d["on"] = (d["o"].shift(-1) / d["c"] - 1.0) * 1e4
    d["name"] = n
    rows.append(d[["name", "ivol", "on", "stale_next"]].dropna())

p = pd.concat(rows)
p = p[~p.stale_next].copy()
p["q"] = p.groupby("name")["ivol"].transform(lambda s: pd.qcut(s, 5, labels=False,
                                                               duplicates="drop"))
top = p[p.q == 4].copy()

COST = 6.06                      # bp round trip, n-weighted across the 5
top["net"] = top.on - COST

print(f"cheapest-5 A02, top ivol quintile, discovery sample")
print(f"trades: {len(top):,}   days: {top.index.nunique():,}   "
      f"years: {(top.index.max()-top.index.min()).days/365.25:.1f}")
print(f"gross {top.on.mean():+.2f} bp | cost {COST:.2f} | NET {top.net.mean():+.2f} bp/trade")

# ---- naive significance -----------------------------------------------------------------------
t_naive = top.net.mean() / (top.net.std() / np.sqrt(len(top)))
print(f"\nnaive t on NET: {t_naive:+.2f}  (n={len(top):,} rows)")

# ---- effective sample size: the 5 names move together ------------------------------------------
w = top.pivot_table(index=top.index, columns="name", values="net")
cm = w.corr()
rho = (cm.values[np.triu_indices_from(cm.values, 1)]).mean()
k = w.notna().sum(axis=1).mean()          # avg names firing per day
n_days = w.notna().any(axis=1).sum()
# variance inflation for averaging k correlated series
infl = 1 + (k - 1) * rho
n_eff = len(top) / infl
t_eff = t_naive / np.sqrt(infl)
print(f"mean pairwise corr of same-day net returns: {rho:+.3f}")
print(f"avg names firing per day: {k:.2f}   distinct days: {n_days:,}")
print(f"variance inflation: {infl:.2f}x  ->  effective n {n_eff:,.0f}  (from {len(top):,})")
print(f"DEFLATED t: {t_eff:+.2f}")

# ---- what it earns ------------------------------------------------------------------------------
per_day = w.mean(axis=1).dropna()          # equal weight across whatever fired that night
ann_trades = len(per_day) / ((top.index.max()-top.index.min()).days/365.25)
mu = per_day.mean(); sd = per_day.std()
sharpe = mu/sd*np.sqrt(ann_trades)
print(f"\nas a book (equal-weight across names firing, full size each night):")
print(f"  nights traded/yr: {ann_trades:.0f}")
print(f"  mean {mu:+.2f} bp/night, sd {sd:.1f} bp")
print(f"  annualised return {mu*ann_trades/100:+.2f}%   Sharpe {sharpe:+.2f}")
print(f"\nFTMO lever bar is ~1.3 Sharpe.")
