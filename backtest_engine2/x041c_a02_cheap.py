"""A02 on a CHEAP-ONLY universe — the one version never ruled out.

overnight_results.md reported "cheapest quartile cost 9.12 bp -> 1.27x". That number divides the
POOLED edge (all 45 names) by the CHEAP-quartile cost. Incoherent: you only earn the pooled edge if
you trade every name. This computes each symbol's OWN edge and OWN cost, then asks whether any
cost-ranked subset clears the bar.

Discovery sample only (<= 2024-12-31), same as the batch that produced overnight_results.md.
Stale opens removed, per-symbol ivol quintiles - identical construction to lens_overnight.py.
"""
import os
import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
CUTOFF = pd.Timestamp("2024-12-31")

eq = pd.read_parquet(os.path.join(DATA, "ftmo_equities.parquet"))
eq.index = pd.to_datetime(eq.index)
names = sorted({c[0] for c in eq.columns})

rows = []
for n in names:
    try:
        o, h, l, c = eq[(n, "open")], eq[(n, "high")], eq[(n, "low")], eq[(n, "close")]
    except KeyError:
        continue
    d = pd.DataFrame({"o": o, "h": h, "l": l, "c": c}).dropna()
    d = d[d.index <= CUTOFF]
    if len(d) < 500:
        continue
    pc = d["c"].shift(1)
    d["stale"] = (d["o"] == pc)
    d["ivol"] = (d["h"] - d["l"]) / d["c"] * 1e4
    d["on"] = (d["o"].shift(-1) / d["c"] - 1.0) * 1e4
    d["stale_next"] = d["stale"].shift(-1).fillna(True)
    d["name"] = n
    rows.append(d[["name", "ivol", "on", "stale_next"]])

panel = pd.concat(rows).dropna()
clean = panel[~panel["stale_next"]].copy()
clean["q"] = clean.groupby("name")["ivol"].transform(
    lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
top = clean[clean["q"] == 4]        # the tradable cell: highest same-day intraday vol

# ---- per-symbol EDGE in the top quintile ------------------------------------------------------
g = top.groupby("name")["on"]
edge = pd.DataFrame({"edge_bp": g.mean(), "sd": g.std(), "n": g.size()})
edge["t"] = edge.edge_bp / (edge.sd / np.sqrt(edge.n))

# ---- per-symbol COST (same construction as the batch) -----------------------------------------
sp = pd.read_parquet(os.path.join(DATA, "ftmo_equity_spread_profile.parquet"))
close_h = sp[sp.ny_hour.between(15, 16)].groupby("symbol").median_half_bp.median()
open_h = sp[sp.ny_hour.between(9, 10)].groupby("symbol").median_half_bp.median()
rt = (close_h + open_h).dropna().rename("rt_bp")

df = edge.join(rt, how="inner")
df["ratio"] = df.edge_bp / df.rt_bp
df = df.sort_values("rt_bp")

print(f"symbols with both edge and cost: {len(df)}")
print(f"\n{'sym':<7}{'edge bp':>9}{'t':>7}{'n':>7}{'rt bp':>8}{'edge/cost':>11}")
for s, r in df.iterrows():
    print(f"{s:<7}{r.edge_bp:>9.2f}{r.t:>7.2f}{int(r.n):>7}{r.rt_bp:>8.2f}{r.ratio:>10.2f}x")

print("\n" + "=" * 70)
print("Does a CHEAP-ONLY universe clear the bar?  (each subset trades only those names)")
print("=" * 70)
print(f"{'universe':<26}{'names':>6}{'edge bp':>10}{'cost bp':>9}{'edge/cost':>11}")
for k in (5, 8, 10, 15, 20, len(df)):
    sub = df.head(k)
    # edge of the subset = n-weighted mean of its members' edges (what you'd actually earn)
    e = np.average(sub.edge_bp, weights=sub.n)
    c = np.average(sub.rt_bp, weights=sub.n)
    lab = f"cheapest {k}" if k < len(df) else f"all {k}"
    print(f"{lab:<26}{k:>6}{e:>10.2f}{c:>9.2f}{e/c:>10.2f}x")

print("\nbar is 5x")
print(f"\nbest single symbol by ratio: ", end="")
b = df.ratio.idxmax()
print(f"{b}  {df.loc[b,'edge_bp']:+.2f} bp / {df.loc[b,'rt_bp']:.2f} bp = "
      f"{df.loc[b,'ratio']:.2f}x  (t {df.loc[b,'t']:+.2f})")

# is cheapness correlated with edge? (if cheap names have LESS edge, the idea is self-defeating)
print(f"\ncorr(cost, edge) across symbols: {df.rt_bp.corr(df.edge_bp):+.3f}")
print("  negative => cheap names also have smaller edge => no free lunch in going cheap")
