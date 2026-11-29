"""Poker lens: the one channel p09 leaves open in the frozen corner.

p09 bounded what a major's OWN recent returns can deliver in the 12-15 UTC seats: ~1.7%
capture against a ~17.5% requirement. Information from outside the pair is untouched by
that bound. The cheapest such information already on disk is the US index quote stream,
which trades in the same minutes.

Question: does the index lead the majors during the overlap, by enough to clear the rake?

The bar is not "is the IC significant" - it is "does the IC clear 5x the rake". For a
linear rule the edge per trade is about IC * sigma_h, and the rake is fixed per trade, so
    required IC(h) = 5 * rake / sigma_h
and because sigma grows with sqrt(h) while the rake does not, SHORTER horizons need a
BIGGER IC. Both sides are reported at every horizon so the comparison is like-for-like.
"""
import numpy as np
import pandas as pd

FX = {"ec": "EURUSD", "bp": "GBPUSD", "jy": "USDJPY"}
RAKE_BP = {"EURUSD": 0.519, "GBPUSD": 0.598, "USDJPY": 0.686}   # from p05, spread+commission
LEAD = "es"                                                      # S&P 500 index quotes
HOURS = [12, 13, 14, 15]
KS = [1, 5, 15]          # lookback on the leader, minutes
HS = [5, 15, 30, 60]     # forward horizon on the major, minutes


def load_mid(sym):
    b = pd.read_parquet(f"data/{sym}_bid_1m.parquet", columns=["open_time", "close"])
    a = pd.read_parquet(f"data/{sym}_ask_1m.parquet", columns=["open_time", "close"])
    d = b.merge(a, on="open_time", suffixes=("_b", "_a")).dropna()
    d["open_time"] = pd.to_datetime(d["open_time"])
    d = d.set_index("open_time").sort_index()
    return np.log((d.close_b + d.close_a) / 2).rename(sym)


lead = load_mid(LEAD)
print(f"leader {LEAD}: {len(lead):,} minutes, "
      f"{sorted(lead.index.year.unique())}")

rows = []
for sym, name in FX.items():
    fx = load_mid(sym)
    j = pd.concat([fx, lead], axis=1, join="inner").dropna()
    j = j[j.index.hour.isin(HOURS)]
    if len(j) < 20000:
        print(f"  {name}: only {len(j)} overlapping minutes - skipped")
        continue
    yrs = sorted(j.index.year.unique())
    for k in KS:
        x = j[LEAD].diff(k)
        for h in HS:
            y = j[sym].shift(-h) - j[sym]
            # keep the forward window inside the same hour block
            ok = x.notna() & y.notna()
            xi, yi = x[ok], y[ok]
            if len(xi) < 5000:
                continue
            ic = np.corrcoef(xi, yi)[0, 1]
            sig_h = yi.std() * 1e4
            req = 5 * RAKE_BP[name] / sig_h
            rows.append(dict(pair=name, k=k, h=h, n=len(xi), ic=ic,
                             t=ic * np.sqrt(len(xi)), sigma_h_bp=sig_h,
                             required_ic=req, ratio=ic / req, years=len(yrs)))

r = pd.DataFrame(rows)
r.to_csv("lens_poker/p10_crossasset.csv", index=False)
pd.set_option("display.width", 200)
print("\n=== does the index lead the majors in the overlap? ===")
print("(ratio >= 1 means the IC clears 5x the rake; that is the whole test)")
print(r[["pair", "k", "h", "n", "ic", "t", "sigma_h_bp", "required_ic", "ratio"]]
      .round(4).to_string(index=False))
print("\nbest cell by ratio:")
print(r.loc[r.ratio.abs().idxmax()].round(4).to_string())
print(f"\ncells clearing the bar: {(r.ratio.abs() >= 1).sum()} of {len(r)}")
print(f"max |IC| anywhere: {r.ic.abs().max():.4f}   "
      f"min required IC anywhere: {r.required_ic.min():.4f}")
