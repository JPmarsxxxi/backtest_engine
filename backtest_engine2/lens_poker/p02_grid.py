"""Poker lens, step 1a - hygiene. What grid is each instrument quoted on, per year?

p01's tick inference (median of diffs) aliases whenever the grid changes mid-sample,
which manufactured fake digit structure in 5 of 6 instruments. Establish the grid
first: decimals actually used, and the modal quoting increment in those units.
"""
import numpy as np, pandas as pd

D = "data"
SYMS = {"ec": "EURUSD", "jy": "USDJPY", "es": "S&P500", "nq": "Nasdaq100",
        "gc": "Gold", "cl": "WTI"}

def decimals(p):
    """smallest k with p*10^k integral for >=99.9% of rows"""
    for k in range(0, 8):
        y = p * (10.0 ** k)
        if np.mean(np.abs(y - np.rint(y)) < 1e-6) > 0.999:
            return k
    return None

out = []
for s, name in SYMS.items():
    d = pd.read_parquet(f"{D}/{s}_bid_1m.parquet", columns=["open_time", "close"]).dropna()
    d["open_time"] = pd.to_datetime(d["open_time"])
    d["year"] = d["open_time"].dt.year
    for yr, g in d.groupby("year"):
        p = g["close"].to_numpy()
        k = decimals(p)
        if k is None:
            out.append(dict(sym=s, name=name, year=int(yr), n=len(p), dec=None,
                            grid=np.nan, mode_inc=np.nan, frac_on_grid=np.nan)); continue
        x = np.rint(p * 10.0 ** k).astype(np.int64)
        dif = np.abs(np.diff(x)); dif = dif[dif > 0]
        mode_inc = int(pd.Series(dif).mode().iloc[0]) if len(dif) else 0
        # is the real grid coarser? gcd of a sample of increments
        g_ = np.gcd.reduce(dif[:200000]) if len(dif) else 0
        out.append(dict(sym=s, name=name, year=int(yr), n=len(p), dec=k,
                        grid=10.0 ** -k, mode_inc=mode_inc, gcd_inc=int(g_)))
r = pd.DataFrame(out)
r.to_csv("lens_poker/p02_grid.csv", index=False)
print(r.to_string(index=False))
