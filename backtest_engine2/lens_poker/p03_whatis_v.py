"""Poker lens, step 2: what ARE vb/va? Decide it from the data, not from a doc.

If they are aggressive buy/sell volume, imbalance (va-vb)/(va+vb) must move WITH the
same-minute return. If they are two symmetric quote-volume series, it is noise.
Also asks the only question that matters afterwards: does it predict the NEXT minute?
"""
import numpy as np, pandas as pd, glob, os

def load(sym, year):
    f = f"data/duka_mim/{sym}/{year}.parquet"
    if not os.path.exists(f): return None
    d = pd.read_parquet(f).dropna()
    d["mid"] = (d.bid + d.ask) / 2
    d["ret"] = d.mid.pct_change()
    tot = d.va + d.vb
    d["ofi"] = (d.va - d.vb) / tot.where(tot > 0)
    d["fwd"] = d.ret.shift(-1)
    return d.dropna(subset=["ret", "ofi", "fwd"])

rows = []
for sym in ["GC", "ES", "CL", "EC", "NQ", "JY"]:
    for f in sorted(glob.glob(f"data/duka_mim/{sym}/*.parquet")):
        yr = int(os.path.basename(f)[:4])
        d = load(sym, yr)
        if d is None or len(d) < 50_000: continue
        rows.append(dict(sym=sym, year=yr, n=len(d),
                         corr_same=d.ofi.corr(d.ret),
                         corr_next=d.ofi.corr(d.fwd),
                         corr_prev=d.ofi.corr(d.ret.shift(1)),
                         mean_ofi=d.ofi.mean(), sd_ofi=d.ofi.std()))
r = pd.DataFrame(rows)
r.to_csv("lens_poker/p03_ofi.csv", index=False)
print(r.round(4).to_string(index=False))
print()
print("pooled by symbol")
print(r.groupby("sym")[["corr_same", "corr_next", "corr_prev", "mean_ofi"]].mean().round(4).to_string())
