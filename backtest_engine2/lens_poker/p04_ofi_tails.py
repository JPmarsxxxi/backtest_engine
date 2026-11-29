"""Poker lens, step 3: the tails, not the mean.

A correlation of +0.00 next-minute does not rule out that the EXTREMES of one-sided
venue flow are followed by something. Two questions, one pass:
  (a) does extreme one-sided flow predict a REVERSAL (the chase-and-get-punished shape)?
  (b) does it predict the SIZE of the next move (the only thing measured to be forecastable)?
OFI is z-scored within instrument-day, so the per-era level bias cannot drive it.
"""
import numpy as np, pandas as pd, os

YEARS = {"GC": [2024, 2025], "EC": [2022, 2023], "CL": [2024, 2025], "JY": [2023, 2024]}
HOR = [1, 5, 15, 60]

out = []
for sym, yrs in YEARS.items():
    ds = []
    for yr in yrs:
        f = f"data/duka_mim/{sym}/{yr}.parquet"
        if not os.path.exists(f): continue
        d = pd.read_parquet(f).dropna()
        d["mid"] = (d.bid + d.ask) / 2
        tot = d.va + d.vb
        d["ofi"] = (d.va - d.vb) / tot.where(tot > 0)
        d["vol_tot"] = tot
        d["day"] = d.time.dt.date
        for h in HOR:
            d[f"f{h}"] = d.mid.shift(-h) / d.mid - 1.0
        ds.append(d)
    if not ds: continue
    d = pd.concat(ds, ignore_index=True).dropna(subset=["ofi"] + [f"f{h}" for h in HOR])
    g = d.groupby("day")["ofi"]
    d["z"] = (d.ofi - g.transform("mean")) / g.transform("std")
    d = d.replace([np.inf, -np.inf], np.nan).dropna(subset=["z"])
    d["dec"] = pd.qcut(d.z, 10, labels=False, duplicates="drop")
    sd = d["f5"].std()
    for dec, gg in d.groupby("dec"):
        rec = dict(sym=sym, dec=int(dec), n=len(gg), mean_z=gg.z.mean())
        for h in HOR:
            rec[f"fwd{h}_bp"] = gg[f"f{h}"].mean() * 1e4
            rec[f"t{h}"] = gg[f"f{h}"].mean() / (gg[f"f{h}"].std() / np.sqrt(len(gg)))
        rec["abs_f5_bp"] = gg["f5"].abs().mean() * 1e4
        out.append(rec)
r = pd.DataFrame(out)
r.to_csv("lens_poker/p04_ofi_tails.csv", index=False)
for sym in r.sym.unique():
    s = r[r.sym == sym]
    print(f"--- {sym} ---")
    print(s[["dec", "n", "mean_z", "fwd1_bp", "t1", "fwd5_bp", "t5", "fwd15_bp", "t15",
             "fwd60_bp", "t60", "abs_f5_bp"]].round(3).to_string(index=False))
    print()
