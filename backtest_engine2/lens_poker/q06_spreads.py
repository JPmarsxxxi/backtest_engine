"""Poker lens: one audited spread table, built on its own.

Two earlier scripts disagreed about spreads (q02 gave USDMXN 0.0, q05 gave NZDUSD 0.0),
while the raw files are clean in both cases. Rather than patch either, rebuild the
measurement standalone with the checks printed, and let everything downstream read this.

Sanity checks printed per pair so a zero can never pass silently again.
"""
import glob
import os

import numpy as np
import pandas as pd

PAIRS = {"EC": "EURUSD", "BP": "GBPUSD", "AD": "AUDUSD", "NZ": "NZDUSD",
         "CD": "USDCAD", "SF": "USDCHF", "JY": "USDJPY", "ME": "USDMXN"}
MIN_YEAR = 2015

out = []
for sym, name in PAIRS.items():
    files = [f for f in sorted(glob.glob(f"data/duka_mim/{sym}/*.parquet"))
             if int(os.path.basename(f)[:4]) >= MIN_YEAR]
    d = pd.concat([pd.read_parquet(f, columns=["time", "bid", "ask"]) for f in files],
                  ignore_index=True)
    d["time"] = pd.to_datetime(d["time"])
    d = d[(d.bid > 0) & (d.ask > d.bid)]
    d = d[d["time"].dt.dayofweek < 5]
    mid = (d.bid + d.ask).to_numpy() / 2
    hb = (d.ask.to_numpy() - d.bid.to_numpy()) / mid * 1e4 / 2
    hr = d["time"].dt.hour.to_numpy()

    assert np.isfinite(hb).all(), f"{name}: non-finite half-spread"
    assert (hb > 0).all(), f"{name}: non-positive half-spread"
    print(f"{name}: n={len(hb):,}  median half {np.median(hb):.4f}bp  "
          f"min {hb.min():.4f}  max {hb.max():.2f}  years={len(files)}")

    for h in range(24):
        x = hb[hr == h]
        if len(x) < 1000:
            continue
        out.append(dict(pair=name, hour=h, n=len(x),
                        half_bp=float(np.median(x)),
                        p25=float(np.percentile(x, 25)),
                        p75=float(np.percentile(x, 75))))

S = pd.DataFrame(out)
S.to_parquet("lens_poker/q06_spreads.parquet", index=False)
print("\n=== median half-spread (bp) by pair and hour ===")
piv = S.pivot(index="pair", columns="hour", values="half_bp")
print(piv.round(3).to_string())
print("\nany zero cells:", int((piv == 0).sum().sum()))
print("\nby pair: median / min hour / max hour")
z = pd.DataFrame({"median": piv.median(axis=1), "cheapest_hour": piv.idxmin(axis=1),
                  "cheapest": piv.min(axis=1), "dearest_hour": piv.idxmax(axis=1),
                  "dearest": piv.max(axis=1)})
z["ratio"] = z.dearest / z.cheapest
print(z.round(3).to_string())
