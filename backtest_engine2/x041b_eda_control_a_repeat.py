"""Control A, firmed up: 25 bootstrap draws per day instead of 1.

A single draw per day gave 1.42x on one seed and 1.55x on another - the NULL itself is noisy,
so a single-draw point estimate is not a number worth quoting. Average the null over many draws
per day, and report the spread.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BLOCK, DRAWS = 30, 25
rng = np.random.default_rng(11)

files = sorted(glob.glob(os.path.join(DATA, "duka_eurusd_days", "*.parquet")))
files = [f for f in files if os.path.getsize(f) > 2000][-500:]
d = pd.concat([pd.read_parquet(f) for f in files])
d = d[~d.index.duplicated(keep="first")].sort_index()
d["mid"] = (d.bid + d.ask) / 2
d["v"] = d.vb + d.va
d["date"] = d.index.date
live = d[d.v > 0].copy()


def max_touches(px, tick=1e-5):
    return np.bincount(np.round(px / tick).astype(np.int64) -
                       np.round(px / tick).astype(np.int64).min()).max()


rows = []
for dt, g in live.groupby(live.date):
    if len(g) < 500:
        continue
    px = g.mid.values
    o = max_touches(px)
    r = np.diff(px)
    n = len(r)
    nb = int(np.ceil(n / BLOCK))

    sh, bl = [], []
    for _ in range(DRAWS):
        r1 = rng.permutation(r)
        sh.append(max_touches(np.concatenate([[px[0]], px[0] + np.cumsum(r1)])))
        starts = rng.integers(0, max(n - BLOCK, 1), size=nb)
        r2 = np.concatenate([r[s:s + BLOCK] for s in starts])[:n]
        bl.append(max_touches(np.concatenate([[px[0]], px[0] + np.cumsum(r2)])))
    rows.append({"date": dt, "obs": o,
                 "shuf": np.mean(sh), "block": np.mean(bl),
                 "block_p95": np.quantile(bl, 0.95)})

t = pd.DataFrame(rows)
print(f"days {len(t)}   draws per day {DRAWS}\n")
print(f"  {'null':<24}{'median':>9}{'ratio':>9}{'days obs>null':>16}")
print(f"  {'observed':<24}{t.obs.median():>9.1f}")
print(f"  {'full shuffle':<24}{t.shuf.median():>9.1f}"
      f"{t.obs.median()/t.shuf.median():>9.2f}{(t.obs>t.shuf).mean():>15.1%}")
print(f"  {'block bootstrap':<24}{t.block.median():>9.1f}"
      f"{t.obs.median()/t.block.median():>9.2f}{(t.obs>t.block).mean():>15.1%}")
print(f"\n  per-day ratio vs block null: median {(t.obs/t.block).median():.3f}, "
      f"IQR {(t.obs/t.block).quantile(.25):.3f}-{(t.obs/t.block).quantile(.75):.3f}")
print(f"  days where observed exceeds the block null's own 95th pct: "
      f"{(t.obs > t.block_p95).mean():.1%}   (null = 5%)")
