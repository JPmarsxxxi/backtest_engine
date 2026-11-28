"""Level defence, SPLIT BY VOLATILITY - the conditioning that was never done.

Every level-defence number so far (EURUSD 1.29x, US500 1.91x) is pooled over all days and all
conditions. A pooled figure can describe no actual regime: 1.29x could be 1.05x on busy days and
1.8x on quiet ones. The block bootstrap treated volatility as a nuisance to REMOVE from the null;
it never asked whether the effect CONCENTRATES somewhere.

Splits days into realised-vol quintiles and recomputes the observed/block-null ratio in each.
Also splits by range/vol shape, since a day can be volatile-and-trending or volatile-and-choppy,
and only the second should defend levels if the mechanism is real.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BLOCK, DRAWS = 30, 15
rng = np.random.default_rng(17)

SETS = [("EURUSD", "duka_eurusd_days", 1e-5), ("US500", "duka_us500_days", 0.01)]


def touches(px, tick):
    k = np.round(px / tick).astype(np.int64)
    return np.bincount(k - k.min()).max()


for label, folder, tick in SETS:
    fs = sorted(glob.glob(os.path.join(DATA, folder, "*.parquet")))
    fs = [f for f in fs if os.path.getsize(f) > 2000][-500:]
    rows = []
    for f in fs:
        try:
            d = pd.read_parquet(f)
        except Exception:
            continue
        if not len(d) or "vb" not in d.columns:
            continue
        px = ((d.bid + d.ask) / 2)[(d.vb + d.va) > 0].dropna().values.astype(float)
        if len(px) < 400:
            continue
        r = np.diff(px)
        vol = np.std(r / px[:-1]) * 1e4                      # bp per minute
        rng_bp = (px.max() - px.min()) / px.mean() * 1e4     # day range in bp
        net_bp = abs(px[-1] - px[0]) / px.mean() * 1e4       # net move
        # trendiness: how much of the range the day actually kept
        trend = net_bp / rng_bp if rng_bp > 0 else np.nan

        o = touches(px, tick)
        n = len(r); nb = int(np.ceil(n / BLOCK))
        bl = []
        for _ in range(DRAWS):
            st = rng.integers(0, max(n - BLOCK, 1), size=nb)
            r2 = np.concatenate([r[s:s + BLOCK] for s in st])[:n]
            bl.append(touches(np.concatenate([[px[0]], px[0] + np.cumsum(r2)]), tick))
        rows.append({"obs": o, "null": np.mean(bl), "p95": np.quantile(bl, .95),
                     "vol": vol, "trend": trend, "range": rng_bp})

    t = pd.DataFrame(rows)
    t["ratio"] = t.obs / t.null
    print("=" * 78)
    print(f"{label}  ({len(t)} days)   pooled ratio {t.obs.median()/t.null.median():.2f}")
    print("=" * 78)

    t["vq"] = pd.qcut(t.vol, 5, labels=False)
    print(f"\n  BY VOLATILITY quintile")
    print(f"  {'q':<4}{'vol bp/min':>12}{'obs':>8}{'null':>8}{'ratio':>8}{'>null p95':>11}{'n':>6}")
    for q, g in t.groupby("vq"):
        print(f"  {int(q):<4}{g.vol.median():>12.3f}{g.obs.median():>8.1f}{g.null.median():>8.1f}"
              f"{g.obs.median()/g.null.median():>8.2f}{(g.obs>g.p95).mean():>10.1%}{len(g):>6}")

    t["tq"] = pd.qcut(t.trend, 5, labels=False)
    print(f"\n  BY TRENDINESS quintile (net move / day range; low = choppy, high = trending)")
    print(f"  {'q':<4}{'trend':>12}{'obs':>8}{'null':>8}{'ratio':>8}{'>null p95':>11}{'n':>6}")
    for q, g in t.groupby("tq"):
        print(f"  {int(q):<4}{g.trend.median():>12.3f}{g.obs.median():>8.1f}{g.null.median():>8.1f}"
              f"{g.obs.median()/g.null.median():>8.2f}{(g.obs>g.p95).mean():>10.1%}{len(g):>6}")
    print()
print("null everywhere: ratio 1.00, '>null p95' = 5%")
