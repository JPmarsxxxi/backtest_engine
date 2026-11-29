"""The confound in the forward test: CENTRALITY.

The most-touched level of the first half is, almost by definition, near the MIDDLE of the first
half's price range - that is where the price spent its time. And price reverts toward the middle
of a recent range. So "L gets revisited more than a random visited level" may say nothing about
anyone defending anything; the null drew levels uniformly from the visited range, including its
extremes, which the price naturally revisits less.

CONTROL: compare L against the level nearest the first half's MEDIAN price - a level that is
central by construction but carries no defence story. If L is no stickier than plain centrality,
the forward result is geometry, not structure.

Also reports the ABSOLUTE touch counts, because a ratio between two near-zero numbers is not an
effect worth chasing.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
rng = np.random.default_rng(5)
SETS = [
    ("EURUSD", "duka_eurusd_days", "duka", 1e-5),
    ("GBPUSD", "duka_gbpusd_days", "duka", 1e-5),
    ("US500",  "duka_us500_days",  "duka", 0.01),
    ("BTCUSDT", "binance_btcusdt_1m", "binance", 0.01),
]


def load_days(folder, kind, limit=500):
    fs = sorted(glob.glob(os.path.join(DATA, folder, "*.parquet")))
    fs = [f for f in fs if os.path.getsize(f) > 2000][-limit:]
    out = []
    for f in fs:
        try:
            d = pd.read_parquet(f)
        except Exception:
            continue
        if not len(d):
            continue
        if kind == "duka":
            if "vb" not in d.columns:
                continue
            px = ((d.bid + d.ask) / 2)[(d.vb + d.va) > 0]
        else:
            px = d["close"]
        px = px.dropna()
        if len(px) >= 400:
            out.append(px.values.astype(float))
    return out


print(f"{'instrument':<10}{'days':>6}{'L':>8}{'median-lvl':>12}{'random':>9}"
      f"{'L/median':>10}{'L/random':>10}")
print("-" * 65)
for label, folder, kind, tick in SETS:
    days = load_days(folder, kind)
    if not days:
        continue
    L_, M_, R_ = [], [], []
    for px in days:
        h = len(px) // 2
        a, b = px[:h], px[h:]
        ka = np.round(a / tick).astype(np.int64)
        kb = np.round(b / tick).astype(np.int64)
        ca = np.bincount(ka - ka.min())
        L = int(np.argmax(ca)) + ka.min()
        M = int(np.round(np.median(a) / tick))          # central by construction
        vis = np.unique(ka)
        pool = vis[(vis != L) & (vis != M)]
        if len(pool) < 5:
            continue
        cb = pd.Series(kb).value_counts()
        L_.append(cb.get(L, 0))
        M_.append(cb.get(M, 0))
        pick = rng.choice(pool, size=min(40, len(pool)), replace=False)
        R_.append(np.mean([cb.get(int(p), 0) for p in pick]))
    L_, M_, R_ = np.array(L_, float), np.array(M_, float), np.array(R_, float)
    print(f"{label:<10}{len(L_):>6}{L_.mean():>8.2f}{M_.mean():>12.2f}{R_.mean():>9.2f}"
          f"{L_.mean()/max(M_.mean(),1e-9):>10.2f}{L_.mean()/max(R_.mean(),1e-9):>10.2f}")

print("\nL          = most-touched level of the first half (the 'defended' level)")
print("median-lvl = level nearest the first half's median price (central, no defence story)")
print("random     = a level the price actually visited in the first half")
print("\nIf L/median is ~1.00, the forward result is CENTRALITY, not defence.")
print("Absolute counts are touches in the WHOLE second half (~700 minutes).")
