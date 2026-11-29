"""Two EDA questions about the one EURUSD result that survived its control.

Q1 TRAVEL - does level defence exist on other instruments, or is it a EURUSD quirk?
   Same block-bootstrap null (25 draws/day), on EURUSD, GBPUSD, US500 and BTCUSDT.

Q2 KNOWABLE IN ADVANCE - the make-or-break question. So far the defended level is found AFTER
   the fact, which is an observation, not a signal. So: take the most-touched level in the FIRST
   half of a day, and ask whether it keeps attracting touches in the SECOND half.
   NULL: other levels the price actually visited in the first half. If the defended level is no
   stickier going forward than any other visited level, there is nothing to trade.

Measurements only.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
BLOCK, DRAWS, NRAND = 30, 25, 40
rng = np.random.default_rng(3)

# (label, folder, price col, tick)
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


def touches(px, tick):
    k = np.round(px / tick).astype(np.int64)
    return np.bincount(k - k.min())


print(f"{'instrument':<10}{'days':>6}{'obs':>8}{'blocknull':>11}{'ratio':>8}"
      f"{'days>null':>11}{'>null p95':>11}")
print("-" * 66)
for label, folder, kind, tick in SETS:
    days = load_days(folder, kind)
    if not days:
        print(f"{label:<10}{'(no data yet)':>6}")
        continue
    o_, b_, hi_ = [], [], []
    for px in days:
        o = touches(px, tick).max()
        r = np.diff(px)
        n = len(r); nb = int(np.ceil(n / BLOCK))
        bl = []
        for _ in range(DRAWS):
            st = rng.integers(0, max(n - BLOCK, 1), size=nb)
            r2 = np.concatenate([r[s:s + BLOCK] for s in st])[:n]
            bl.append(touches(np.concatenate([[px[0]], px[0] + np.cumsum(r2)]), tick).max())
        o_.append(o); b_.append(np.mean(bl)); hi_.append(o > np.quantile(bl, .95))
    o_, b_ = np.array(o_), np.array(b_)
    print(f"{label:<10}{len(days):>6}{np.median(o_):>8.1f}{np.median(b_):>11.1f}"
          f"{np.median(o_)/np.median(b_):>8.2f}{(o_>b_).mean():>10.1%}{np.mean(hi_):>10.1%}")
print("\nnull: ratio 1.00, days>null 50%, >null p95 = 5%")

# ================================================================ Q2
print("\n" + "=" * 74)
print("Q2 - is the defended level KNOWABLE IN ADVANCE?")
print("=" * 74)
print("first half of the day picks the most-touched level L.")
print("second half: touches of L, vs touches of OTHER levels the price visited in the first half.")
print()
print(f"{'instrument':<10}{'days':>6}{'L touches':>11}{'random lvl':>12}{'ratio':>8}{'L is top':>10}")
print("-" * 60)
for label, folder, kind, tick in SETS:
    days = load_days(folder, kind)
    if not days:
        continue
    lt, rt, top = [], [], []
    for px in days:
        h = len(px) // 2
        a, b = px[:h], px[h:]
        ka = np.round(a / tick).astype(np.int64)
        kb = np.round(b / tick).astype(np.int64)
        ca = np.bincount(ka - ka.min())
        L = int(np.argmax(ca)) + ka.min()          # most-touched level, first half
        visited = np.unique(ka)
        if len(visited) < 5:
            continue
        cb = pd.Series(kb).value_counts()
        n_L = int(cb.get(L, 0))
        # null: levels the price actually visited in the first half, excluding L
        pool = visited[visited != L]
        pick = rng.choice(pool, size=min(NRAND, len(pool)), replace=False)
        n_r = float(np.mean([cb.get(int(p), 0) for p in pick]))
        lt.append(n_L); rt.append(n_r)
        if len(cb):
            top.append(int(cb.idxmax()) == L)
    lt, rt = np.array(lt, float), np.array(rt, float)
    ok = rt > 0
    print(f"{label:<10}{len(lt):>6}{np.mean(lt):>11.2f}{np.mean(rt):>12.2f}"
          f"{(np.mean(lt)/np.mean(rt)):>8.2f}{np.mean(top):>9.1%}")
print("\nnull: ratio 1.00 (L no stickier than any other visited level)")
print("'L is top' = the first-half level is ALSO the most-touched level in the second half")
