"""#043d - VALIDATE the episodes, then show WHERE the move actually is.

Two challenges to answer, both fair:
  1. Was an "episode" ever validated as a real thing, or just asserted by a threshold rule?
     (The log's own standard: #039 validated a DERIVED calendar against the event's volatility
     signature before trusting a single result computed on it. Same duty here.)
  2. If flow is genuinely one-sided, price should be moving. So where does a zero/negative
     forward return come from? Show it.

VALIDATION: inside episodes vs outside - mean signed imbalance, and whether price actually moves
with the flow DURING the window. If episodes are real, both must be strongly true.

ANATOMY: the average price path in event time, aligned on the TRIGGER, in bp, signed with the
episode. Split into four legs:
    pre    trigger-30 -> trigger      (the move that CAUSED the trigger)
    during trigger    -> episode end  (the move while it is still running)
    post1  end        -> end+30
    post2  end+30     -> end+120

The suspicion this is built to test: the trigger uses a 30-minute BACKWARD sum, so by the time it
fires the buying has already happened and the price has already moved. You would be entering after
the move, and then holding through its decay.

Discovery half only. METHOD trial.
"""
import glob
import os

import numpy as np
import pandas as pd

DATA = r"C:\Users\User\backtest_engine\backtest_engine2\data"
W, HI, LO = 30, 0.90, 0.60


def load(sym):
    fs = sorted(glob.glob(os.path.join(DATA, f"binance_{sym}_1m", "*.parquet")))
    d = pd.concat([pd.read_parquet(f) for f in fs if os.path.getsize(f) > 2000]).sort_index()
    d = d[~d.index.duplicated(keep="first")]
    d["sv"] = d.buy_vol - d.sell_vol
    d["tv"] = (d.buy_vol + d.sell_vol).replace(0, np.nan)
    d["imb"] = d.sv / d.tv
    cut = d.index.min() + (d.index.max() - d.index.min()) / 2
    return d[d.index <= cut]


def episodes(d):
    cum = d.sv.rolling(W, min_periods=W).sum()
    a, s = cum.abs().values, np.sign(cum.values)
    hi, lo = np.nanquantile(a, HI), np.nanquantile(a, LO)
    out, i, n = [], 0, len(a)
    while i < n:
        if np.isfinite(a[i]) and a[i] >= hi:
            sgn, j = s[i], i
            while j + 1 < n and np.isfinite(a[j + 1]) and a[j + 1] >= lo and s[j + 1] == sgn:
                j += 1
            if j - i >= 5:
                out.append((i, j, sgn))
            i = j + 1
        else:
            i += 1
    return out


for sym in ("btcusdt",):
    d = load(sym)
    eps = episodes(d)
    px, imb = d.close.values, d.imb.values
    n = len(px)
    inside = np.zeros(n, bool)
    sgn_arr = np.zeros(n)
    for i0, i1, s in eps:
        inside[i0:i1 + 1] = True
        sgn_arr[i0:i1 + 1] = s

    print("=" * 84)
    print(f"{sym.upper()}  {len(eps)} episodes, median length "
          f"{np.median([b - a for a, b, _ in eps]):.0f} min, {inside.mean():.1%} of minutes")
    print("=" * 84)

    # ---------------- 1. ARE THEY REAL EPISODES? ----------------
    print("\n1. VALIDATION - is an 'episode' actually sustained one-sided flow?")
    sd = imb[inside] * sgn_arr[inside]
    so = imb[~inside]
    print(f"   mean imbalance INSIDE, signed with the episode : {np.nanmean(sd):+.4f}")
    print(f"   mean |imbalance| OUTSIDE                       : {np.nanmean(np.abs(so)):+.4f}")
    print(f"   share of INSIDE minutes whose flow agrees with the episode side: "
          f"{np.nanmean((imb[inside] * sgn_arr[inside]) > 0):.1%}   (coin = 50%)")

    # ---------------- 2. WHERE IS THE MOVE? ----------------
    print("\n2. ANATOMY - average move per leg, in bp, signed with the episode")
    legs = {"pre  (trig-30 -> trig)": [], "during (trig -> end)": [],
            "post1 (end -> end+30)": [], "post2 (end+30 -> end+120)": []}
    for i0, i1, s in eps:
        if i0 - 30 < 0 or i1 + 120 >= n:
            continue
        legs["pre  (trig-30 -> trig)"].append((px[i0] / px[i0 - 30] - 1) * 1e4 * s)
        legs["during (trig -> end)"].append((px[i1] / px[i0] - 1) * 1e4 * s)
        legs["post1 (end -> end+30)"].append((px[i1 + 30] / px[i1] - 1) * 1e4 * s)
        legs["post2 (end+30 -> end+120)"].append((px[i1 + 120] / px[i1 + 30] - 1) * 1e4 * s)

    print(f"   {'leg':<28}{'mean bp':>10}{'t':>7}{'n':>7}")
    for k, v in legs.items():
        v = np.array(v)
        t = v.mean() / (v.std() / np.sqrt(len(v)))
        print(f"   {k:<28}{v.mean():>10.2f}{t:>7.1f}{len(v):>7}")

    # ---------------- 3. THE TRADEABLE VERSION ----------------
    print("\n3. THE TRADE YOU COULD ACTUALLY DO: enter at the trigger, hold to the episode end")
    print("   (one observation per episode - no overlapping windows, so the t is honest)")
    r = np.array([(px[i1] / px[i0] - 1) * 1e4 * s for i0, i1, s in eps if i1 < n])
    hold = np.array([i1 - i0 for i0, i1, _ in eps if i1 < n])
    t = r.mean() / (r.std() / np.sqrt(len(r)))
    print(f"   mean {r.mean():+.2f} bp   t {t:+.1f}   n {len(r)}   "
          f"median hold {np.median(hold):.0f} min")
    print(f"   win rate {np.mean(r > 0):.1%}   median {np.median(r):+.2f} bp")
    print(f"   vs FTMO BTCUSD round trip 0.16 bp -> {r.mean()/0.16:.1f}x")
